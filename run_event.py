"""
run_event.py - G4CMP phonon hits -> kinetic film model <-> modified pyTDGL (JAX), two-way coupled
================================================================================================
    python run_event.py                                   # a synthetic 1 eV event on a 100 x 300 nm WSi strip
    python run_event.py --hits my_g4cmp.csv --event 3 --bias 0.5
    python run_event.py --control                         # the same bias without the hits

The repository's own coupling (kinetic.coupled.run_coupled, through g4cmp_bridge.run_event), segment by segment:
  1. the hits of the segment are added to the film phonons at their own energy (g4cmp_bridge.inject_phonons);
  2. epsilon per site from the kinetic gap; the JAX TDGL scan (tdgl.solver.jax_solver) runs the segment;
  3. the Joule power of the new mu (tdgl.thermal.model.joule_power_density) heats the kinetic quasiparticles;
  4. the kinetic model (kinetic.spatial) advances over the same time.
So the hotspot's own heating feeds back: unlike ../g4cmp_film (one way), this follows the normal domain.

Lengths in TDGL are in xi, time in TDGL tau_0 (the material's tau0_ps). Writes output/event.npz and output/event.png
(with --control: control.*).
"""

import argparse
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import tdgl
from tdgl.geometry import box
from tdgl.solver.jax_solver import JaxTDGLSolverScan, run_tdgl_scan_from_ops

import g4cmp_bridge as B
from kinetic import spatial as SP
from kinetic.materials import PRESETS

OUT = Path(__file__).parent / "output"


def synthetic_hits(n=486, E_total_meV=1000.0, centre_nm=(50.0, 150.0), spread_nm=20.0, seed=0):
    """A G4CMP-like event: phonons of 1-3 meV, Gaussian spot, arrivals over ~20 ps."""
    rng = np.random.default_rng(seed)
    E = rng.uniform(1.0, 3.0, n)
    E *= E_total_meV / E.sum()
    return dict(event=np.zeros(n), t_ns=rng.exponential(0.02, n), x_nm=rng.normal(centre_nm[0], spread_nm, n),
                y_nm=rng.normal(centre_nm[1], spread_nm, n), E_meV=E)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hits", help="G4CMP hit table (CSV or ROOT): event,t_ns,x_nm,y_nm,E_meV; default: synthetic")
    ap.add_argument("--event", type=int, default=0)
    ap.add_argument("--material", default="wsi", choices=sorted(PRESETS), help="kinetic.materials preset")
    ap.add_argument("--width", type=float, default=100.0, help="strip width (x), nm")
    ap.add_argument("--length", type=float, default=300.0, help="strip length (y, along the current), nm")
    ap.add_argument("--mesh", type=float, default=1.0, help="TDGL mesh edge, xi")
    ap.add_argument("--bias", type=float, default=0.5, help="bias current as a fraction of I_ref = K0 W / (3 sqrt 3)")
    ap.add_argument("--settle", type=float, default=20.0, help="TDGL time with the bias before the first hit, ps")
    ap.add_argument("--t-end", type=float, default=150.0, help="coupled time after the settle, ps")
    ap.add_argument("--dt", type=float, default=2e-3, help="TDGL step, tau_0 (halved automatically where needed)")
    ap.add_argument("--seg-steps", type=int, default=250, help="TDGL steps per coupling segment")
    ap.add_argument("--gamma", type=float, default=10.0, help="TDGL inelastic-scattering parameter")
    ap.add_argument("--no-joule", action="store_true", help="switch off the Joule feedback (one-way, as g4cmp_film)")
    ap.add_argument("--keepout", type=float, default=6.0,
                    help="the leads: within this distance of the terminals (xi) the kinetic film is held at the bath "
                         "and not Joule heated. pyTDGL's terminals convert the current from normal over a few xi; "
                         "at 3 xi that conversion current alone heats the WSi strip normal without any hit")
    ap.add_argument("--control", action="store_true", help="the same run without the hits")
    ap.add_argument("--cpu", action="store_true", help="force the CPU")
    a = ap.parse_args()
    t_wall = time.time()
    if a.cpu:
        jax.config.update("jax_platforms", "cpu")
    backend = "cg" if jax.default_backend() == "gpu" else "klujax"       # klujax is CPU-only
    OUT.mkdir(exist_ok=True)
    name = "control" if a.control else "event"
    mat = PRESETS[a.material]
    xi, tau = mat.xi_nm, mat.tau0_ps
    W, L = a.width / xi, a.length / xi

    # the strip, in units of xi (pyTDGL's length unit set to "um" with xi = 1 um: only ratios matter)
    layer = tdgl.Layer(coherence_length=1.0, london_lambda=mat.lambda_nm / xi, thickness=mat.d_nm / xi, gamma=a.gamma)
    film = tdgl.Polygon("film", points=box(W, L, center=(W / 2, L / 2))).resample(401)
    source = tdgl.Polygon("source", points=box(W, 1e-2, center=(W / 2, L)))
    drain = tdgl.Polygon("drain", points=box(W, 1e-2, center=(W / 2, 0)))
    device = tdgl.Device("strip", layer=layer, film=film, terminals=[source, drain], length_units="um")
    device.make_mesh(max_edge_length=a.mesh, smooth=100)
    K0W = float((device.K0 * W * device.ureg("um")).to("uA").magnitude)
    I_b = a.bias * K0W / (3 * np.sqrt(3))
    n_settle = int(round(a.settle / tau / a.dt))
    n_seg = int(np.ceil(a.t_end / tau / (a.seg_steps * a.dt)))
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        opts = tdgl.SolverOptions(solve_time=a.dt, dt_init=a.dt, dt_max=a.dt, adaptive=False, output_file=f.name,
                                  current_units="uA")
        solver = JaxTDGLSolverScan(device, opts, terminal_currents=dict(source=I_b, drain=-I_b))
    ops = solver._jax_ops
    sites, areas = np.asarray(device.mesh.sites), np.asarray(ops.areas)
    N = len(areas)
    gamma, u, mub = float(solver.gamma), float(solver.u), jnp.asarray(solver.mu_boundary)

    # the kinetic model on every TDGL site
    hits = B.read_hits(a.hits) if a.hits else synthetic_hits(centre_nm=(a.width / 2, a.length / 2))
    hits = B.select_event(hits, a.event) if a.hits else hits
    if a.control:
        hits = {k: v[:0] for k, v in hits.items()}
    kTc_meV = 1e3 * 1.380649e-23 * mat.T_c / 1.602176634e-19
    E_max = max(10.0, 0.55 * hits["E_meV"].max(initial=0) / kTc_meV)     # the phonon grid (2 E_max) holds every hit
    Lap = ops.mu_laplacian_bcoo
    inner = (sites[:, 1] > a.keepout) & (sites[:, 1] < L - a.keepout)     # away from the terminals
    # the strips next to the terminals are the leads: held at the bath and not Joule heated (psi = 0 there in pyTDGL)
    km = SP.build_mesh(areas, np.ones(N, bool), Lap, Lap, np.ones(N), contact=~inner, dE=0.5, E_max=E_max,
                       **mat.mesh_kwargs())
    units = B.Units.of(mat, km)
    eta = 0.0 if a.no_joule else mat.detector_class(T_b=mat.T_b, oxide=False)["eta"]
    seg_T = a.seg_steps * a.dt
    t0 = units.time(hits["t_ns"]).min(initial=0.0)                       # the first hit opens the window
    sched = B.hits_to_schedule(hits, units, t0, seg_T, n_seg)
    landed = sum(len(v[0]) for v in sched.values())
    print(f"{mat.name}: xi {xi:.2f} nm, tau_0 {tau:.3f} ps, {N} sites, {backend}; bias {a.bias} I_ref = {I_b:.3g} "
          f"(device units), Joule eta {eta:.3g}")
    print(f"{len(hits['E_meV'])} phonons, {hits['E_meV'].sum():.1f} meV; {landed} in the window of {a.t_end} ps")

    # 1. the bias alone (isothermal), then 2. the coupled run from the first hit
    out = run_tdgl_scan_from_ops(jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), jnp.ones(N), mub, ops,
                                 gamma, u, a.dt, n_settle, poisson_backend=backend, max_substep_levels=3)
    psi, mu = out[0], out[1]
    yp = np.abs(sites[:, 1] - 0.75 * L) < a.mesh                          # the two probe bands
    ym = np.abs(sites[:, 1] - 0.25 * L) < a.mesh
    V_normal = 4 * I_b / K0W * (0.5 * L)                                  # mu drop with the probe section normal
    rec = dict(t_ps=[], frac=[], psi2_min=[], gap_min=[])
    snaps = {}
    d_bath = float(SP.gaps(km, SP.equilibrium(km).f)[0])

    def cb(t, psi, mu, s, eps):
        p2 = np.asarray(jnp.abs(psi) ** 2)
        m = np.asarray(mu)
        rec["t_ps"].append(a.settle + (t - t0) * tau)
        rec["frac"].append((m[yp].mean() - m[ym].mean()) / V_normal)
        rec["psi2_min"].append(float(p2[inner].min()))
        gap = np.where(inner, np.asarray(SP.gaps(km, s.f)), np.inf)
        rec["gap_min"].append(gap.min() / d_bath)
        snaps[rec["t_ps"][-1]] = p2
        if len(rec["t_ps"]) % 10 == 0:
            print(f"  t = {rec['t_ps'][-1]:6.1f} ps: normal fraction {rec['frac'][-1]:+.3f}, min gap "
                  f"{rec['gap_min'][-1]:.3f} at y = {sites[gap.argmin(), 1] * xi:.0f} nm, min |psi|^2 "
                  f"{rec['psi2_min'][-1]:.3f}", flush=True)

    snaps[a.settle] = np.asarray(jnp.abs(psi) ** 2)
    B.run_event(psi, mu, mub, ops, km, SP.equilibrium(km), sites, sched, radius=0.5, gamma=gamma, u=u, dt=a.dt,
                seg_steps=a.seg_steps, n_seg=n_seg, callback=cb, t0=t0, joule_eta=eta, joule_mask=inner, max_substep_levels=3,
                poisson_backend=backend)
    rec = {k: np.asarray(v) for k, v in rec.items()}
    np.savez(OUT / f"{name}.npz", **rec, sites=sites, triangles=device.triangles, xi_nm=xi)

    # 3. |psi|^2 at three times and the voltage between the probes
    frac = rec["frac"]
    click = np.nonzero(frac > 0.1)[0]
    t_click = rec["t_ps"][click[0]] if len(click) else None
    times = sorted(snaps)
    pick = [times[0], t_click if t_click is not None else times[len(times) // 2], times[-1]]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.5), gridspec_kw=dict(width_ratios=(1, 1, 1, 2.5)))
    for axi, tt in zip(ax[:3], pick):
        axi.tripcolor(sites[:, 0] * xi, sites[:, 1] * xi, device.triangles, snaps[tt], vmin=0, vmax=1,
                      shading="gouraud")
        axi.set(aspect="equal", title=f"|ψ|² at {tt:.0f} ps", xlabel="x (nm)")
    ax[0].set_ylabel("y (nm)")
    ax[3].plot(rec["t_ps"], frac, label="normal fraction of the probe section")
    ax[3].plot(rec["t_ps"], rec["gap_min"], label="min Δ / Δ_bath")
    ax[3].axhline(1.0, color="gray", ls="--")
    ax[3].set(xlabel="t (ps)", ylim=(-0.05, 1.1), title=f"bias {a.bias} I_ref" + (", no Joule" if a.no_joule else ""))
    ax[3].legend()
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=120)
    if t_click is None:
        print(f"no click: the normal fraction stays below 0.1 (max {frac.max():.3f})")
    else:
        print(f"click: 10 % of the probe section normal at t = {t_click:.0f} ps ({t_click - a.settle:.0f} ps after "
              f"the first hit); final fraction {frac[-1]:.2f}")
    print(f"wrote {OUT / (name + '.png')} ({time.time() - t_wall:.0f} s)")


if __name__ == "__main__":
    main()
