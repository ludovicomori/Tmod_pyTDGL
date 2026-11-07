"""
test_topopt_optimize.py — Phase 8: fixed design regions + MMA loop
====================================================================
  1. DesignDomain: fixed sites are exactly 0/1 after the pipeline and get
     exactly zero gradient; terminal_design_domain covers every terminal.
  2. MMA wrapper on an analytic problem with a known KKT solution.
  3. MMA on the real pipeline (biased strip, insulator voids, fixed
     terminals, volume constraint): the crowding objective improves and the
     constraint holds.
  4. export_vtk writes a readable legacy-VTK file.

Run:
    pytest tdgl/test/test_topopt_optimize.py -v -s
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from tdgl.solver.jax_solver import (
    JAX_AVAILABLE,
    KLUJAX_AVAILABLE,
    JaxTDGLSolverScan,
    run_tdgl_scan_from_ops,
)
from tdgl.test.test_topopt_material import crowding_mask, in_notch
from tdgl.test.test_topopt_physics import DT, make_solver, make_strip
from tdgl.topopt import (
    TopOptProblem,
    VacuumModel,
    current_crowding,
    density_to_material,
    edge_currents,
    export_vtk,
    optimize_mma,
    terminal_design_domain,
    volume_constraint,
    volume_fraction,
)

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


def test_design_domain_pins_sites_and_zeroes_their_gradient():
    solver = make_solver(JaxTDGLSolverScan, make_strip(), 10)
    ops = solver._jax_ops
    domain = terminal_design_domain(solver, margin=1.0)
    solid = np.asarray(domain.fixed_solid)
    for t in solver.terminal_info:
        assert solid[np.asarray(t.site_indices)].all()
    print(f"\n  {solid.sum()} of {solid.size} sites fixed solid (terminals + 1 xi margin)")

    x = jnp.asarray(np.random.default_rng(7).uniform(0, 1, solid.size))

    def vol(x):
        m = density_to_material(x, ops, radius=1.0, beta=4.0, void_model=VacuumModel(),
                                domain=domain)
        return volume_fraction(m.x_proj, ops.areas)

    m = density_to_material(x, ops, radius=1.0, beta=4.0, void_model=VacuumModel(), domain=domain)
    assert np.all(np.asarray(m.x_proj)[solid] == 1.0)
    g = np.asarray(jax.grad(vol)(x))
    assert np.all(g[solid] == 0.0), "fixed sites must get exactly zero gradient"
    assert np.abs(g[~solid]).max() > 0
    print("PASS")


def test_mma_solves_analytic_problem():
    """min sum_i a_i (x_i - t_i)^2  s.t.  sum a x / sum a <= V,  0 <= x <= 1.
    KKT: x_i = clip(t_i - lam / 2, 0, 1) with lam >= 0 fixing the volume."""
    rng = np.random.default_rng(0)
    n = 300
    a = rng.uniform(0.5, 1.5, n)
    t = rng.uniform(0, 1, n)
    V = 0.35
    aj, tj = jnp.asarray(a), jnp.asarray(t)

    def f0(x, beta):
        return jnp.sum(aj * (x - tj) ** 2) / jnp.sum(aj)

    def g(x, beta):
        return volume_constraint(x, aj, V)

    lo, hi = 0.0, 4.0
    for _ in range(100):
        lam = 0.5 * (lo + hi)
        vol = (a * np.clip(t - lam / 2, 0, 1)).sum() / a.sum()
        lo, hi = (lam, hi) if vol > V else (lo, lam)
    x_star = np.clip(t - lam / 2, 0, 1)

    res = optimize_mma(TopOptProblem(f0, [g], n=n), np.full(n, 0.5), betas=(1.0,),
                       max_iter_per_beta=200, change_tol=1e-6, move=0.5, verbose=False)
    err = np.abs(res.x - x_star).max()
    f_star = float(f0(jnp.asarray(x_star), 1.0))
    gap = (float(f0(jnp.asarray(res.x), 1.0)) - f_star) / f_star
    print(f"\n  {len(res.history['f0'])} iterations, {res.message}; objective gap to KKT "
          f"optimum {gap:.1e}, max |x - x*| = {err:.1e}, "
          f"final volume constraint {res.history['g'][-1][0]:+.1e}")
    # MMA's tail on bound-active variables is slow, so test the objective gap,
    # with pointwise distance only as a loose sanity check.
    assert abs(gap) < 1e-4
    assert err < 1e-2
    assert res.history["g"][-1][0] < 1e-4
    print("PASS")


def test_mma_resume_reproduces_uninterrupted_run(tmp_path):
    """Interrupt a run midway (forward check fails at iteration 7), resume
    from the snapshot, and require the same final design as a run that was
    never interrupted."""
    rng = np.random.default_rng(3)
    n = 200
    a, t = jnp.asarray(rng.uniform(0.5, 1.5, n)), jnp.asarray(rng.uniform(0, 1, n))

    def f0(x, beta):
        return jnp.sum(a * (x - t) ** 2) / jnp.sum(a) + 0.01 * beta * jnp.mean(x)

    def g(x, beta):
        return volume_constraint(x, a, 0.4)

    kw = dict(betas=(1.0, 2.0), max_iter_per_beta=6, change_tol=0.0, move=0.3, verbose=False)
    full = optimize_mma(TopOptProblem(f0, [g], n=n), np.full(n, 0.5), **kw)

    calls = {"n": 0}

    def fail_at_seven(x, beta):
        calls["n"] += 1
        return "simulated interruption" if calls["n"] == 7 else None

    snap = tmp_path / "hist.npz"
    part = optimize_mma(TopOptProblem(f0, [g], n=n, forward_check=fail_at_seven), np.full(n, 0.5),
                        snapshot_path=snap, **kw)
    assert "interruption" in part.message and len(part.history["f0"]) == 6
    resumed = optimize_mma(TopOptProblem(f0, [g], n=n), np.full(n, 0.5), snapshot_path=snap,
                           resume=True, **kw)
    diff = np.abs(resumed.x - full.x).max()
    print(f"\n  interrupted after {len(part.history['f0'])} of {len(full.history['f0'])} iterations; "
          f"resumed run vs uninterrupted: max |dx| = {diff:.1e}, "
          f"{len(resumed.history['f0'])} iterations recorded")
    assert len(resumed.history["f0"]) == len(full.history["f0"])
    assert diff < 1e-12
    print("PASS")


N_STEPS = 300


def test_mma_repairs_a_notch(tmp_path):
    """Start from a notched strip (crowded current) with material to spare:
    MMA must reduce crowding while keeping the volume constraint. (A uniform
    straight strip is already crowding-optimal, so it isn't a useful start.)"""
    device = make_strip(mesh_edge=0.7)
    solver = make_solver(JaxTDGLSolverScan, device, N_STEPS)
    ops = solver._jax_ops
    sites = np.asarray(device.mesh.sites)
    mask = crowding_mask(ops, sites)
    domain = terminal_design_domain(solver, margin=1.0)
    psi0, mu0 = jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init)
    mu_b = jnp.asarray(solver.mu_boundary)
    x0 = np.where(in_notch(sites), 0.0, 1.0)

    def material(x, beta):
        return density_to_material(x, ops, radius=1.0, beta=beta, void_model=VacuumModel(),
                                   domain=domain)

    vol0 = float(volume_fraction(material(jnp.asarray(x0), 2.0).x_proj, ops.areas))
    V_MAX = min(0.95, vol0 + 0.08)

    def simulate(x, beta):
        m = material(x, beta)
        psi, mu, hist = run_tdgl_scan_from_ops(psi0, mu0, m.epsilon, mu_b, ops, solver.gamma,
                                               solver.u, DT, N_STEPS, operator_data=m.operator_data)
        return m, psi, mu, hist

    def crowding(x, beta):
        m, psi, mu, _ = simulate(x, beta)
        j_s, j_n = edge_currents(psi, mu, ops, m.operator_data)
        return current_crowding(j_s + j_n, ops, edge_mask=mask)

    def volume(x, beta):
        return volume_constraint(material(x, beta).x_proj, ops.areas, V_MAX)

    def forward_check(x, beta):
        hist = np.asarray(simulate(x, beta)[3])
        return "NaN in scan history (dt too large)" if np.isnan(hist).any() else None

    problem = TopOptProblem(crowding, [volume], n=len(sites), domain=domain,
                            forward_check=forward_check)
    snap = tmp_path / "history.npz"
    res = optimize_mma(problem, x0, betas=(2.0,), max_iter_per_beta=8, move=0.2,
                       snapshot_path=snap)
    f0 = np.array(res.history["f0"])
    g = np.array(res.history["g"])[:, 0]
    print(f"\n  crowding: {f0[0]:.4f} -> {f0[-1]:.4f} over {len(f0)} iterations "
          f"(volume {vol0:.3f}, limit {V_MAX:.3f}); final volume constraint {g[-1]:+.2e}")
    assert f0[-1] < 0.98 * f0[0], "MMA did not reduce current crowding"
    assert g[-1] < 1e-2, "volume constraint violated"
    assert np.all(res.x[np.asarray(domain.fixed_solid)] == 1.0)
    saved = np.load(snap)
    assert saved["x"].shape == (len(f0), len(sites))

    vtk = tmp_path / "design.vtk"
    export_vtk(vtk, device.mesh, {"x": res.x, "x_proj": np.asarray(material(jnp.asarray(res.x), 2.0).x_proj)})
    text = vtk.read_text()
    assert "POINT_DATA" in text and "SCALARS x_proj" in text
    print("PASS")
