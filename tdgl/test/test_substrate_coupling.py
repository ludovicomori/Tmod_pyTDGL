"""3D substrate coupled to the 2D film inside the TDGL scan (THREE_D_ROADMAP
A2/A3, tdgl/thermal/substrate.py: attach_substrate):

  1. tau_esc limit, 1T: a substrate that stays at the bath (huge heat
     capacity) with g_top = C / tau_esc reproduces the film's escape model.
  2. The same for the two-temperature model (the substrate couples to the
     phonons).
  3. Energy: without Joule heat and with a cold plate far away, the energy
     injected by a pulse is shared between film and substrate exactly.
  4. A particle track in the substrate heats the film through the interface;
     energy balance with the track's released heat.
  5. AD vs FD of a film objective w.r.t. the pulse energy and h_K.
"""

import numpy as np
import pytest

import jax.numpy as jnp

from tdgl.solver.jax_solver import JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan, run_tdgl_scan_from_ops
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check
import tdgl.test.test_topopt_physics as P
from tdgl.thermal import (GaussianHotspot, ThermalParameters, TwoTempParameters, thermal_coupling,
                          twotemp_coupling)
from tdgl.thermal.substrate import (attach_substrate, excess_energy, graded_layers, prism_from_mesh,
                                    substrate_coupling, track_segments, uniform_params)

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]

N = 300                                   # t = 0.15 at P.DT
PULSE = GaussianHotspot(center=(0.0, 0.0), radius=0.6, energy=3.0, t0=0.03, duration=0.01)


def setup():
    device = P.make_strip()
    s = P.make_solver(JaxTDGLSolverScan, device, N)
    return device, s, np.asarray(device.mesh.sites)


def run(s, thermal, n=N):
    return run_tdgl_scan_from_ops(jnp.asarray(s.psi_init), jnp.asarray(s.mu_init), jnp.ones(len(s.sites)),
                                  jnp.asarray(s.mu_boundary), s._jax_ops, s.gamma, s.u, P.DT, n, thermal=thermal)


def h_K_for(g, dz0, kappa0, delta=1.0):
    """h_K giving the per-area conductance g in series with the half top cell."""
    return 1.0 / (1.0 / g - delta * dz0 / (2.0 * kappa0))


def cold_substrate(device, g):
    dz = graded_layers(20.0, 0.5, 1.4)
    pr = prism_from_mesh(device.mesh, dz)
    sp = uniform_params(len(dz), C=1e9, kappa=1e3, delta=1.0, h_K=h_K_for(g, dz[0], 1e3))
    return substrate_coupling(pr, sp)


def test_tau_esc_limit_one_temperature():
    device, s, sites = setup()
    prm = ThermalParameters(heat_capacity=1.0, conductivity=0.2, escape_time=2.0, joule=1.0)
    ref = run(s, thermal_coupling(s._jax_ops, prm, N, P.DT, sources=[PULSE], sites=sites))
    th = attach_substrate(thermal_coupling(s._jax_ops, prm, N, P.DT, sources=[PULSE], sites=sites),
                          cold_substrate(device, 1.0 / 2.0))
    out = run(s, th)
    assert len(out) == 7                                                    # + (theta_s, t)
    d_th = float(jnp.abs(out[3] - ref[3]).max())
    d_psi = float(jnp.abs(out[0] - ref[0]).max())
    print(f"\n  1T, cold substrate with g = C/tau_esc: theta {d_th:.1e}, |psi| {d_psi:.1e}; "
          f"substrate rise {float(jnp.abs(out[5] - 1).max()):.1e}; t = {float(out[6]):.4f}")
    assert d_th < 1e-7 and d_psi < 1e-7
    assert abs(float(out[6]) - N * P.DT) < 1e-9


def test_tau_esc_limit_two_temperatures():
    device, s, sites = setup()
    p2 = TwoTempParameters(C_e0=0.3, C_ph0=0.7, kappa_e=0.4, kappa_ph=0.05, G0=0.5, escape_time=2.0, joule=1.0)
    ref = run(s, twotemp_coupling(s._jax_ops, p2, N, P.DT, sources_e=[PULSE], sites=sites))
    th = attach_substrate(twotemp_coupling(s._jax_ops, p2, N, P.DT, sources_e=[PULSE], sites=sites),
                          cold_substrate(device, 0.7 / 2.0))                  # C_ph / tau_esc
    out = run(s, th)
    assert len(out) == 8
    d = max(float(jnp.abs(out[3] - ref[3]).max()), float(jnp.abs(out[5] - ref[5]).max()))
    print(f"\n  2T, cold substrate with g = C_ph/tau_esc: theta_e, theta_ph {d:.1e}")
    assert d < 1e-7


def test_energy_shared_between_film_and_substrate():
    device, s, sites = setup()
    prm = ThermalParameters(heat_capacity=1.0, conductivity=0.2, joule=0.0)
    dz = graded_layers(400.0, 0.5, 1.4)
    pr = prism_from_mesh(device.mesh, dz)
    sp = uniform_params(len(dz), C=0.5, kappa=0.1, delta=1.0, h_K=0.5)
    th = attach_substrate(thermal_coupling(s._jax_ops, prm, N, P.DT, sources=[PULSE], sites=sites),
                          substrate_coupling(pr, sp))
    out = run(s, th)
    areas = s._jax_ops.areas
    e_film = float(jnp.sum(areas * 1.0 * (out[3] - 1.0)))
    e_sub = float(excess_energy(out[5], pr, sp))
    total = e_film + e_sub
    # the injected energy is the load the scan applied (the Gaussian pulse's
    # tail before t = 0 is not in the window)
    injected = float(P.DT * jnp.sum(th.load * areas[None, :]))
    print(f"\n  injected {injected:.6f} (pulse {PULSE.energy}): film {e_film:.6f} + substrate {e_sub:.6f} "
          f"= {total:.8f}")
    assert e_sub > 0.01 * injected                                            # heat did flow down
    assert abs(total - injected) / injected < 1e-6


def test_track_in_substrate_heats_the_film():
    device, s, sites = setup()
    prm = ThermalParameters(heat_capacity=1.0, conductivity=0.2, joule=0.0)
    dz = graded_layers(400.0, 0.5, 1.4)
    pr = prism_from_mesh(device.mesh, dz)
    sp = uniform_params(len(dz), C=0.5, kappa=0.1, delta=1.0, h_K=2.0)
    seg = track_segments(pr, (0.0, 0.0), 0.05, t_hit=0.01)
    sub = substrate_coupling(pr, sp, track=seg, cloud=(0.4, 0.1, 0.2, 0.02))
    th = attach_substrate(thermal_coupling(s._jax_ops, prm, N, P.DT, sites=sites), sub)
    out = run(s, th)
    areas = s._jax_ops.areas
    e_film = float(jnp.sum(areas * (out[3] - 1.0)))
    e_sub = float(excess_energy(out[5], pr, sp))
    t_end = N * P.DT
    released = float(jnp.sum(seg.energy * -jnp.expm1(-jnp.maximum(t_end - seg.t_arr, 0.0) / 0.02)))
    print(f"\n  track released {released:.5f}: film {e_film:.2e}, substrate {e_sub:.5f}; "
          f"max film theta - 1 = {float(out[3].max() - 1):.2e}")
    assert e_film > 0 and float(out[3].max()) > 1.0
    assert abs(e_film + e_sub - released) / released < 1e-5


def test_gradient_wrt_energy_and_boundary_conductance():
    device, s, sites = setup()
    n = 80
    prm = ThermalParameters(heat_capacity=1.0, conductivity=0.2, joule=1.0)
    dz = graded_layers(50.0, 0.5, 1.4)
    pr = prism_from_mesh(device.mesh, dz)
    near = jnp.asarray(np.sum(sites**2, axis=1) < 1.0)

    def objective(p):
        sp = uniform_params(len(dz), C=0.5, kappa=0.1, delta=1.0, h_K=1.0)._replace(h_K=p[1])
        pulse = PULSE._replace(energy=p[0], t0=0.01)
        th = attach_substrate(thermal_coupling(s._jax_ops, prm, n, P.DT, sources=[pulse], sites=sites),
                              substrate_coupling(pr, sp))
        out = run(s, th, n)
        return jnp.sum(jnp.where(near, out[3], 0.0)) / jnp.sum(near)

    ad, fd, _ = finite_difference_gradient_check(objective, jnp.asarray([3.0, 1.0]), n_samples=2, h=1e-4)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  d<theta>_near / d(E, h_K): AD {ad}  FD {fd}  rel diff {rel:.1e}")
    assert rel < 1e-4
