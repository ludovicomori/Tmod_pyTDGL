"""
test_thermal_deposits.py — external energy deposits as a heat load
===================================================================
  1. Random point deposits (as from Geant4/G4CMP hits) become a load whose
     injected energy is exactly the sum of the deposits inside the time
     window, on any mesh; deposits outside the window are dropped.
  2. "Stone in a pond": a point deposit E at the origin; at distance r the
     temperature peaks at
         t* = (r^2/2 - s0^2) / (2 D)   with   dtheta_max = E / (pi e C r^2)
     (2D Gaussian spreading, D = kappa / C) — the delay grows like r^2 and
     the amplitude falls like 1/r^2. Checked at r = 2, 3, 4.
  3. A uniform-in-time stream of deposits (a slow phonon flux) and the same
     energy as one Gaussian pulse give the same total heating.
"""

import math

import numpy as np
import pytest

import jax.numpy as jnp

from tdgl.solver.jax_solver import JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan
import tdgl.test.test_topopt_physics as P
from tdgl.thermal import ThermalParameters, deposits_to_load, run_heat, thermal_energy

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


def ops_of(device):
    s = P.make_solver(JaxTDGLSolverScan, device, 10)
    return s._jax_ops, np.asarray(device.mesh.sites), np.asarray(s._jax_ops.areas)


def test_deposit_energy_is_exact_and_windowed():
    ops, sites, areas = ops_of(P.make_square(0.6))
    rng = np.random.default_rng(3)
    K, dt, n = 400, 0.01, 100
    t = rng.uniform(-0.2, 1.2, K)                   # some before / after the window [0, 1)
    xy = rng.uniform(-4, 4, (K, 2))
    e = rng.exponential(0.01, K)
    q = deposits_to_load(t, xy, e, sites, areas, dt, n, radius=0.4)
    inside = (t >= 0) & (t < n * dt)
    injected = dt * float(jnp.sum(q * jnp.asarray(areas)[None, :]))
    params = ThermalParameters(heat_capacity=1.0, conductivity=1.0)
    theta, hist = run_heat(jnp.ones(len(areas)), ops, params, dt, n, load=q)
    rel = abs(injected - e[inside].sum()) / e[inside].sum()
    bal = abs(float(hist["energy"][-1]) - e[inside].sum()) / e[inside].sum()
    print(f"\n  {inside.sum()} of {K} deposits in the window: load energy error {rel:.1e}, "
          f"final thermal energy error {bal:.1e}")
    assert rel < 1e-12 and bal < 1e-9


def test_stone_in_a_pond_delay_and_amplitude():
    ops, sites, areas = ops_of(P.make_square(0.4, size=16.0))
    E, s0, D, dt, n = 1.0, 0.3, 1.0, 0.01, 500
    q = deposits_to_load([0.0], [[0.0, 0.0]], [E], sites, areas, dt, n, radius=s0)
    params = ThermalParameters(heat_capacity=1.0, conductivity=D)
    probes = [int(np.argmin(np.sum((sites - np.array([r, 0.0])) ** 2, axis=1))) for r in (2, 3, 4)]

    # theta at the probes after every step, for the peak search
    from tdgl.thermal.model import heat_step
    theta = jnp.ones(len(areas))
    trace = np.empty((n, 3))
    for k in range(n):
        theta = heat_step(theta, dt, ops, params, load=q[k])
        trace[k] = np.asarray(theta)[probes]
    print()
    for j, p in enumerate(probes):
        r = float(np.linalg.norm(sites[p]))
        k_pk = int(np.argmax(trace[:, j]))
        t_num, dth_num = (k_pk + 1) * dt, trace[k_pk, j] - 1
        t_th = (r**2 / 2 - s0**2) / (2 * D)
        dth_th = E / (math.pi * math.e * r**2)
        print(f"  r = {r:.2f}: peak at t = {t_num:.3f} (theory {t_th:.3f}), "
              f"dtheta = {dth_num:.5f} (theory {dth_th:.5f})")
        assert abs(t_num - t_th) / t_th < 0.06
        assert abs(dth_num - dth_th) / dth_th < 0.03


def test_slow_flux_and_pulse_deposit_the_same_energy():
    ops, sites, areas = ops_of(P.make_square(0.6))
    dt, n, E = 0.01, 200, 0.5
    times = np.linspace(0.0, 1.5, 1000, endpoint=False)
    q_flux = deposits_to_load(times, np.tile([[1.0, -0.5]], (1000, 1)), np.full(1000, E / 1000),
                              sites, areas, dt, n, radius=0.5)
    q_pulse = deposits_to_load([0.3], [[1.0, -0.5]], [E], sites, areas, dt, n, radius=0.5)
    params = ThermalParameters(heat_capacity=1.0, conductivity=0.5)
    th_f, _ = run_heat(jnp.ones(len(areas)), ops, params, dt, n, load=q_flux)
    th_p, _ = run_heat(jnp.ones(len(areas)), ops, params, dt, n, load=q_pulse)
    e_f, e_p = float(thermal_energy(th_f, ops, params)), float(thermal_energy(th_p, ops, params))
    print(f"\n  slow flux vs pulse, same energy: final thermal energy {e_f:.6f} vs {e_p:.6f}; "
          f"peak theta {float(th_f.max()):.4f} vs {float(th_p.max()):.4f} at t=2")
    # 1e-8: the per-step CG tolerance (1e-12 relative to theta ~ 1) accumulates
    # over the 150 loaded steps of the flux (observed 2.4e-9).
    assert abs(e_f - E) / E < 1e-8 and abs(e_p - E) / E < 1e-8
