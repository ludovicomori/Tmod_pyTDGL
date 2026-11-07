"""
test_twotemp.py — TWO_TEMPERATURE_ROADMAP.md phase 2T1: standalone solver
==========================================================================
  (a) uniform theta_e - theta_ph relaxes by exactly (1 + dt k)^-n,
      k = G (1/C_e + 1/C_ph) (backward Euler solves the uniform exchange exactly);
  (b) total energy conserved to CG tolerance without escape, with a hotspot
      in the electrons and diffusion in both subsystems;
  (c) G = 0: the electrons evolve exactly as the 1T solver with C = C_e,
      kappa = kappa_e; the phonons stay at the bath;
  (d) G -> infinity: both temperatures approach the 1T solver with
      C = C_e + C_ph, kappa = kappa_e + kappa_ph, with an error ~ 1/G;
  (e) AD vs FD of theta_e at a probe w.r.t. the hotspot energy and position.
"""

import numpy as np
import pytest

import jax.numpy as jnp

from tdgl.solver.jax_solver import JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check
import tdgl.test.test_topopt_physics as P
from tdgl.thermal import (
    GaussianHotspot, ThermalParameters, TwoTempParameters, run_heat, run_twotemp, twotemp_energy,
)

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


def setup(mesh=0.6, size=12.0):
    s = P.make_solver(JaxTDGLSolverScan, P.make_square(mesh, size=size), 10)
    return s._jax_ops, jnp.asarray(np.asarray(s._jax_ops.areas)), jnp.asarray(np.asarray(s.sites))


HIT = GaussianHotspot(center=(0.0, 0.0), radius=0.8, energy=2.0, t0=0.1, duration=0.02)  # 5 sigma inside


def test_uniform_exchange_relaxes_exactly():
    ops, areas, _ = setup(0.8, 8.0)
    n = areas.shape[0]
    p = TwoTempParameters(C_e0=0.3, C_ph0=0.7, kappa_e=0.5, kappa_ph=0.1, G0=0.4)
    dt, steps = 0.05, 40
    th_e, th_ph, _ = run_twotemp(jnp.full(n, 3.0), jnp.ones(n), ops, p, dt, steps)
    k = p.G0 * (1 / p.C_e0 + 1 / p.C_ph0)
    exact_diff = 2.0 * (1 / (1 + dt * k)) ** steps
    exact_mean = 1 + 2.0 * p.C_e0 / (p.C_e0 + p.C_ph0)      # energy-weighted equilibrium
    d_err = float(jnp.abs((th_e - th_ph) - exact_diff).max())
    m_err = abs(float(((p.C_e0 * th_e + p.C_ph0 * th_ph) / (p.C_e0 + p.C_ph0)).mean()) - exact_mean)
    print(f"\n  uniform exchange: diff error {d_err:.1e} (diff {exact_diff:.4f}), mean-temperature error {m_err:.1e}")
    assert d_err < 1e-10 and m_err < 1e-10


def test_energy_conservation_with_hotspot():
    ops, areas, sites = setup()
    n = areas.shape[0]
    p = TwoTempParameters(C_e0=0.2, C_ph0=0.8, kappa_e=0.4, kappa_ph=0.05, G0=0.1)
    th_e, th_ph, h = run_twotemp(jnp.ones(n), jnp.ones(n), ops, p, 0.01, 150, sites=sites, sources_e=[HIT])
    inj = float(jnp.sum(h["injected"]))
    bal = abs(float(h["energy"][-1]) - inj) / inj
    print(f"\n  hotspot in the electrons: injected {inj:.6f}, final energy {float(h['energy'][-1]):.6f}, "
          f"balance {bal:.1e}; peak theta_e {float(h['max_theta_e'].max()):.3f}, "
          f"peak theta_ph {float(h['max_theta_ph'].max()):.3f}")
    assert bal < 1e-9 and abs(inj - HIT.energy) / HIT.energy < 1e-6


def test_zero_exchange_equals_one_temperature_electrons():
    ops, areas, sites = setup()
    n = areas.shape[0]
    p = TwoTempParameters(C_e0=0.3, C_ph0=0.7, kappa_e=0.4, kappa_ph=0.05, G0=0.0, escape_time=3.0)
    th_e, th_ph, _ = run_twotemp(jnp.ones(n), jnp.ones(n), ops, p, 0.01, 100, sites=sites, sources_e=[HIT])
    one = ThermalParameters(heat_capacity=0.3, conductivity=0.4)            # no escape on electrons
    th_1, _ = run_heat(jnp.ones(n), ops, one, 0.01, 100, sites=sites, sources=[HIT])
    err = float(jnp.abs(th_e - th_1).max())
    print(f"\n  G = 0: |theta_e - 1T(C_e)| = {err:.1e}; phonons stay at {float(jnp.abs(th_ph - 1).max()):.1e}")
    assert err < 1e-9 and float(jnp.abs(th_ph - 1).max()) < 1e-12


def test_strong_exchange_approaches_one_temperature():
    ops, areas, sites = setup()
    n = areas.shape[0]
    one = ThermalParameters(heat_capacity=1.0, conductivity=0.45)
    th_1, _ = run_heat(jnp.ones(n), ops, one, 0.01, 100, sites=sites, sources=[HIT])
    errs = []
    for G in (1e2, 1e4):
        p = TwoTempParameters(C_e0=0.3, C_ph0=0.7, kappa_e=0.4, kappa_ph=0.05, G0=G)
        th_e, th_ph, _ = run_twotemp(jnp.ones(n), jnp.ones(n), ops, p, 0.01, 100, sites=sites, sources_e=[HIT])
        errs.append(float(jnp.maximum(jnp.abs(th_e - th_1), jnp.abs(th_ph - th_1)).max()))
    print(f"\n  G -> inf: |2T - 1T(C_e + C_ph)| = {errs[0]:.1e} (G=1e2), {errs[1]:.1e} (G=1e4)")
    assert errs[1] < 1e-3 and errs[1] < errs[0] / 30


def test_gradient_wrt_hotspot():
    ops, areas, sites = setup()
    n = areas.shape[0]
    p = TwoTempParameters(C_e0=0.2, C_ph0=0.8, kappa_e=0.4, kappa_ph=0.05, G0=0.1, escape_time=5.0)
    probe = int(np.argmin(np.sum((np.asarray(sites) - np.array([1.2, 0.4])) ** 2, axis=1)))

    def f(q):
        hit = HIT._replace(center=(q[1], q[2]), energy=q[0])
        th_e, _, _ = run_twotemp(jnp.ones(n), jnp.ones(n), ops, p, 0.01, 60, sites=sites, sources_e=[hit])
        return th_e[probe]

    ad, fd, _ = finite_difference_gradient_check(f, jnp.asarray([2.0, 0.1, -0.2]), n_samples=3, h=1e-4)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  d theta_e(probe)/d(E, x0, y0): AD {ad}  FD {fd}  rel {rel:.1e}")
    assert rel < 1e-5
