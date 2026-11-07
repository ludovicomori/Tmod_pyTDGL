"""
test_twotemp_coupling.py — TWO_TEMPERATURE_ROADMAP.md phase 2T2: 2T inside the TDGL scan
=========================================================================================
The two-temperature model is selected by passing a TwoTempCoupling as
`thermal=`; epsilon comes from theta_e, Joule heat goes to the electrons.

  (a) G = 0, no phonon load, no escape on electrons: identical (to CG
      tolerance) to the one-temperature coupled run with C = C_e, kappa =
      kappa_e; the phonons stay at the bath.
  (b) G -> infinity: approaches the one-temperature coupled run with
      C = C_e + C_ph (error ~ 1/G).
  (c) Phonon-mediated suppression: heat put ONLY into the phonons lowers |psi|
      through the exchange (and not at all with G = 0).
  (d) AD vs FD of the belt-type objective w.r.t. the hit energy and the
      exchange G0.
"""

import numpy as np
import pytest

import jax.numpy as jnp

from tdgl.solver.jax_solver import (
    JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan, run_tdgl_scan_from_ops,
)
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check
import tdgl.test.test_topopt_physics as P
from tdgl.thermal import (
    GaussianHotspot, ThermalParameters, TwoTempParameters, thermal_coupling, twotemp_coupling,
)

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]

N = 400                       # t = 0.2 at P.DT
HIT = GaussianHotspot(center=(0.0, 0.0), radius=0.8, energy=3.0, t0=0.05, duration=0.01)


def run(s, thermal):
    return run_tdgl_scan_from_ops(jnp.asarray(s.psi_init), jnp.asarray(s.mu_init),
                                  jnp.ones(len(s.sites)), jnp.asarray(s.mu_boundary), s._jax_ops,
                                  s.gamma, s.u, P.DT, N, thermal=thermal)


def setup():
    device = P.make_strip()
    s = P.make_solver(JaxTDGLSolverScan, device, N)
    return s, np.asarray(device.mesh.sites)


def test_zero_exchange_equals_one_temperature():
    s, sites = setup()
    p2 = TwoTempParameters(C_e0=0.3, C_ph0=0.7, kappa_e=0.4, kappa_ph=0.05, G0=0.0, escape_time=2.0, joule=1.0)
    out2 = run(s, twotemp_coupling(s._jax_ops, p2, N, P.DT, sources_e=[HIT], sites=sites))
    p1 = ThermalParameters(heat_capacity=0.3, conductivity=0.4, joule=1.0)          # no escape (electrons)
    out1 = run(s, thermal_coupling(s._jax_ops, p1, N, P.DT, sources=[HIT], sites=sites))
    assert len(out2) == 6 and len(out1) == 5
    d_psi = float(jnp.abs(out2[0] - out1[0]).max())
    d_th = float(jnp.abs(out2[3] - out1[3]).max())
    print(f"\n  G = 0: |psi| diff {d_psi:.1e}, theta_e vs 1T(C_e) {d_th:.1e}, "
          f"phonons {float(jnp.abs(out2[5] - 1).max()):.1e} from the bath")
    assert d_psi < 1e-9 and d_th < 1e-9 and float(jnp.abs(out2[5] - 1).max()) < 1e-12


def test_strong_exchange_approaches_one_temperature():
    s, sites = setup()
    p1 = ThermalParameters(heat_capacity=1.0, conductivity=0.45, joule=1.0)
    out1 = run(s, thermal_coupling(s._jax_ops, p1, N, P.DT, sources=[HIT], sites=sites))
    errs = []
    for G in (1e2, 1e4):
        p2 = TwoTempParameters(C_e0=0.3, C_ph0=0.7, kappa_e=0.4, kappa_ph=0.05, G0=G, joule=1.0)
        out2 = run(s, twotemp_coupling(s._jax_ops, p2, N, P.DT, sources_e=[HIT], sites=sites))
        errs.append(float(jnp.abs(out2[3] - out1[3]).max()))
    print(f"\n  G -> inf: |theta_e - 1T(C_e + C_ph)| = {errs[0]:.1e} (G=1e2), {errs[1]:.1e} (G=1e4)")
    assert errs[1] < 1e-3 and errs[1] < errs[0] / 30


def test_phonon_heat_suppresses_psi_through_the_exchange():
    s, sites = setup()
    near = np.sum(sites**2, axis=1) < 0.8**2
    hot_ph = HIT._replace(energy=6.0)
    res = {}
    for G in (0.0, 2.0):
        p2 = TwoTempParameters(C_e0=0.2, C_ph0=0.8, kappa_e=0.4, kappa_ph=0.05, G0=G, joule=1.0)
        # baseline: the same 2T run without the phonon load (Joule heating still on)
        base = run(s, twotemp_coupling(s._jax_ops, p2, N, P.DT, sites=sites))
        out = run(s, twotemp_coupling(s._jax_ops, p2, N, P.DT, sources_ph=[hot_ph], sites=sites))
        res[G] = dict(psi_base=float(np.abs(np.asarray(base[0]))[near].mean()),
                      psi=float(np.abs(np.asarray(out[0]))[near].mean()),
                      th_e=float(out[3].max()), th_ph=float(out[5].max()))
    r0, r2 = res[0.0], res[2.0]
    print(f"\n  heat only into the phonons: |psi| near the spot without / with the phonon load: "
          f"G=0 {r0['psi_base']:.5f} / {r0['psi']:.5f}; G=2 {r2['psi_base']:.5f} / {r2['psi']:.5f}; "
          f"max theta_e {r0['th_e']:.3f} (G=0) / {r2['th_e']:.3f} (G=2), max theta_ph {r0['th_ph']:.3f} / "
          f"{r2['th_ph']:.3f}")
    assert abs(r0["psi"] - r0["psi_base"]) < 1e-9, "without exchange, phonon heat must not reach TDGL"
    assert r2["th_e"] > 1.5 and r2["psi"] < r2["psi_base"] - 1e-4, "with exchange it must"


def test_gradient_through_coupled_two_temperature_scan():
    s, sites = setup()
    near = jnp.asarray((np.sum(sites**2, axis=1) < 1.0).astype(float))

    def f(q):                                             # q = (energy, G0)
        p2 = TwoTempParameters(C_e0=0.3, C_ph0=0.7, kappa_e=0.4, kappa_ph=0.05, G0=q[1], escape_time=2.0)
        out = run(s, twotemp_coupling(s._jax_ops, p2, N, P.DT, sources_e=[HIT._replace(energy=q[0])],
                                      sites=sites))
        return jnp.sum(near * jnp.abs(out[0]) ** 2) / jnp.sum(near)

    ad, fd, _ = finite_difference_gradient_check(f, jnp.asarray([3.0, 0.5]), n_samples=2, h=1e-3)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  d<|psi|^2>_near / d(E, G0): AD {ad}  FD {fd}  rel {rel:.1e}")
    assert rel < 1e-5
