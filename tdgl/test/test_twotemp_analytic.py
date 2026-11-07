"""
test_twotemp_analytic.py — 2T solver vs a hierarchy of analytical / independent references
===========================================================================================
(tdgl/thermal/twotemp_reference.py; TWO_TEMPERATURE_ROADMAP "Analytical benchmarks")

  L1  one eigenmode of the MESH's own Laplacian (generalized eigenproblem
      -D L v = mu D v): diffusion in both baths, exchange and escape reduce
      to a 2x2 system; backward Euler must match ((I - dt M)^-1)^n exactly
      (no discretization error left), and converge at first order to expm(M t).
  L2  linear Gaussian hotspot in the plane vs the semi-analytic Hankel
      solution (fast and slow branches): electron and phonon temperatures at
      three times spanning spike, hand-over and tail.
  L3  nonlinear hotspot (C_e ~ th_e, C_ph ~ th_ph^3, G ~ thbar^4, escape) vs an
      independent radial finite-volume + BDF solution.
"""

import numpy as np
import pytest
from scipy.linalg import eigh

import jax.numpy as jnp

from tdgl.solver.jax_solver import JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan
import tdgl.test.test_topopt_physics as P
from tdgl.thermal import TwoTempParameters, run_twotemp
from tdgl.thermal.twotemp_reference import (
    gaussian_hotspot, mode_backward_euler, mode_continuous, radial_hotspot,
)

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


def mesh(edge, size):
    s = P.make_solver(JaxTDGLSolverScan, P.make_square(edge, size=size), 10)
    o = s._jax_ops
    return o, np.asarray(o.areas), np.asarray(s.sites)


def test_L1_eigenmode_exact_and_first_order():
    o, areas, sites = mesh(0.8, 8.0)
    D = np.diag(areas)
    L = np.asarray(o.mu_laplacian_bcoo.todense())
    mu_all, V = eigh(-(D @ L), D)                     # D-orthonormal eigenvectors
    j = 4
    mu, v = float(mu_all[j]), V[:, j]
    par = dict(C_e=0.3, C_ph=0.7, k_e=0.5, k_ph=0.08, G=0.6, tau_esc=3.0)
    p = TwoTempParameters(C_e0=par["C_e"], C_ph0=par["C_ph"], kappa_e=par["k_e"], kappa_ph=par["k_ph"],
                          G0=par["G"], escape_time=par["tau_esc"])
    a, b = 0.8, 0.2
    amp = 0.5 / np.abs(v).max()
    th_e0 = jnp.asarray(1 + a * amp * v)
    th_ph0 = jnp.asarray(1 + b * amp * v)
    errs = []
    for dt, n in ((0.02, 50), (0.01, 100)):
        th_e, th_ph, _ = run_twotemp(th_e0, th_ph0, o, p, dt, n)
        e = v @ D @ (np.asarray(th_e) - 1) / amp           # projections on the mode
        q = v @ D @ (np.asarray(th_ph) - 1) / amp
        be = mode_backward_euler([a, b], dt, n, mu=mu, **par)
        resid = np.abs(np.asarray(th_e) - 1 - e * amp * v).max()
        assert np.abs(np.array([e, q]) - be).max() < 1e-9 and resid < 1e-9, (e, q, be, resid)
        cont = mode_continuous([a, b], dt * n, mu=mu, **par)
        errs.append(np.abs(np.array([e, q]) - cont).max())
    print(f"\n  L1 mode mu={mu:.3f}: backward Euler reproduced exactly (< 1e-9); vs expm: "
          f"{errs[0]:.2e} (dt=0.02), {errs[1]:.2e} (dt=0.01), ratio {errs[0] / errs[1]:.2f}")
    assert 1.8 < errs[0] / errs[1] < 2.2


def test_L2_linear_hotspot_vs_hankel():
    o, areas, sites = mesh(0.4, 24.0)
    E, s0 = 2.0, 1.0
    par = dict(C_e=0.2, C_ph=0.8, k_e=0.4, k_ph=0.04, G=0.1)              # tau_e-ph = 2
    p = TwoTempParameters(C_e0=par["C_e"], C_ph0=par["C_ph"], kappa_e=par["k_e"], kappa_ph=par["k_ph"],
                          G0=par["G"])
    r = np.linalg.norm(sites, axis=1)
    th_e = jnp.asarray(1 + E / (par["C_e"] * 2 * np.pi * s0**2) * np.exp(-r**2 / (2 * s0**2)))
    th_ph = jnp.ones(len(r))
    dt, t_prev = 0.0025, 0.0
    inner = r < 4.0
    for t in (0.5, 2.0, 4.0):
        n = int(round((t - t_prev) / dt))
        th_e, th_ph, _ = run_twotemp(th_e, th_ph, o, p, dt, n)
        t_prev = t
        ref_e, ref_p = gaussian_hotspot(r[inner], t, E, s0, **par)
        num_e, num_p = np.asarray(th_e)[inner] - 1, np.asarray(th_ph)[inner] - 1
        err_e = np.abs(num_e - ref_e).max() / ref_e.max()
        err_p = np.abs(num_p - ref_p).max() / ref_p.max()
        print(f"\n  L2 t={t}: peak theta_e-1 {ref_e.max():.4f}, theta_ph-1 {ref_p.max():.4f}; "
              f"rel. errors {err_e:.2e} / {err_p:.2e}", end="")
        assert err_e < 0.02 and err_p < 0.02


def test_L3_nonlinear_hotspot_vs_radial_reference():
    o, areas, sites = mesh(0.4, 24.0)
    E, s0 = 3.0, 1.0
    par = dict(C_e0=0.2, C_ph0=0.8, k_e=0.4, k_ph=0.04, G0=0.1, tau_esc=5.0, n_e=1.0, n_ph=3.0,
               p_exchange=4.0)
    times = [0.5, 2.0, 4.0]
    rc, ref_e, ref_p = radial_hotspot(times, E, s0, **par)
    p = TwoTempParameters(C_e0=par["C_e0"], C_ph0=par["C_ph0"], kappa_e=par["k_e"], kappa_ph=par["k_ph"],
                          G0=par["G0"], escape_time=par["tau_esc"], n_e=par["n_e"], n_ph=par["n_ph"],
                          p_exchange=par["p_exchange"])
    r = np.linalg.norm(sites, axis=1)
    e_area = E / (2 * np.pi * s0**2) * np.exp(-r**2 / (2 * s0**2))
    th_e = jnp.asarray((1 + (par["n_e"] + 1) * e_area / par["C_e0"]) ** (1 / (par["n_e"] + 1)))
    th_ph = jnp.ones(len(r))
    dt, t_prev = 0.0025, 0.0
    inner = r < 4.0
    for k, t in enumerate(times):
        n = int(round((t - t_prev) / dt))
        th_e, th_ph, _ = run_twotemp(th_e, th_ph, o, p, dt, n)
        t_prev = t
        re = np.interp(r[inner], rc, ref_e[k]) - 1
        rp = np.interp(r[inner], rc, ref_p[k]) - 1
        err_e = np.abs(np.asarray(th_e)[inner] - 1 - re).max() / re.max()
        err_p = np.abs(np.asarray(th_ph)[inner] - 1 - rp).max() / rp.max()
        print(f"\n  L3 t={t}: peak theta_e {1 + re.max():.3f}, theta_ph {1 + rp.max():.3f}; "
              f"rel. errors {err_e:.2e} / {err_p:.2e}", end="")
        assert err_e < 0.03 and err_p < 0.03
