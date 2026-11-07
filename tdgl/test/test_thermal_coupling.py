"""
test_thermal_coupling.py — THERMAL_ROADMAP.md phases T2 (one-way) and T3 (two-way)
====================================================================================
  T2  A time-dependent epsilon schedule in the scan reproduces the ORIGINAL
      NumPy TDGLSolver with a time-dependent `disorder_epsilon(r, *, t)`,
      also through checkpointed chunks.
  T3  Staggered TDGL + heat coupling (`thermal=` in the scan):
      a. with no load, no Joule heating and theta0 = 1 it is the isothermal
         solver;
      b. it matches the independent NumPy/SciPy reference
         (tdgl.thermal.reference.ThermalTDGLSolver: original TDGLSolver +
         direct-solve heat step) on a biased strip with a hotspot pulse,
         substrate escape and contact sinks; the hotspot suppresses |psi|;
      c. the coupled scheme converges at first order in dt;
      d. AD gradient w.r.t. the hotspot energy and position vs FD.

Run:
    pytest tdgl/test/test_thermal_coupling.py -v -s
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
from tdgl.solver.solver import TDGLSolver
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check
import tdgl.test.test_topopt_physics as P
from tdgl.thermal import GaussianHotspot, ThermalParameters, thermal_coupling
from tdgl.thermal.reference import ThermalTDGLSolver

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]

# |psi| relaxes on a time ~u = 5.79 (tau_0), so the horizons must be O(1) for
# epsilon(t) / the hotspot to change the physics measurably.
N = 200      # t = 0.1 at P.DT (thermal-off identity)
N_LONG = 1000  # t = 0.5
PARAMS = ThermalParameters(heat_capacity=1.0, conductivity=0.2, escape_time=2.0,
                           joule=1.0, contact_sink=5.0)
PULSE = GaussianHotspot(center=(0.0, 0.0), radius=0.6, energy=5.0, t0=0.03, duration=0.01)


def moving_suppression(r, *, t, vectorized=True):
    """epsilon(r, t): a Gaussian dip that deepens and drifts along the strip."""
    c = np.array([0.0, -1.0 + 2.0 * t])
    return 1.0 - (2.5 * min(t / 0.1, 1.0)) * np.exp(-np.sum((r - c) ** 2, axis=1) / 0.5)


def contacts(solver):
    mask = np.zeros(len(solver.operators.mesh.sites))
    for t in solver.terminal_info:
        mask[np.asarray(t.site_indices)] = 1.0
    return mask


def scan_args(solver, epsilon, dt, n):
    sched = solver.mu_boundary_schedule(n, dt)
    return (jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), epsilon,
            sched[0], solver._jax_ops, solver.gamma, solver.u, dt, n)


def test_T2_epsilon_schedule_matches_numpy_dynamic_epsilon():
    device = P.make_strip()
    n = N_LONG
    ref = P.make_solver(TDGLSolver, device, n, disorder_epsilon=moving_suppression)
    assert ref.dynamic_epsilon
    psi_np, _ = P.run_dispatch_loop(ref, n)
    scan = P.make_solver(JaxTDGLSolverScan, device, n, disorder_epsilon=moving_suppression)
    psi_sc, _, _ = scan.solve_scan(n, dt=P.DT)
    d = float(np.abs(np.abs(np.asarray(psi_sc)) - np.abs(psi_np)).max())
    static = P.make_solver(JaxTDGLSolverScan, device, n)
    psi_static, _, _ = static.solve_scan(n, dt=P.DT)
    effect = float(np.abs(np.abs(np.asarray(psi_static)) - np.abs(psi_np)).max())
    eps = scan.epsilon_schedule(n, P.DT)
    psi_ck, _, _ = run_tdgl_scan_from_ops(*scan_args(scan, eps, P.DT, n), checkpoint_every=37)
    d_ck = float(jnp.abs(psi_ck - psi_sc).max())
    print(f"\n  epsilon(r,t) schedule: scan vs NumPy |psi| {d:.1e} (effect of the schedule "
          f"{effect:.2f}); checkpointed vs plain {d_ck:.1e}")
    # The effect is modest (|psi| relaxes on ~u*gamma ~ 58 tau_0 in the
    # Kramer-Watts-Tobin model) but ~1e8 x the scan-vs-NumPy difference.
    assert d < 1e-8 and effect > 5e-3 and d_ck < 1e-12
    print("PASS")


def test_T3a_thermal_off_is_isothermal():
    device = P.make_strip()
    s = P.make_solver(JaxTDGLSolverScan, device, N)
    args = scan_args(s, jnp.asarray(s.epsilon), P.DT, N)
    psi0, mu0, _ = run_tdgl_scan_from_ops(*args)
    th = thermal_coupling(s._jax_ops, PARAMS._replace(joule=0.0), N, P.DT)
    psi1, mu1, _, theta, max_theta = run_tdgl_scan_from_ops(*args, thermal=th)
    d = float(jnp.abs(psi1 - psi0).max())
    print(f"\n  thermal=bath, no Joule: |psi| vs isothermal {d:.1e}; theta-1 max "
          f"{float(jnp.abs(theta - 1).max()):.1e}")
    assert d < 1e-12 and float(jnp.abs(theta - 1).max()) < 1e-12
    print("PASS")


def run_coupled(device, n, dt, energy=PULSE.energy, center=PULSE.center, picard=1):
    s = P.make_solver(JaxTDGLSolverScan, device, n)
    pulse = PULSE._replace(energy=energy, center=center)
    th = thermal_coupling(s._jax_ops, PARAMS, n, dt, sources=[pulse],
                          sites=np.asarray(device.mesh.sites), contact_mask=contacts(s))
    return s, run_tdgl_scan_from_ops(*scan_args(s, jnp.asarray(s.epsilon), dt, n), thermal=th,
                                     picard_iterations=picard)


def test_T3e_picard_converges_and_splitting_error_is_first_order():
    """Staggered (k=1) vs Picard-converged coupling: the iteration converges
    fast, and the splitting error (k=1 vs converged) is O(dt)."""
    device = P.make_strip()
    t_end = 0.06
    split = []
    for k_dt in (1, 2):
        dt = P.DT / k_dt
        n = int(round(t_end / dt))
        res = {k: run_coupled(device, n, dt, picard=k)[1] for k in (1, 2, 3, 5)}
        diff = {k: float(jnp.abs(res[k][3] - res[5][3]).max()) for k in (1, 2, 3)}
        dpsi = float(jnp.abs(jnp.abs(res[1][0]) - jnp.abs(res[5][0])).max())
        split.append((diff[1], dpsi))
        print(f"\n  dt={dt:.2e}: theta |k - k5| for k=1,2,3: {diff[1]:.1e} {diff[2]:.1e} {diff[3]:.1e}; "
              f"|psi| k1 vs k5 {dpsi:.1e}")
        assert diff[3] < 1e-3 * diff[1], "Picard iteration must converge"
    ratio = [a / b for a, b in zip(split[0], split[1])]
    print(f"  splitting error ratio dt -> dt/2: theta {ratio[0]:.2f}, |psi| {ratio[1]:.2f} (O(dt): 2)")
    assert all(1.6 < r < 2.5 for r in ratio)
    print("PASS")


def test_T3b_coupled_scan_matches_numpy_reference():
    device = P.make_strip()
    n = N_LONG
    s, (psi, mu, hist, theta, max_theta) = run_coupled(device, n, P.DT)
    assert not bool(jnp.isnan(hist).any())
    ref = P.make_solver(ThermalTDGLSolver, device, n, thermal_params=PARAMS, sources=[PULSE],
                        contact_mask=contacts(s))
    psi_np, _ = P.run_dispatch_loop(ref, n)
    d_psi = float(np.abs(np.abs(np.asarray(psi)) - np.abs(psi_np)).max())
    d_theta = float(np.abs(np.asarray(theta) - ref.theta).max())
    iso = P.make_solver(JaxTDGLSolverScan, device, n)
    psi_iso, _, _ = iso.solve_scan(n, dt=P.DT)
    sites = np.asarray(device.mesh.sites)
    near = np.sum((sites - np.asarray(PULSE.center)) ** 2, axis=1) < 0.6**2
    peak_k = int(np.argmax(np.asarray(max_theta)))
    print(f"\n  coupled scan vs NumPy reference: |psi| {d_psi:.1e}, theta {d_theta:.1e}; "
          f"peak theta {float(max_theta.max()):.3f} at t={(peak_k + 1) * P.DT:.3f}; "
          f"final theta max {float(theta.max()):.3f}; |psi| near hotspot "
          f"{np.abs(np.asarray(psi_iso))[near].mean():.3f} (isothermal) -> "
          f"{np.abs(np.asarray(psi))[near].mean():.3f}")
    assert d_psi < 1e-8 and d_theta < 1e-8
    # Expected size: d|psi|/dt ~ (epsilon - 1) / (u gamma) ~ -1.33 / 58 over the
    # ~0.3 tau_0 the spot stays hot -> ~ -0.007.
    assert np.abs(np.asarray(psi))[near].mean() < np.abs(np.asarray(psi_iso))[near].mean() - 3e-3
    print("PASS")


def test_T3c_coupling_error_is_first_order():
    device = P.make_strip()
    t_end = 0.06
    out = {}
    for k in (1, 2, 4):
        dt = P.DT / k
        _, (psi, _, _, theta, _) = run_coupled(device, int(round(t_end / dt)), dt)
        out[k] = (np.abs(np.asarray(psi)), np.asarray(theta))
    e1 = [np.abs(out[1][i] - out[4][i]).max() for i in (0, 1)]
    e2 = [np.abs(out[2][i] - out[4][i]).max() for i in (0, 1)]
    ratio = [a / b for a, b in zip(e1, e2)]
    print(f"\n  vs dt/4 at t={t_end}: |psi| err {e1[0]:.2e} (dt) {e2[0]:.2e} (dt/2) ratio "
          f"{ratio[0]:.2f}; theta err {e1[1]:.2e} {e2[1]:.2e} ratio {ratio[1]:.2f} "
          f"(first order: 3 vs a dt/4 reference)")
    assert all(r > 2.0 for r in ratio)
    print("PASS")


def test_T3d_gradient_wrt_hotspot():
    device = P.make_strip()
    n = 120
    s = P.make_solver(JaxTDGLSolverScan, device, n)
    sites = np.asarray(device.mesh.sites)
    mask = contacts(s)
    args = scan_args(s, jnp.asarray(s.epsilon), P.DT, n)
    near = jnp.asarray(np.sum(sites**2, axis=1) < 1.0)

    def suppression(p):  # p = (energy, x0)
        pulse = PULSE._replace(energy=p[0], center=(p[1], 0.0))
        th = thermal_coupling(s._jax_ops, PARAMS, n, P.DT, sources=[pulse], sites=sites,
                              contact_mask=mask)
        psi = run_tdgl_scan_from_ops(*args, thermal=th)[0]
        return jnp.sum(jnp.where(near, jnp.abs(psi) ** 2, 0.0)) / jnp.sum(near)

    p0 = jnp.asarray([1.5, 0.2])
    ad, fd, _ = finite_difference_gradient_check(suppression, p0, n_samples=2, h=1e-4)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  d<|psi|^2>_near / d(E, x0): AD {ad}  FD {fd}  rel diff {rel:.1e}")
    assert rel < 1e-4
    print("PASS")
