"""
test_jax_scan_features.py — time-dependent bias, gauge pin, adaptive sub-stepping
===================================================================================
Follow-ups to the "defects found by verification" (paper §5.9):

  1. The scan path used to ignore the bias; the first fix only applied the
     t=0 current. Now a time-dependent `terminal_currents(t)` is scanned as a
     per-step schedule: must match the NumPy solver on a current ramp, also
     through checkpointed chunks.
  2. The klujax gauge pin sits on a terminal site (always solid), and moving
     it only shifts mu by a constant.
  3. Adaptive sub-stepping: invalid steps are split instead of only being
     flagged. dt=2e-3 must run clean with 3 halvings (it fails without), stay
     close to the converged dt=5e-4 solution, and be differentiable.

Run:
    pytest tdgl/test/test_jax_scan_features.py -v -s
"""

import time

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
from tdgl.test.test_topopt_material import crowding_mask
import tdgl.test.test_topopt_physics as P
from tdgl.topopt import VacuumModel, current_crowding, density_to_material, edge_currents

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]

N_RAMP = 400  # t = 0.2 at P.DT


def ramp(t):
    i = P.CURRENT * min(t / 0.1, 1.0)
    return dict(source=i, drain=-i)


def centered(mu):
    mu = np.asarray(mu)
    return mu - mu.mean()


def test_time_dependent_bias_matches_numpy():
    device = P.make_strip()
    ref = P.make_solver(TDGLSolver, device, N_RAMP, biased=False, terminal_currents=ramp)
    psi_np, mu_np = P.run_dispatch_loop(ref, N_RAMP)
    scan = P.make_solver(JaxTDGLSolverScan, device, N_RAMP, biased=False, terminal_currents=ramp)
    sched = scan.mu_boundary_schedule(N_RAMP, P.DT)
    assert sched.shape[0] == N_RAMP and not bool(jnp.all(sched == sched[0]))
    psi_sc, mu_sc, _ = scan.solve_scan(N_RAMP, dt=P.DT)
    d_psi = float(np.abs(np.abs(np.asarray(psi_sc)) - np.abs(psi_np)).max())
    d_mu = float(np.abs(centered(mu_sc) - centered(mu_np)).max())
    print(f"\n  current ramp 0 -> {P.CURRENT} uA over t=0.1: scan vs NumPy |psi| {d_psi:.1e}, "
          f"mu (centered) {d_mu:.1e}, mu range {np.ptp(mu_np):.2f}")
    assert d_psi < 1e-8 and d_mu < 1e-8

    # Same schedule through checkpointed chunks (37 does not divide 400).
    ops = scan._jax_ops
    args = (jnp.asarray(scan.psi_init), jnp.asarray(scan.mu_init), jnp.asarray(scan.epsilon),
            sched, ops, scan.gamma, scan.u, P.DT, N_RAMP)
    psi_ck, mu_ck, _ = run_tdgl_scan_from_ops(*args, checkpoint_every=37)
    assert float(jnp.abs(psi_ck - psi_sc).max()) < 1e-12
    print("PASS")


def test_gauge_pin_on_terminal_only_shifts_mu():
    scan = P.make_solver(JaxTDGLSolverScan, P.make_strip(), 200)
    ops = scan._jax_ops
    terminal_sites = np.concatenate([np.asarray(t.site_indices) for t in scan.terminal_info])
    assert ops.mu_pin in terminal_sites
    psi_a, mu_a, _ = scan.solve_scan(200, dt=P.DT)
    pin = ops.mu_pin
    try:
        ops.mu_pin = 0
        psi_b, mu_b, _ = scan.solve_scan(200, dt=P.DT)
    finally:
        ops.mu_pin = pin
    d_abs = float(jnp.abs(jnp.abs(psi_a) - jnp.abs(psi_b)).max())
    d_mu = float(np.abs(centered(mu_a) - centered(mu_b)).max())
    print(f"\n  pin {pin} vs 0: |psi| diff {d_abs:.1e}, centered mu diff {d_mu:.1e}")
    assert d_abs < 1e-10 and d_mu < 1e-10
    print("PASS")


T_SUB = 0.4
DT_BASE, LEVELS = 2e-3, 3


def test_substepping_runs_where_fixed_dt_fails():
    device = P.make_strip()
    scan = P.make_solver(JaxTDGLSolverScan, device, 10)
    n_base, n_ref = int(round(T_SUB / DT_BASE)), int(round(T_SUB / P.DT))
    with pytest.raises(RuntimeError):
        scan.solve_scan(n_base, dt=DT_BASE)  # plain fixed dt=2e-3 fails
    scan.solve_scan(n_base, dt=DT_BASE, max_substep_levels=LEVELS)  # compile
    t0 = time.perf_counter()
    psi_s, mu_s, _ = scan.solve_scan(n_base, dt=DT_BASE, max_substep_levels=LEVELS)
    jax.block_until_ready(psi_s)
    t_sub = time.perf_counter() - t0
    scan.solve_scan(n_ref, dt=P.DT)  # compile
    t0 = time.perf_counter()
    psi_r, mu_r, _ = scan.solve_scan(n_ref, dt=P.DT)
    jax.block_until_ready(psi_r)
    t_ref = time.perf_counter() - t0
    d_psi = float(jnp.abs(jnp.abs(psi_s) - jnp.abs(psi_r)).max())
    d_mu = float(np.abs(centered(mu_s) - centered(mu_r)).max())
    print(f"\n  t={T_SUB}: dt={DT_BASE} with {LEVELS} halvings ({t_sub:.2f}s) vs fixed dt={P.DT} "
          f"({t_ref:.2f}s): max ||psi|| diff {d_psi:.1e}, centered mu diff {d_mu:.1e} "
          f"(mu range {np.ptp(np.asarray(mu_r)):.2f})")
    assert d_psi < 0.05
    print("PASS")


def test_gradient_through_substepping():
    device = P.make_strip()
    solver = P.make_solver(JaxTDGLSolverScan, device, 10)
    ops = solver._jax_ops
    mask = crowding_mask(ops, np.asarray(device.mesh.sites))
    n_base = int(round(0.2 / DT_BASE))

    def objective(x):
        m = density_to_material(x, ops, radius=1.0, beta=4.0, void_model=VacuumModel(),
                                filter_tol=1e-12, filter_maxiter=5000)
        psi, mu, _ = run_tdgl_scan_from_ops(
            jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), m.epsilon,
            jnp.asarray(solver.mu_boundary), ops, solver.gamma, solver.u, DT_BASE, n_base,
            operator_data=m.operator_data, max_substep_levels=LEVELS)
        j_s, j_n = edge_currents(psi, mu, ops, m.operator_data)
        return current_crowding(j_s + j_n, ops, edge_mask=mask)

    x0 = jnp.asarray(np.random.default_rng(2).uniform(0.3, 0.9, len(device.mesh.sites)))
    ad, fd, _ = finite_difference_gradient_check(objective, x0, n_samples=8, h=1e-3)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  AD vs FD through sub-stepping (dt={DT_BASE}, {LEVELS} levels): rel diff {rel:.1e}")
    assert rel < 1e-2, rel
    print("PASS")
