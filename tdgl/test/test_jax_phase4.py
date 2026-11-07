"""
test_jax_phase4.py — Phase 4 tests: lax.scan loop + AD + benchmark
====================================================================
Tests:
  1. scan_agrees_with_loop   — lax.scan gives same result as Python dispatch loop
  2. test_ad_through_scan    — jax.grad works end-to-end through the scan
  3. benchmark               — lax.scan vs Python loop timing

Place at:  py-tdgl/tdgl/test/test_jax_phase4.py
Run:       python tdgl/test/test_jax_phase4.py
           pytest tdgl/test/test_jax_phase4.py -v -s
"""

import time
import tempfile
import numpy as np
import pytest

import jax
import jax.numpy as jnp

import tdgl
from tdgl.geometry import box
from tdgl.solver.solver import TDGLSolver
from tdgl.solver.runner import RunningState
from tdgl.solver.jax_solver import (
    JaxTDGLSolver,
    JaxTDGLSolverScan,
    run_tdgl_scan_from_ops,
    run_tdgl_scan_jit,
)

# ── shared parameters ─────────────────────────────────────────────────────────
MESH_EDGE = 0.6
FILM_SIZE = 8.0
DT        = 0.05
N_STEPS   = 30
ATOL      = 1e-5


def make_device():
    layer  = tdgl.Layer(coherence_length=1.0, london_lambda=2.0, thickness=0.1)
    film   = tdgl.Polygon("film", points=box(FILM_SIZE, FILM_SIZE))
    device = tdgl.Device("sq", layer=layer, film=film, length_units="um")
    device.make_mesh(max_edge_length=MESH_EDGE)
    return device


def make_options(output_file):
    return tdgl.SolverOptions(
        solve_time=N_STEPS * DT,
        dt_init=DT, dt_max=DT,
        adaptive=False,
        save_every=N_STEPS + 1,
        output_file=output_file,
    )


def step_loop(solver, n_steps):
    """Drive solver.update() for n_steps, return (psi, mu) as numpy arrays."""
    psi = solver.psi_init.copy()
    mu  = solver.mu_init.copy()
    sc  = np.zeros(solver.num_edges)
    nc  = np.zeros(solver.num_edges)
    ai  = np.zeros((solver.num_edges, 2))
    dt  = DT
    rs  = RunningState({"dt": 1}, n_steps)
    for step in range(n_steps):
        r = solver.update(
            {"step": step, "time": step * dt}, rs, dt,
            psi=psi, mu=mu, supercurrent=sc,
            normal_current=nc, induced_vector_potential=ai,
        )
        dt, psi, mu, sc, nc, ai = (
            r.dt, r.psi, r.mu, r.supercurrent, r.normal_current, r.A_induced
        )
    return np.asarray(psi), np.asarray(mu)


# ── tests ─────────────────────────────────────────────────────────────────────

def test_scan_agrees_with_loop():
    """lax.scan must produce identical |ψ| and μ to the Python dispatch loop."""
    device = make_device()
    print(f"\nMesh: {len(device.mesh.sites)} sites, {len(device.mesh.edge_mesh.edges)} edges")

    with tempfile.NamedTemporaryFile(suffix=".h5") as f_loop, \
         tempfile.NamedTemporaryFile(suffix=".h5") as f_scan:

        # Python dispatch loop (Phase 1+2+3)
        solver_loop = JaxTDGLSolver(device, make_options(f_loop.name))
        psi_loop, mu_loop = step_loop(solver_loop, N_STEPS)

        # lax.scan (Phase 4) via JaxTDGLSolverScan.solve_scan()
        solver_scan = JaxTDGLSolverScan(device, make_options(f_scan.name))
        psi_scan, mu_scan, history = solver_scan.solve_scan(N_STEPS, dt=DT)
        psi_scan = np.asarray(psi_scan)
        mu_scan  = np.asarray(mu_scan)

    psi_diff = np.abs(np.abs(psi_loop) - np.abs(psi_scan)).max()
    mu_diff  = np.abs(mu_loop - mu_scan).max()
    print(f"|ψ| max diff (loop vs scan): {psi_diff:.2e}")
    print(f"μ   max diff (loop vs scan): {mu_diff:.2e}")
    print(f"history shape: {history.shape}  (mean |ψ| per step)")

    assert np.allclose(np.abs(psi_loop), np.abs(psi_scan), atol=ATOL), \
        f"|ψ| max diff = {psi_diff:.2e}"
    assert np.allclose(mu_loop, mu_scan, atol=ATOL), \
        f"μ max diff = {mu_diff:.2e}"
    assert history.shape == (N_STEPS,)
    assert float(history[-1]) > 0   # |ψ| should be nonzero
    print("PASS")


def test_ad_through_scan():
    """jax.grad must flow end-to-end through the full scan loop."""
    device = make_device()

    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        solver = JaxTDGLSolverScan(device, make_options(f.name))
        jax_ops     = solver._jax_ops
        psi_init    = jnp.array(solver.psi_init)
        mu_init     = jnp.array(solver.mu_init)
        mu_boundary = jnp.array(solver.mu_boundary)
        epsilon0    = jnp.array(solver.epsilon)
        gamma, u    = solver.gamma, solver.u

    # Short run for speed
    N_AD = 5

    def objective(epsilon):
        psi_f, _mu, _hist = run_tdgl_scan_from_ops(
                psi_init, mu_init, epsilon, mu_boundary,
                jax_ops, float(gamma), float(u), float(DT), N_AD,
            )
        return jnp.mean(jnp.abs(psi_f))

    # Forward pass
    val = objective(epsilon0)
    print(f"\nForward pass mean|ψ|: {float(val):.6f}")
    assert float(val) > 0

    # Gradient
    grad = jax.grad(objective)(epsilon0)
    grad_norm = float(jnp.linalg.norm(grad))
    print(f"grad(mean|ψ|)/d(epsilon) norm: {grad_norm:.4f}  (nonzero = AD works)")
    assert grad_norm > 0, "Gradient is zero — AD is broken"
    assert grad.shape == epsilon0.shape
    print("PASS")


def test_benchmark():
    """Compare timing: NumPy baseline vs JAX dispatch loop vs lax.scan."""
    device = make_device()
    N_WARMUP = 5
    N_BENCH  = 50
    DT_BENCH = DT

    def make_bench_opts(f):
        return tdgl.SolverOptions(
            solve_time=(N_WARMUP + N_BENCH) * DT_BENCH,
            dt_init=DT_BENCH, dt_max=DT_BENCH,
            adaptive=False, save_every=9999, output_file=f,
        )

    def time_dispatch(SolverClass, label):
        with tempfile.NamedTemporaryFile(suffix=".h5") as f:
            s = SolverClass(device, make_bench_opts(f.name))
            psi = s.psi_init.copy()
            mu  = s.mu_init.copy()
            sc  = np.zeros(s.num_edges)
            nc  = np.zeros(s.num_edges)
            ai  = np.zeros((s.num_edges, 2))
            dt  = DT_BENCH
            rs  = RunningState({"dt": 1}, N_WARMUP + N_BENCH)
            for step in range(N_WARMUP):
                r = s.update({"step": step, "time": step * dt}, rs, dt,
                             psi=psi, mu=mu, supercurrent=sc,
                             normal_current=nc, induced_vector_potential=ai)
                dt, psi, mu, sc, nc, ai = (
                    r.dt, r.psi, r.mu, r.supercurrent, r.normal_current, r.A_induced)
            t0 = time.perf_counter()
            for step in range(N_WARMUP, N_WARMUP + N_BENCH):
                r = s.update({"step": step, "time": step * dt}, rs, dt,
                             psi=psi, mu=mu, supercurrent=sc,
                             normal_current=nc, induced_vector_potential=ai)
                dt, psi, mu, sc, nc, ai = (
                    r.dt, r.psi, r.mu, r.supercurrent, r.normal_current, r.A_induced)
            if hasattr(psi, "block_until_ready"):
                psi.block_until_ready()
            t1 = time.perf_counter()
        ms = (t1 - t0) * 1000
        print(f"  {label:<42} {ms:7.1f} ms  ({ms/N_BENCH:.3f} ms/step)")
        return ms / N_BENCH

    def time_scan(label):
        with tempfile.NamedTemporaryFile(suffix=".h5") as f:
            s = JaxTDGLSolverScan(device, make_bench_opts(f.name))
            # warmup compile
            pf, mf, _ = s.solve_scan(N_WARMUP, dt=DT_BENCH)
            pf.block_until_ready()
            # bench
            t0 = time.perf_counter()
            pf, mf, _ = s.solve_scan(N_BENCH, dt=DT_BENCH)
            pf.block_until_ready()
            t1 = time.perf_counter()
        ms = (t1 - t0) * 1000
        print(f"  {label:<42} {ms:7.1f} ms  ({ms/N_BENCH:.3f} ms/step)")
        return ms / N_BENCH

    N = len(device.mesh.sites)
    E = len(device.mesh.edge_mesh.edges)
    print(f"\nBenchmark — mesh {N} sites, {E} edges  |  {N_BENCH} steps, dt={DT_BENCH}")
    print(f"{'─'*65}")
    t_np   = time_dispatch(TDGLSolver,         "NumPy/SciPy baseline")
    t_loop = time_dispatch(JaxTDGLSolver,       "JAX Phase1+2+3 (Python loop)")
    t_scan = time_scan(                         "JAX Phase4 (lax.scan)")
    print(f"{'─'*65}")
    scan_faster = t_scan < t_loop
    print(f"  Scan vs Python loop:  {t_loop/t_scan:.1f}x {'faster' if scan_faster else 'slower (BCOO CPU recompile overhead)'}")
    print(f"  Scan vs NumPy:        {t_np/t_scan:.2f}x")
    print()
    print("  CPU note: BCOO matmul has fixed overhead per kernel launch on CPU.")
    print("  lax.scan benefit is Python dispatch elimination (~4ms/step saved).")
    print("  On GPU: XLA fuses ops across scan steps → large speedup over NumPy.")
    print("  Benchmark with JAX_ENABLE_X64=1 and CUDA jaxlib to see GPU gains.")

    # Correctness: scan result must still agree with NumPy
    with tempfile.NamedTemporaryFile(suffix=".h5") as fn, \
         tempfile.NamedTemporaryFile(suffix=".h5") as fs:
        psi_np, _  = step_loop(TDGLSolver(device, make_options(fn.name)), N_STEPS)
        sc         = JaxTDGLSolverScan(device, make_options(fs.name))
        psi_sc, _, _ = sc.solve_scan(N_STEPS, dt=DT)
    diff = np.abs(np.abs(psi_np) - np.abs(np.asarray(psi_sc))).max()
    print(f"\n  scan vs NumPy |ψ| max diff after {N_STEPS} steps: {diff:.2e}")
    assert diff < ATOL * 10, f"scan diverged from NumPy: {diff:.2e}"
    print("PASS")


# ── runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("test_scan_agrees_with_loop")
    test_scan_agrees_with_loop()

    print("\ntest_ad_through_scan")
    test_ad_through_scan()

    print("\ntest_benchmark")
    test_benchmark()

    print("\nAll Phase 4 tests passed.")
