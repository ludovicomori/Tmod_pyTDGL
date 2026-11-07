"""
test_jax_gradient_check.py — Phase 5.1 + 5.2 + 5.7
===================================================
Phase 5.1  jax_solver / topopt import cleanly with jax and klujax absent
           (JAX_AVAILABLE=False is actually reachable).
Phase 5.2  CG Poisson-solve backend (poisson_backend="cg"): forward
           agreement with the klujax backend, that it actually runs
           without klujax available (device-independent, pure JAX), and
           that default CG settings converge (jax's cg reports no info).
Phase 5.7  Finite-difference gradient check: jax.grad(objective)(epsilon)
           through the scan loop must match central differences, for BOTH
           Poisson backends independently.

Run:
    pytest tdgl/test/test_jax_gradient_check.py -v -s
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import tdgl
from tdgl.geometry import box
from tdgl.solver.jax_solver import (
    JAX_AVAILABLE,
    KLUJAX_AVAILABLE,
    JaxTDGLSolverScan,
    mu_poisson_relative_residual,
    run_tdgl_scan_from_ops,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed")

MESH_EDGE = 0.8
FILM_SIZE = 6.0
DT = 0.05
N_STEPS = 6
ATOL = 1e-6


def make_device() -> tdgl.Device:
    layer = tdgl.Layer(coherence_length=1.0, london_lambda=2.0, thickness=0.1)
    film = tdgl.Polygon("film", points=box(FILM_SIZE, FILM_SIZE))
    device = tdgl.Device("small", layer=layer, film=film, length_units="um")
    device.make_mesh(max_edge_length=MESH_EDGE)
    return device


def make_options(output_file: str) -> tdgl.SolverOptions:
    return tdgl.SolverOptions(
        solve_time=N_STEPS * DT,
        dt_init=DT,
        dt_max=DT,
        adaptive=False,
        save_every=N_STEPS + 1,
        output_file=output_file,
    )


def finite_difference_gradient_check(objective_fn, x0: jnp.ndarray, *, n_samples=6, h=1e-5, seed=0):
    """Spot-check jax.grad(objective_fn)(x0) against central finite
    differences on a random subset of components (full FD costs O(N)
    objective evaluations — a subset still catches sign errors, missing
    terms, or wrong-operator bugs, at a fraction of the cost).

    Choose `h` for the objective at hand: round-off error is roughly
    1e-16 * |J| / h, so when per-component gradients are small relative to
    |J| the default h=1e-5 can be dominated by round-off. Sweep h (e.g.
    1e-2..1e-6) once per new objective and pick the plateau — see
    test_topopt_physics.py, where h=1e-5 gave a spurious 0.5% mismatch.

    Returns (ad_subset, fd_subset, indices) as numpy arrays.
    """
    x0 = jnp.asarray(x0)
    n = x0.shape[0]
    n_samples = min(n_samples, n)
    rng = np.random.default_rng(seed)
    indices = rng.choice(n, size=n_samples, replace=False)

    grad_full = jax.grad(objective_fn)(x0)
    ad_subset = np.asarray(grad_full)[indices]

    x0_np = np.asarray(x0)
    fd_subset = np.empty(n_samples)
    for k, i in enumerate(indices):
        x_plus = x0_np.copy()
        x_plus[i] += h
        x_minus = x0_np.copy()
        x_minus[i] -= h
        f_plus = float(objective_fn(jnp.asarray(x_plus)))
        f_minus = float(objective_fn(jnp.asarray(x_minus)))
        fd_subset[k] = (f_plus - f_minus) / (2 * h)

    return ad_subset, fd_subset, indices


@pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed")
def test_cg_agrees_with_klujax():
    """poisson_backend='cg' must produce the same trajectory as 'klujax'."""
    device = make_device()

    with tempfile.NamedTemporaryFile(suffix=".h5") as f_klu, \
         tempfile.NamedTemporaryFile(suffix=".h5") as f_cg:
        solver_klu = JaxTDGLSolverScan(device, make_options(f_klu.name), poisson_backend="klujax")
        psi_klu, mu_klu, _ = solver_klu.solve_scan(N_STEPS, dt=DT)

        solver_cg = JaxTDGLSolverScan(
            device, make_options(f_cg.name), poisson_backend="cg",
            cg_tol=1e-10, cg_maxiter=2000,
        )
        psi_cg, mu_cg, _ = solver_cg.solve_scan(N_STEPS, dt=DT)

    psi_diff = np.abs(np.abs(np.asarray(psi_klu)) - np.abs(np.asarray(psi_cg))).max()
    # mu is only defined up to an additive constant (gauge freedom, see
    # _mu_poisson_solve_cg) — compare mean-subtracted mu, not raw mu.
    mu_klu_np = np.asarray(mu_klu)
    mu_cg_np = np.asarray(mu_cg)
    mu_diff = np.abs(
        (mu_klu_np - mu_klu_np.mean()) - (mu_cg_np - mu_cg_np.mean())
    ).max()

    print(f"\n|psi| max diff (klujax vs cg): {psi_diff:.2e}")
    print(f"mu (mean-subtracted) max diff (klujax vs cg): {mu_diff:.2e}")

    assert np.allclose(np.abs(psi_klu), np.abs(psi_cg), atol=1e-5), f"|psi| diff = {psi_diff:.2e}"
    assert mu_diff < 1e-4, f"mu diff = {mu_diff:.2e}"
    print("PASS")


def test_cg_runs_without_klujax_dependency():
    """poisson_backend='cg' must not touch klujax at all (device-independent
    path) — construct+run a solver_scan purely through the CG backend."""
    device = make_device()
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        solver = JaxTDGLSolverScan(device, make_options(f.name), poisson_backend="cg")
        psi_f, mu_f, history = solver.solve_scan(N_STEPS, dt=DT)
    assert np.all(np.isfinite(np.asarray(psi_f)))
    assert np.all(np.isfinite(np.asarray(mu_f)))
    assert history.shape == (N_STEPS,)
    assert float(history[-1]) > 0
    print("PASS")


def test_imports_without_jax():
    """With jax and klujax unimportable, jax_solver and topopt must still
    import and report JAX_AVAILABLE=False — not die on a module-level
    jax.jit NameError. Runs in a subprocess so the blocked imports can't
    leak into this test session's already-imported jax."""
    code = (
        "import sys\n"
        "sys.modules['jax'] = None\n"
        "sys.modules['klujax'] = None\n"
        "import tdgl.solver.jax_solver as js\n"
        "import tdgl.topopt.density\n"
        "assert js.JAX_AVAILABLE is False, js.JAX_AVAILABLE\n"
        "assert js.KLUJAX_AVAILABLE is False, js.KLUJAX_AVAILABLE\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    print("PASS")


def test_cg_default_settings_converge():
    """jax.scipy's cg never reports convergence (info is always None), so
    check the residual directly: default cg_tol/cg_maxiter must actually
    solve the mu Poisson system on the test mesh. rhs is a random field
    made compatible (area-weighted zero mean, see _mu_poisson_solve_cg)."""
    device = make_device()
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        solver = JaxTDGLSolverScan(device, make_options(f.name), poisson_backend="cg")
    jax_ops = solver._jax_ops
    areas = np.asarray(jax_ops.areas)
    rng = np.random.default_rng(0)
    r = rng.standard_normal(areas.shape[0])
    rhs = jnp.asarray(r - (areas * r).sum() / areas.sum())

    mu = jax_ops.mu_poisson_solve_cg(rhs)
    residual = float(mu_poisson_relative_residual(jax_ops.mu_laplacian_bcoo, mu, rhs))
    print(f"\nrelative residual at default CG settings: {residual:.2e}")
    assert residual < 1e-6, f"CG did not converge: relative residual {residual:.2e}"
    print("PASS")


@pytest.mark.parametrize(
    "poisson_backend",
    [
        pytest.param(
            "klujax",
            marks=pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
        ),
        "cg",
    ],
)
def test_gradient_matches_finite_difference(poisson_backend):
    """jax.grad(objective)(epsilon) through the scan loop must match central
    finite differences, independently for each Poisson backend."""
    device = make_device()
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        options = make_options(f.name)
        kwargs = dict(poisson_backend=poisson_backend)
        if poisson_backend == "cg":
            kwargs.update(cg_tol=1e-10, cg_maxiter=2000)
        solver = JaxTDGLSolverScan(device, options, **kwargs)
        jax_ops = solver._jax_ops
        psi_init = jnp.array(solver.psi_init)
        mu_init = jnp.array(solver.mu_init)
        mu_boundary = jnp.array(solver.mu_boundary)
        epsilon0 = jnp.array(solver.epsilon)
        gamma, u = solver.gamma, solver.u
        cg_tol, cg_atol, cg_maxiter = solver.cg_tol, solver.cg_atol, solver.cg_maxiter

    def objective(epsilon):
        psi_f, _mu, _hist = run_tdgl_scan_from_ops(
            psi_init, mu_init, epsilon, mu_boundary, jax_ops,
            gamma, u, DT, N_STEPS,
            poisson_backend, cg_tol, cg_atol, cg_maxiter,
        )
        return jnp.mean(jnp.abs(psi_f))

    ad_subset, fd_subset, indices = finite_difference_gradient_check(
        objective, epsilon0, n_samples=6, h=1e-5,
    )
    max_abs_diff = np.abs(ad_subset - fd_subset).max()
    print(f"\n[{poisson_backend}] AD vs FD at {len(indices)} sampled sites:")
    print(f"  AD: {ad_subset}")
    print(f"  FD: {fd_subset}")
    print(f"  max abs diff: {max_abs_diff:.2e}")

    assert np.allclose(ad_subset, fd_subset, atol=1e-3, rtol=1e-2), (
        f"[{poisson_backend}] gradient check failed: max abs diff = {max_abs_diff:.2e}"
    )
    print("PASS")


if __name__ == "__main__":
    print("=" * 65)
    if KLUJAX_AVAILABLE:
        print("test_cg_agrees_with_klujax")
        test_cg_agrees_with_klujax()

    print("\ntest_cg_runs_without_klujax_dependency")
    test_cg_runs_without_klujax_dependency()

    for backend in (["klujax", "cg"] if KLUJAX_AVAILABLE else ["cg"]):
        print(f"\ntest_gradient_matches_finite_difference[{backend}]")
        test_gradient_matches_finite_difference(backend)

    print("\nAll gradient-check tests passed.")
