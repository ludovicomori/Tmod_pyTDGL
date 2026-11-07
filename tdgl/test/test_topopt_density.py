"""
test_topopt_density.py — Phase 6 validation
==============================================
Cheap closed-form sanity checks (no finite differences needed) plus the
Phase 5.7-style finite-difference gradient check through the *whole*
composed pipeline (x -> density_to_epsilon -> run_tdgl_scan_from_ops ->
objective) — the filter's CG solve is a new differentiable link in the
chain and needs its own check, not just a re-use of the epsilon-only check
from Phase 5.2.

Run:
    pytest tdgl/test/test_topopt_density.py -v -s
"""

import tempfile

import numpy as np
import pytest

import jax.numpy as jnp

import tdgl
from tdgl.geometry import box
from tdgl.solver.jax_solver import JAX_AVAILABLE, JaxTDGLSolverScan, run_tdgl_scan_from_ops
from tdgl.topopt.density import (
    density_to_epsilon,
    filter_density,
    heaviside_projection,
    simp_interpolate_epsilon,
)
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed")

MESH_EDGE = 0.8
FILM_SIZE = 6.0
DT = 0.05
N_STEPS = 6
RADIUS = 1.0
BETA = 4.0
EPSILON_MIN = -5.0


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


def make_jax_ops():
    device = make_device()
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        solver = JaxTDGLSolverScan(device, make_options(f.name))
        return solver, solver._jax_ops


# ── 6.3: filter closed-form sanity checks (no FD needed) ──────────────────

def test_filter_preserves_constant():
    """L @ const = 0 by construction (zero row-sum), so a constant x must
    filter to itself exactly, for any radius."""
    _solver, jax_ops = make_jax_ops()
    n = jax_ops.areas.shape[0]
    x_const = 0.7 * jnp.ones(n)
    for radius in (0.1, 1.0, 5.0):
        x_filt = filter_density(x_const, jax_ops, radius, tol=1e-12, maxiter=5000)
        max_diff = float(jnp.abs(x_filt - x_const).max())
        print(f"radius={radius}: max diff from constant = {max_diff:.2e}")
        assert max_diff < 1e-6, f"radius={radius}: max diff = {max_diff:.2e}"
    print("PASS")


def test_filter_smooths_delta():
    """A single-site spike should spread to neighboring sites after
    filtering — a nonconstant-input smoke test with a clear expected
    direction of change (mass spreads out, peak value drops)."""
    _solver, jax_ops = make_jax_ops()
    n = jax_ops.areas.shape[0]
    x_delta = jnp.zeros(n).at[0].set(1.0)
    x_filt = filter_density(x_delta, jax_ops, radius=1.0, tol=1e-10, maxiter=2000)

    x_filt_np = np.asarray(x_filt)
    print(f"\npeak before: {float(x_delta.max()):.4f}, after: {x_filt_np.max():.4f}")
    print(f"nonzero sites before: {int((np.asarray(x_delta) != 0).sum())}, "
          f"after (>1e-6): {int((x_filt_np > 1e-6).sum())}")

    assert x_filt_np.max() < 1.0, "filtering must reduce the peak value"
    assert (x_filt_np > 1e-6).sum() > 1, "filtering must spread mass to more than one site"
    print("PASS")


# ── 6.4: projection closed-form sanity checks ──────────────────────────────

def test_projection_symmetry_at_eta():
    """heaviside_projection(eta, beta) == eta exactly, for any beta, by the
    tanh formula's symmetry about eta=0.5 (default)."""
    x_filt = jnp.array([0.5, 0.5, 0.5])
    for beta in (0.1, 1.0, 10.0, 50.0):
        x_proj = heaviside_projection(x_filt, beta)
        max_diff = float(jnp.abs(x_proj - 0.5).max())
        assert max_diff < 1e-10, f"beta={beta}: diff from 0.5 = {max_diff:.2e}"
    print("PASS")


def test_projection_sharpens_with_beta():
    """Larger beta must push values below eta closer to 0 and above eta
    closer to 1 (monotone sharpening toward a hard step)."""
    x_filt = jnp.array([0.4, 0.6])
    prev = np.asarray(heaviside_projection(x_filt, 0.5))
    for beta in (2.0, 8.0, 32.0):
        cur = np.asarray(heaviside_projection(x_filt, beta))
        assert cur[0] < prev[0], f"beta={beta}: 0.4-branch did not move toward 0"
        assert cur[1] > prev[1], f"beta={beta}: 0.6-branch did not move toward 1"
        prev = cur
    print("PASS")


# ── 6.5: material interpolation closed-form sanity checks ──────────────────

def test_simp_interpolation_endpoints():
    x_proj = jnp.array([0.0, 1.0])
    epsilon = simp_interpolate_epsilon(x_proj, epsilon_min=EPSILON_MIN, epsilon_max=1.0, p=3.0)
    assert float(epsilon[0]) == pytest.approx(EPSILON_MIN)
    assert float(epsilon[1]) == pytest.approx(1.0)
    print("PASS")


def test_simp_interpolation_rejects_epsilon_max_above_one():
    x_proj = jnp.array([0.5])
    with pytest.raises(AssertionError):
        simp_interpolate_epsilon(x_proj, epsilon_min=EPSILON_MIN, epsilon_max=1.5)
    print("PASS")


# ── 6.8: gradient check through the WHOLE composed pipeline ────────────────

def test_gradient_matches_finite_difference_through_density_pipeline():
    """jax.grad(objective)(x) through filter -> projection -> interpolation
    -> full TDGL scan must match central finite differences. This is the
    check that actually matters: a fast pipeline computing a wrong gradient
    is worse than no pipeline."""
    solver, jax_ops = make_jax_ops()
    psi_init = jnp.array(solver.psi_init)
    mu_init = jnp.array(solver.mu_init)
    mu_boundary = jnp.array(solver.mu_boundary)
    gamma, u = solver.gamma, solver.u
    n = jax_ops.areas.shape[0]

    rng = np.random.default_rng(0)
    x0 = jnp.array(rng.uniform(0.2, 0.8, size=n))

    def objective(x):
        epsilon = density_to_epsilon(
            x, jax_ops,
            radius=RADIUS, beta=BETA, epsilon_min=EPSILON_MIN,
            filter_tol=1e-10, filter_maxiter=2000,
        )
        psi_f, _mu, _hist = run_tdgl_scan_from_ops(
            psi_init, mu_init, epsilon, mu_boundary, jax_ops,
            gamma, u, DT, N_STEPS,
        )
        return jnp.mean(jnp.abs(psi_f))

    ad_subset, fd_subset, indices = finite_difference_gradient_check(
        objective, x0, n_samples=6, h=1e-5,
    )
    max_abs_diff = np.abs(ad_subset - fd_subset).max()
    print(f"\nAD vs FD at {len(indices)} sampled design sites:")
    print(f"  AD: {ad_subset}")
    print(f"  FD: {fd_subset}")
    print(f"  max abs diff: {max_abs_diff:.2e}")

    assert np.allclose(ad_subset, fd_subset, atol=1e-3, rtol=1e-2), (
        f"density pipeline gradient check failed: max abs diff = {max_abs_diff:.2e}"
    )
    print("PASS")


# ── feature size + black-and-white: Helmholtz filter + Heaviside projection ──

def _strip_ops():
    import tdgl.test.test_topopt_physics as P
    solver = P.make_solver(JaxTDGLSolverScan, P.make_strip(), 10)
    return solver._jax_ops, np.asarray(solver.operators.mesh.sites)


def test_recommended_filter_radius_couples_neighbours():
    from tdgl.topopt import mesh_size, recommended_filter_radius
    ops, _ = _strip_ops()
    h = mesh_size(ops)
    r = recommended_filter_radius(ops, factor=1.5)
    print(f"\n  mesh edges {h['min']:.3f}-{h['max']:.3f} (median {h['median']:.3f}) xi -> r = {r:.3f} xi")
    assert r == pytest.approx(1.5 * h["max"])
    with pytest.raises(ValueError):
        recommended_filter_radius(ops, factor=1.5, min_neighbors=100)
    print("PASS")


def test_projection_gives_black_and_white_design():
    from tdgl.topopt import grayness, recommended_filter_radius
    ops, sites = _strip_ops()
    r = recommended_filter_radius(ops)
    x = jnp.asarray((sites[:, 0] > 0).astype(float))
    xf = filter_density(x, ops, r, tol=1e-12, maxiter=5000)
    gray = {beta: float(grayness(heaviside_projection(xf, beta), ops.areas)) for beta in (1, 4, 32)}
    print(f"\n  grayness of a filtered step (r={r:.2f}): " + ", ".join(
        f"beta={b}: {g:.3f}" for b, g in gray.items()))
    assert gray[32] < 0.05, "high beta must give a near black-and-white design"
    assert gray[1] > 3 * gray[32]
    print("PASS")


@pytest.mark.parametrize("kind", ["thin solid line", "thin void gap"])
def test_features_below_filter_size_are_removed(kind):
    from tdgl.topopt import recommended_filter_radius
    ops, sites = _strip_ops()
    r = recommended_filter_radius(ops)
    xc = sites[:, 0]
    thin = np.abs(xc) < 0.26            # ~one row of sites, width << r
    wide = np.abs(xc - 0.0) < 1.5       # width 3 xi = 4 r
    beta = 32.0
    if kind == "thin solid line":
        x_thin, x_wide, ref = thin.astype(float), wide.astype(float), 1.0
    else:  # the complement: a thin gap in solid gets filled, a wide gap stays
        x_thin, x_wide, ref = (~thin).astype(float), (~wide).astype(float), 0.0
    p_thin = np.asarray(heaviside_projection(filter_density(jnp.asarray(x_thin), ops, r,
                                                            tol=1e-12, maxiter=5000), beta))
    p_wide = np.asarray(heaviside_projection(filter_density(jnp.asarray(x_wide), ops, r,
                                                            tol=1e-12, maxiter=5000), beta))
    feature_thin = p_thin[thin]
    center_wide = p_wide[np.abs(xc) < 0.3]
    print(f"\n  [{kind}] r={r:.2f}: thin feature -> projected {feature_thin.min():.3f}-{feature_thin.max():.3f}; "
          f"wide feature centre -> {center_wide.min():.3f}-{center_wide.max():.3f}")
    assert np.all(np.abs(feature_thin - ref) > 0.9), "a feature thinner than the filter must vanish"
    assert np.all(np.abs(center_wide - ref) < 0.05), "a feature wider than the filter must survive"
    print("PASS")


if __name__ == "__main__":
    print("=" * 65)
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n{name}")
            fn()
    print("\nAll density-pipeline tests passed.")
