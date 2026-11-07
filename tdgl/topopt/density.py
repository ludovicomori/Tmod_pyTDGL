"""
density.py — Phase 6: density-based topology optimization core
=================================================================
Maps a raw per-site design variable `x` (one value per mesh site / Voronoi
cell, matching how `epsilon` is already indexed in the solver) to the
`epsilon` field `TDGLSolver`/`run_tdgl_scan_from_ops` already accepts:

    x --[filter_density]--> x_filt --[heaviside_projection]--> x_proj
      --[simp_interpolate_epsilon]--> epsilon

`density_to_epsilon` composes all three. Everything here is pure JAX, so
`jax.grad(objective)(x)` differentiates through filter -> projection ->
interpolation -> the full TDGL scan in one shot — no manual chain-rule or
adjoint composition needed. See TOPOPT_ROADMAP.md Phase 6 for the derivation
of the filter's matrix properties (why it's CG-solvable with no sign flip
and no gauge ambiguity, unlike the mu-Poisson solve in jax_solver.py).

Deliberately out of scope here: box-constraint enforcement on `x` and
passive/fixed design regions — both are call-site/optimizer concerns
(Phase 8), kept out to keep these routines simple, pure, and independently
testable.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

from ..solver.jax_solver import JAX_AVAILABLE

if JAX_AVAILABLE:
    import jax.numpy as jnp
    from jax.scipy.sparse.linalg import cg as _jax_cg


CG_DEFAULT_TOL = 1e-8
CG_DEFAULT_ATOL = 0.0
CG_DEFAULT_MAXITER = 1000


def filter_density(
    x: "jnp.ndarray",
    jax_ops,
    radius: float,
    *,
    tol: float = CG_DEFAULT_TOL,
    atol: float = CG_DEFAULT_ATOL,
    maxiter: int = CG_DEFAULT_MAXITER,
    x0: Optional["jnp.ndarray"] = None,
) -> "jnp.ndarray":
    """PDE ("Helmholtz") density filter: solve `(I - radius**2 * L) @ x_filt
    = x`, where `L` is the mesh's `mu_laplacian` (reused as-is — same
    matrix, no new operator needed; it doesn't depend on link variables, so
    it's identical to the one `JaxOperators` already built for the mu-Poisson
    solve). Enforces a minimum feature size set by `radius` (in the mesh's
    length units) and gives mesh-independent optimized patterns.

    Unlike the mu-Poisson solve (jax_solver.py's `_mu_poisson_solve_cg`),
    this system is symmetrized with **no sign flip** and is **strictly
    positive definite** (no gauge ambiguity, unique solution). Derivation:
    multiply through by D = diag(areas) to get `(D - r² D L) x_filt = D x`.
    `D L` is symmetric (L is self-adjoint in the area-weighted inner
    product) and negative semi-definite (`-D L` is a graph Laplacian), so
    `D - r² D L = D + r² (-D L)` is SPD + PSD = SPD. `radius` may safely be a
    traced (non-static) float: it only scales an existing matvec, it never
    changes any BCOO's indices, so varying it across calls costs no
    recompilation.

    Args:
        x: Raw design variable, float64 (N_sites,), nominally in [0, 1].
        jax_ops: A `tdgl.solver.jax_solver.JaxOperators` instance (reuses
            its `mu_laplacian_bcoo` and `areas`).
        radius: Filter radius in units of the coherence length ξ — the
            solver mesh is dimensionless (`device.mesh` = physical points /
            ξ), so for a physical radius R pass `R / device.layer.coherence_length`.
            For comparison with a classic cone-filter radius R_cone, the
            usual equivalence is radius ≈ R_cone / (2√3).
        tol, atol, maxiter: Passed to `jax.scipy.sparse.linalg.cg`.
        x0: Optional warm-start guess (defaults to `x` itself).

    Returns:
        x_filt: float64 (N_sites,)
    """
    assert JAX_AVAILABLE, "JAX is not installed."
    areas = jax_ops.areas
    mu_laplacian_bcoo = jax_ops.mu_laplacian_bcoo
    r2 = radius**2

    def matvec(v):
        return areas * v - r2 * areas * (mu_laplacian_bcoo @ v)

    b = areas * x
    # jax.scipy's cg always returns info=None, so non-convergence is silent;
    # the system is well-conditioned SPD, but check the residual if you push
    # `radius` far above the mesh size (conditioning grows with r²/h²).
    x_filt, _ = _jax_cg(
        matvec, b, x0=(x if x0 is None else x0), tol=tol, atol=atol, maxiter=maxiter
    )
    return x_filt


def mesh_size(jax_ops) -> dict:
    """Edge-length statistics of the (dimensionless) mesh, in units of xi."""
    import numpy as np

    e = np.asarray(jax_ops.edge_lengths)
    return {"min": float(e.min()), "median": float(np.median(e)), "max": float(e.max())}


def recommended_filter_radius(jax_ops, factor: float = 1.5, min_neighbors: int = 2) -> float:
    """Helmholtz filter radius that sets a resolvable minimum feature size.

    r = factor * (largest mesh edge length). With factor >= 1, every site has
    all of its mesh neighbours within r, so the filter always couples each
    site to at least `min_neighbors` other sites. This is checked here from
    the mesh connectivity, and a ValueError is raised if it fails. The
    default factor 1.5 follows the usual rule that the filter must span more
    than one element to avoid mesh-dependent, checkerboard-like designs.
    Equivalent classic (cone) filter radius ~ 2*sqrt(3) * r (Lazarov &
    Sigmund 2011).
    """
    import numpy as np

    e = np.asarray(jax_ops.edge_lengths)
    r = factor * float(e.max())
    within = e <= r
    counts = np.bincount(np.asarray(jax_ops.edges0)[within], minlength=jax_ops.areas.shape[0]) + \
        np.bincount(np.asarray(jax_ops.edges1)[within], minlength=jax_ops.areas.shape[0])
    if counts.min() < min_neighbors:
        raise ValueError(
            f"filter radius {r:.3f} couples some site to only {counts.min()} neighbours "
            f"(need {min_neighbors}); increase `factor`.")
    return r


def heaviside_projection(x_filt: "jnp.ndarray", beta, eta: float = 0.5) -> "jnp.ndarray":
    """Smoothed Heaviside projection (Wang, Lazarov & Sigmund 2011), pushing
    `x_filt` toward a near-binary field as `beta` grows.

    `x_filt` is clipped to [0, 1] first: the filter's maximum principle
    guarantees this in exact arithmetic, but clipping is cheap
    floating-point-safety insurance against a fractional power of a
    slightly-negative value producing NaN in `simp_interpolate_epsilon`
    downstream (same spirit as the `safe_disc` clamp in
    `jax_solver.solve_for_psi_squared_jax`).

    `beta` is typically annealed across outer optimizer iterations (a
    continuation schedule) — pass it as a plain Python/traced float, not a
    jit-static one, so annealing it doesn't force recompiling the whole
    scan+solve pipeline on every schedule step.

    Args:
        x_filt: float64 (N_sites,), nominally in [0, 1].
        beta: Projection sharpness (beta -> 0 is the identity map on
            [0, 1]; beta -> inf approaches a hard step at `eta`).
        eta: Threshold, default 0.5.

    Returns:
        x_proj: float64 (N_sites,), in [0, 1].
    """
    assert JAX_AVAILABLE, "JAX is not installed."
    x_filt = jnp.clip(x_filt, 0.0, 1.0)
    tanh_beta_eta = jnp.tanh(beta * eta)
    numerator = tanh_beta_eta + jnp.tanh(beta * (x_filt - eta))
    denominator = tanh_beta_eta + jnp.tanh(beta * (1.0 - eta))
    return numerator / denominator


def simp_interpolate_epsilon(
    x_proj: "jnp.ndarray",
    *,
    epsilon_min: float,
    epsilon_max: float = 1.0,
    p: float = 3.0,
) -> "jnp.ndarray":
    """SIMP-style material interpolation `x_proj -> epsilon`.

    `epsilon_max` maps to `x_proj=1` (full local Tc, "material present") and
    `epsilon_min` maps to `x_proj=0` ("material absent" — per
    `TDGLSolver`'s `disorder_epsilon` docs, any `epsilon(r) < 0` suppresses
    superconductivity there, so a strongly negative `epsilon_min`
    approximates removed/etched material or a normal metal).

    Args:
        x_proj: float64 (N_sites,), in [0, 1].
        epsilon_min: Value at x_proj=0.
        epsilon_max: Value at x_proj=1. Must be <= 1 (TDGLSolver's own
            `disorder_epsilon <= 1` requirement) — asserted here so a
            misconfigured call fails at the call site, not deep inside
            `TDGLSolver.__init__`.
        p: SIMP penalization exponent (p > 1 penalizes intermediate
            densities, pushing the optimizer toward near-binary designs).

    Returns:
        epsilon: float64 (N_sites,)
    """
    assert JAX_AVAILABLE, "JAX is not installed."
    assert epsilon_max <= 1.0, f"epsilon_max must be <= 1, got {epsilon_max}"
    return epsilon_min + (x_proj**p) * (epsilon_max - epsilon_min)


def density_to_epsilon(
    x: "jnp.ndarray",
    jax_ops,
    *,
    radius: float,
    beta,
    eta: float = 0.5,
    epsilon_min: float,
    epsilon_max: float = 1.0,
    p: float = 3.0,
    filter_tol: float = CG_DEFAULT_TOL,
    filter_atol: float = CG_DEFAULT_ATOL,
    filter_maxiter: int = CG_DEFAULT_MAXITER,
    filter_x0: Optional["jnp.ndarray"] = None,
) -> "jnp.ndarray":
    """Compose filter_density -> heaviside_projection -> simp_interpolate_epsilon.

    This is the one function objective/gradient code should call:
    `epsilon = density_to_epsilon(x, jax_ops, **kw)` right before
    `run_tdgl_scan_from_ops(..., epsilon, ...)`. `jax.grad(objective)(x)`
    then differentiates through the filter's CG solve, the projection, the
    interpolation, and the full TDGL scan in one shot.
    """
    x_filt = filter_density(
        x, jax_ops, radius,
        tol=filter_tol, atol=filter_atol, maxiter=filter_maxiter, x0=filter_x0,
    )
    x_proj = heaviside_projection(x_filt, beta, eta=eta)
    return simp_interpolate_epsilon(x_proj, epsilon_min=epsilon_min, epsilon_max=epsilon_max, p=p)


class DensityPipelineResult(NamedTuple):
    x_filt: "jnp.ndarray"
    x_proj: "jnp.ndarray"
    epsilon: "jnp.ndarray"


def density_pipeline(
    x: "jnp.ndarray",
    jax_ops,
    *,
    radius: float,
    beta,
    eta: float = 0.5,
    epsilon_min: float,
    epsilon_max: float = 1.0,
    p: float = 3.0,
    filter_tol: float = CG_DEFAULT_TOL,
    filter_atol: float = CG_DEFAULT_ATOL,
    filter_maxiter: int = CG_DEFAULT_MAXITER,
    filter_x0: Optional["jnp.ndarray"] = None,
) -> DensityPipelineResult:
    """Same pipeline as `density_to_epsilon`, but also returns the
    intermediate `x_filt`/`x_proj` fields — for introspection, plotting, and
    tests. Not meant for the hot path inside an objective/grad call (use
    `density_to_epsilon` there instead)."""
    x_filt = filter_density(
        x, jax_ops, radius,
        tol=filter_tol, atol=filter_atol, maxiter=filter_maxiter, x0=filter_x0,
    )
    x_proj = heaviside_projection(x_filt, beta, eta=eta)
    epsilon = simp_interpolate_epsilon(x_proj, epsilon_min=epsilon_min, epsilon_max=epsilon_max, p=p)
    return DensityPipelineResult(x_filt, x_proj, epsilon)
