"""
jax_solver.py — JAX backend for py-tdgl
========================================
Phase 1    Dense ψ update  (solve_for_psi_squared_jax, adaptive_euler_step_jax)
Phase 2    Sparse operators  (JaxOperators: frozen-index BCOO mirrors of MeshOperators)
Phase 3    Differentiable μ Poisson solve  (klujax sparse LU)
Phase 4    jax.lax.scan time loop, differentiable end-to-end  (run_tdgl_scan*,
           JaxTDGLSolverScan)
Phase 5.2  Pure-JAX CG Poisson backend  (poisson_backend="cg", GPU-capable)

Nothing in the original TDGLSolver is modified.  JaxTDGLSolver is a thin
subclass that overrides only the two hot methods; JaxTDGLSolverScan adds the
scan/AD entry points on top.

Usage
-----
    from tdgl.solver.jax_solver import JaxTDGLSolver, JaxTDGLSolverScan
    solution = JaxTDGLSolver(device, options).solve()          # drop-in
    psi, mu, history = JaxTDGLSolverScan(device, options).solve_scan(n_steps=100)

Not yet implemented (see TOPOPT_ROADMAP.md): screening (5.3), time-dependent
bias in the scan path (5.4), checkpointing (5.5), adaptive dt under scan (5.6).
"""

from __future__ import annotations

import itertools
import logging
from typing import Dict, NamedTuple, Optional, Tuple, Union

import os

import numpy as np
import scipy.sparse as sp

# ── JAX imports ──────────────────────────────────────────────────────────────
# JAX_AVAILABLE and KLUJAX_AVAILABLE are intentionally independent: Phases
# 1, 2, and 4 (dense psi update, BCOO sparse operators, lax.scan loop) need
# only `jax` itself. Only Phase 3's differentiable Poisson solve
# (solve_for_observables_jax, run_tdgl_scan) needs `klujax`. Previously both
# lived in one try/except, so a missing `klujax` silently disabled every
# JAX feature, including ones that don't touch it (TOPOPT_ROADMAP.md Phase
# 5.1). Code paths that specifically need klujax assert KLUJAX_AVAILABLE
# themselves, with a clear message, instead of failing deep inside a jitted
# function with a bare NameError.
try:
    import jax
    import jax.numpy as jnp
    from jax.experimental.sparse import BCOO
    from jax.scipy.sparse.linalg import cg as _jax_cg

    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

# Importing klujax switches JAX's default backend to the CPU. Under
# JAX_PLATFORMS=cuda (runtime_options --device gpu) that makes every
# jax.devices() raise "Unknown backend cpu"; with cpu also allowed, the run
# would silently stay on the CPU. klujax is CPU-only anyway (GPU runs use
# poisson_backend="cg"), so skip it when the CPU platform is excluded.
_platforms = os.environ.get("JAX_PLATFORMS", "")
_KLUJAX_SKIPPED = bool(_platforms) and "cpu" not in _platforms.split(",")
if _KLUJAX_SKIPPED:
    KLUJAX_AVAILABLE = False
else:
    try:
        import klujax

        KLUJAX_AVAILABLE = True
    except ImportError:
        KLUJAX_AVAILABLE = False

# Enable 64-bit precision: required for complex128 psi and float64 mu/klujax
if JAX_AVAILABLE:
    jax.config.update("jax_enable_x64", True)

from .solver import SolverResult, TDGLSolver
from .options import SolverOptions
from ..device.device import Device
from ..solution.solution import Solution

logger = logging.getLogger("jax_solver")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers: scipy sparse → JAX BCOO
# ─────────────────────────────────────────────────────────────────────────────

def scipy_to_bcoo(mat: sp.spmatrix) -> "BCOO":
    """Convert any scipy sparse matrix to a JAX BCOO array.

    The indices are frozen (static).  Only .data changes when link
    variables are updated (see JaxOperators.update_link_variables).
    """
    coo = mat.tocoo()
    indices = jnp.array(np.stack([coo.row, coo.col], axis=1), dtype=jnp.int32)
    data    = jnp.array(coo.data)
    return BCOO((data, indices), shape=mat.shape)


def update_bcoo_data(bcoo: "BCOO", new_data: np.ndarray) -> "BCOO":
    """Return a new BCOO with updated .data but the same frozen indices."""
    return BCOO((jnp.array(new_data), bcoo.indices), shape=bcoo.shape)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 5.2: GPU-native, differentiable Poisson solve via CG (klujax alternative)
# ─────────────────────────────────────────────────────────────────────────────
#
# klujax wraps SuiteSparse KLU, a CPU-only sparse LU factorization — every
# call round-trips to host even when psi/mu live on GPU. jax.scipy's CG is
# pure JAX (runs entirely on whatever device the arrays live on) and
# differentiates automatically (no custom VJP needed), but it requires a
# matrix that is symmetric *and* positive (semi-)definite in the plain
# (unweighted) sense. mu_laplacian is not symmetric as a plain matrix — see
# _mu_poisson_solve_cg's docstring for why, and how we work around it.

CG_DEFAULT_TOL = 1e-8
CG_DEFAULT_ATOL = 0.0
CG_DEFAULT_MAXITER = 1000


def _mu_poisson_solve_cg(
    mu_laplacian_bcoo: "BCOO",
    areas: jnp.ndarray,
    rhs: jnp.ndarray,
    *,
    x0=None,
    tol: float = CG_DEFAULT_TOL,
    atol: float = CG_DEFAULT_ATOL,
    maxiter: int = CG_DEFAULT_MAXITER,
    jacobi: bool = True,
) -> jnp.ndarray:
    """Solve `mu_laplacian @ mu = rhs` via CG — a GPU-native, differentiable
    alternative to `klujax.solve` for the mu Poisson equation.

    jacobi=False disables the preconditioner (for studies only).

    Why symmetrize: `mu_laplacian` (built by `build_laplacian` with real,
    non-uniform per-site Voronoi `areas`) is self-adjoint only with respect
    to the area-weighted inner product <x,y>_D = x^T D y (D = diag(areas)),
    not the plain L2 inner product — a standard property of finite-volume
    Laplacians on meshes with unequal control-volume areas
    (`D @ mu_laplacian` IS symmetric; `mu_laplacian` alone is not).
    `jax.scipy.sparse.linalg.cg` assumes plain symmetry, so we solve the
    equivalent, sign-flipped system `-(D @ mu_laplacian) @ mu = -(D @ rhs)`
    instead: `D @ mu_laplacian` is a standard (sign-flipped) graph Laplacian
    with a constant null space (row sums are zero — homogeneous Neumann BC
    everywhere unless anchored by fixed sites, which mu_laplacian never is),
    so the flip makes it positive *semi*-definite, which CG tolerates for a
    compatible right-hand side (zero-mean, guaranteed here by current
    conservation — see `validate_terminal_currents` in `solver.py`).

    The remaining additive-constant ambiguity in the returned `mu` is not a
    numerical defect to fix: it is exactly the TDGL gauge freedom
    `mu -> mu - d(chi)/dt`, `psi -> psi * exp(i*chi)` (docs/background.rst),
    so it does not affect any physical observable (|psi|, current density,
    voltage *differences*). Passing `x0` (e.g. the previous time step's
    `mu`, which the scan loop does automatically) both speeds up convergence
    and keeps the arbitrary offset varying smoothly step-to-step instead of
    jumping, which is convenient for inspecting `mu` directly but is not
    required for correctness.

    Args:
        mu_laplacian_bcoo: Frozen-topology, frozen-data BCOO for `mu_laplacian`
            (unlike psi_laplacian/psi_gradient, this never changes after
            construction — it doesn't depend on link variables).
        areas: Per-site Voronoi cell areas, float64 (N_sites,).
        rhs: Right-hand side of the Poisson equation, float64 (N_sites,).
        x0: Optional warm-start guess for `mu`.
        tol, atol, maxiter: Passed to `jax.scipy.sparse.linalg.cg`.

    Returns:
        mu: float64 (N_sites,)
    """

    def matvec(x):
        return -areas * (mu_laplacian_bcoo @ x)

    # Jacobi preconditioner: diag(-(D @ L)) > 0. Cheap, and it matters once
    # edge weights vary by orders of magnitude (tdgl.topopt vacuum model).
    diag = -areas * _bcoo_diagonal(mu_laplacian_bcoo)
    precond = (lambda r: r / diag) if jacobi else None

    b = -areas * rhs
    # jax.scipy's cg always returns info=None (convergence reporting is
    # unimplemented upstream), so non-convergence is silent here: a too-small
    # maxiter or too-loose tol just yields a less accurate mu. Verify with
    # `mu_poisson_relative_residual` when changing CG settings or meshes.
    mu, _ = _jax_cg(matvec, b, x0=x0, tol=tol, atol=atol, maxiter=maxiter, M=precond)
    return mu


def _klujax_solve_gauge_fixed(Ai, Aj, Ax, rhs, pin=0):
    """klujax solve of the mu Poisson equation with the gauge fixed (mu = 0
    at site `pin`).

    `pin` should be a site that is always well connected: JaxOperators
    picks a current-terminal site when there is one (terminals are fixed
    solid in topology optimization), else site 0. Pinning inside a region
    the design turned to void is still exact, but that region is only
    linked to the rest through w_min-weighted edges, so the other sites' mu
    would be referenced through a nearly-singular path.

    mu_laplacian is pure Neumann, hence singular: mu is only defined up to
    a constant (TDGL gauge freedom, see _mu_poisson_solve_cg). KLU factors
    it anyway and returns an arbitrary constant set by a near-zero pivot.
    That constant cancels in exact arithmetic but not in floating point: it
    left ~1e-4 relative error in reverse-mode gradients that changed under
    jax.checkpoint. Replacing row 0 by the identity row makes the matrix
    nonsingular. This is exact, not an approximation: for a compatible rhs
    (area-weighted zero sum — guaranteed by current conservation) the
    dropped equation is implied by the others. Only the gauge constant of
    mu changes, which no physical observable depends on.
    """
    pinned_row = Ai == pin
    Ax = jnp.where(pinned_row, jnp.where(Aj == pin, 1.0, 0.0), Ax)
    return klujax.solve(Ai, Aj, Ax, rhs.at[pin].set(0.0))


# Jitted: the dispatch-loop path (solve_for_observables_jax) runs un-jitted,
# and the pin's extra array ops cost ~1 ms/step of Python dispatch there
# (+23% on the loop benchmark) until fused. Inside the scan it's inlined anyway.
if JAX_AVAILABLE and KLUJAX_AVAILABLE:
    _klujax_solve_gauge_fixed = jax.jit(_klujax_solve_gauge_fixed)


def _bcoo_diagonal(mat: "BCOO") -> jnp.ndarray:
    rows, cols = mat.indices[:, 0], mat.indices[:, 1]
    return jax.ops.segment_sum(
        jnp.where(rows == cols, mat.data, 0.0), rows, num_segments=mat.shape[0]
    )


def mu_poisson_relative_residual(
    mu_laplacian_bcoo: "BCOO", mu: jnp.ndarray, rhs: jnp.ndarray
) -> jnp.ndarray:
    """||mu_laplacian @ mu - rhs|| / ||rhs|| — the CG convergence diagnostic
    jax.scipy's cg doesn't provide (see `_mu_poisson_solve_cg`)."""
    return jnp.linalg.norm(mu_laplacian_bcoo @ mu - rhs) / jnp.linalg.norm(rhs)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2: JAX sparse operator container
# ─────────────────────────────────────────────────────────────────────────────

class OperatorData(NamedTuple):
    """The `.data` arrays of the operators a material model may reweight
    (indices stay frozen in JaxOperators). A pytree, so it can be traced /
    differentiated. `JaxOperators.operator_data()` gives the unweighted
    defaults; `tdgl.topopt.material.weighted_operator_data` the vacuum model's."""

    psi_lap_data: "jnp.ndarray"   # covariant psi Laplacian (complex)
    psi_grad_data: "jnp.ndarray"  # covariant psi gradient (complex), rows = edges
    mu_grad_data: "jnp.ndarray"   # mu gradient (real), rows = edges
    mu_lap_Ax: "jnp.ndarray"      # mu Laplacian COO values (real)


class JaxOperators:
    """Thin wrapper around MeshOperators that keeps JAX BCOO mirrors.

    Call  jax_ops = JaxOperators(mesh_operators)  after
    operators.build_operators() + operators.set_link_exponents() have run.

    Attributes
    ----------
    psi_laplacian_bcoo   : BCOO  — covariant Laplacian (complex, updated each step)
    psi_gradient_bcoo    : BCOO  — covariant gradient  (complex, updated each step)
    divergence_bcoo      : BCOO  — divergence operator (real, fixed)
    mu_gradient_bcoo     : BCOO  — μ gradient          (real, fixed)
    mu_boundary_lap_bcoo : BCOO  — Neumann boundary term for μ (real, fixed)

    edges0, edges1       : jnp arrays — edge endpoint indices (for get_supercurrent_jax)
    """

    def __init__(self, mesh_operators):
        assert JAX_AVAILABLE, "JAX is not installed."
        ops = mesh_operators

        # Fixed-topology operators (convert once, never touch again)
        self.divergence_bcoo      = scipy_to_bcoo(ops.divergence)
        self.mu_gradient_bcoo     = scipy_to_bcoo(ops.mu_gradient)
        self.mu_boundary_lap_bcoo = scipy_to_bcoo(ops.mu_boundary_laplacian)

        # Edge endpoint arrays needed for supercurrent calculation
        self.edges0 = jnp.array(ops.edges[:, 0], dtype=jnp.int32)
        self.edges1 = jnp.array(ops.edges[:, 1], dtype=jnp.int32)
        # Edge geometry (dimensionless, units of xi) — for edge-integrated
        # objectives and cross-section currents in tdgl.topopt.
        edge_mesh = ops.mesh.edge_mesh
        self.edge_lengths = jnp.array(edge_mesh.edge_lengths, dtype=jnp.float64)
        self.dual_edge_lengths = jnp.array(edge_mesh.dual_edge_lengths, dtype=jnp.float64)

        # Store frozen index arrays separately so we can rebuild data cheaply
        # psi_laplacian
        coo_lap = ops.psi_laplacian.tocoo()
        self._lap_indices = jnp.array(
            np.stack([coo_lap.row, coo_lap.col], axis=1), dtype=jnp.int32
        )
        self._lap_shape = ops.psi_laplacian.shape
        self.psi_laplacian_bcoo = BCOO(
            (jnp.array(coo_lap.data), self._lap_indices), shape=self._lap_shape
        )

        # mu_laplacian COO triplets (frozen — topology AND data never
        # change: unlike psi_laplacian/psi_gradient, mu_laplacian doesn't
        # depend on link variables at all). Kept as flat arrays for
        # klujax.solve, and also wrapped as a BCOO for the CG backend
        # (Phase 5.2, see _mu_poisson_solve_cg).
        coo_mu = ops.mu_laplacian.tocoo()
        self._mu_lap_Ai   = jnp.array(coo_mu.row,  dtype=jnp.int32)
        self._mu_lap_Aj   = jnp.array(coo_mu.col,  dtype=jnp.int32)
        self._mu_lap_Ax   = jnp.array(coo_mu.data, dtype=jnp.float64)
        self._mu_lap_shape = ops.mu_laplacian.shape
        self.mu_laplacian_bcoo = BCOO(
            (self._mu_lap_Ax, jnp.stack([self._mu_lap_Ai, self._mu_lap_Aj], axis=1)),
            shape=self._mu_lap_shape,
        )
        # Per-site Voronoi areas — needed to symmetrize mu_laplacian for CG.
        self.areas = jnp.array(np.asarray(ops.areas), dtype=jnp.float64)
        # Gauge pin for the klujax mu solve: a terminal site if any (always
        # solid in topology optimization), else site 0.
        fixed = getattr(ops, "fixed_sites", None)
        self.mu_pin = int(fixed[0]) if fixed is not None and len(fixed) else 0

        # psi_gradient
        coo_grad = ops.psi_gradient.tocoo()
        self._grad_indices = jnp.array(
            np.stack([coo_grad.row, coo_grad.col], axis=1), dtype=jnp.int32
        )
        self._grad_shape = ops.psi_gradient.shape
        self.psi_gradient_bcoo = BCOO(
            (jnp.array(coo_grad.data), self._grad_indices), shape=self._grad_shape
        )

    def sync_from(self, mesh_operators) -> None:
        """Pull updated link-variable data from mesh_operators after
        set_link_exponents() has been called.  Indices never change.
        """
        ops = mesh_operators
        coo_lap  = ops.psi_laplacian.tocoo()
        coo_grad = ops.psi_gradient.tocoo()
        self.psi_laplacian_bcoo = BCOO(
            (jnp.array(coo_lap.data),  self._lap_indices),  shape=self._lap_shape
        )
        self.psi_gradient_bcoo = BCOO(
            (jnp.array(coo_grad.data), self._grad_indices), shape=self._grad_shape
        )

    def operator_data(self) -> OperatorData:
        """Current (unweighted) data arrays — see OperatorData."""
        return OperatorData(
            self.psi_laplacian_bcoo.data,
            self.psi_gradient_bcoo.data,
            self.mu_gradient_bcoo.data,
            self._mu_lap_Ax,
        )

    # ------------------------------------------------------------------
    # JAX equivalents of MeshOperators methods
    # ------------------------------------------------------------------

    def get_supercurrent_jax(self, psi: jnp.ndarray) -> jnp.ndarray:
        """JAX port of MeshOperators.get_supercurrent(psi).

        Original:
            (psi.conjugate()[edges[:, 0]] * (psi_gradient @ psi)).imag
        """
        return (psi.conjugate()[self.edges0] * (self.psi_gradient_bcoo @ psi)).imag

    def mu_poisson_solve_cg(
        self,
        rhs: jnp.ndarray,
        *,
        x0=None,
        tol: float = CG_DEFAULT_TOL,
        atol: float = CG_DEFAULT_ATOL,
        maxiter: int = CG_DEFAULT_MAXITER,
    ) -> jnp.ndarray:
        """Convenience wrapper around `_mu_poisson_solve_cg` using this
        instance's `mu_laplacian_bcoo`/`areas` — see that function's
        docstring for the symmetrization and gauge-freedom explanation."""
        return _mu_poisson_solve_cg(
            self.mu_laplacian_bcoo, self.areas, rhs,
            x0=x0, tol=tol, atol=atol, maxiter=maxiter,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: pure JAX psi update
# ─────────────────────────────────────────────────────────────────────────────

def _solve_for_psi_squared_nojit(
    psi:         jnp.ndarray,   # complex128, (N_sites,)
    abs_sq_psi:  jnp.ndarray,   # float64,    (N_sites,)
    mu:          jnp.ndarray,   # float64,    (N_sites,)
    epsilon:     jnp.ndarray,   # float64,    (N_sites,)
    gamma:       float,
    u:           float,
    dt:          float,
    psi_lap:     "BCOO",        # complex128 BCOO, (N_sites, N_sites)
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """JAX port of TDGLSolver.solve_for_psi_squared.

    Un-jitted so it can be traced inside jax.lax.scan step functions (the
    outer run_tdgl_scan_jit is the JIT boundary there). The dispatch-loop
    path uses the jitted alias `solve_for_psi_squared_jax` below.

    Returns
    -------
    new_psi      : complex128 (N_sites,)
    new_sq_psi   : float64   (N_sites,)
    valid        : bool scalar  — False if discriminant < 0 anywhere
                   (caller should halve dt and retry, same as original)
    """
    U = jnp.exp((-1j * mu * dt).astype(jnp.complex128))
    z = U * (gamma ** 2 / 2.0) * psi

    psi_lap_psi = psi_lap @ psi

    w = z * abs_sq_psi + U * (
        psi
        + (dt / u)
        * jnp.sqrt(1.0 + gamma ** 2 * abs_sq_psi)
        * ((epsilon - abs_sq_psi) * psi + psi_lap_psi)
    )

    c          = w.real * z.real + w.imag * z.imag
    two_c_1    = 2.0 * c + 1.0
    w2         = jnp.abs(w) ** 2
    abs_z_sq   = jnp.abs(z) ** 2
    discriminant = two_c_1 ** 2 - 4.0 * abs_z_sq * w2

    valid = jnp.all(discriminant >= 0.0)

    # Safe sqrt: clamp to 0 so no NaN even on the invalid branch
    safe_disc  = jnp.maximum(discriminant, 0.0)
    new_sq_psi = jnp.where(
        discriminant >= 0.0,
        (2.0 * w2) / (two_c_1 + jnp.sqrt(safe_disc)),
        abs_sq_psi,   # fallback: keep old value on failure sites
    )
    new_psi = jnp.where(discriminant >= 0.0, w - z * new_sq_psi, psi)

    return new_psi, new_sq_psi, valid


# Jitted only when JAX imported: a module-level jax.jit would otherwise raise
# NameError at import time and make JAX_AVAILABLE=False unreachable.
if JAX_AVAILABLE:
    solve_for_psi_squared_jax = jax.jit(
        _solve_for_psi_squared_nojit, static_argnames=("gamma", "u")
    )


def adaptive_euler_step_jax(
    step:        int,
    psi:         jnp.ndarray,
    abs_sq_psi:  jnp.ndarray,
    mu:          jnp.ndarray,
    epsilon:     jnp.ndarray,
    gamma:       float,
    u:           float,
    dt:          float,
    psi_lap:     "BCOO",
    options,
) -> Tuple[jnp.ndarray, jnp.ndarray, float]:
    """Adaptive Euler step using JAX psi update.

    Mirrors TDGLSolver.adaptive_euler_step: retries with smaller dt
    while discriminant < 0.  dt halving is done in Python (not inside
    jit) because it's rare and affects a scalar — no performance cost.
    """
    new_psi, new_sq_psi, valid = solve_for_psi_squared_jax(
        psi, abs_sq_psi, mu, epsilon, gamma, u, dt, psi_lap
    )

    for retries in itertools.count():
        if bool(valid):
            break
        if not options.adaptive or retries > options.max_solve_retries:
            raise RuntimeError(
                f"JAX solver failed to converge in {options.max_solve_retries}"
                f" retries at step {step} with dt = {dt:.2e}."
                f" Try a smaller dt_init."
            )
        dt = dt * options.adaptive_time_step_multiplier
        new_psi, new_sq_psi, valid = solve_for_psi_squared_jax(
            psi, abs_sq_psi, mu, epsilon, gamma, u, dt, psi_lap
        )

    return new_psi, new_sq_psi, dt


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1+2 combined: JAX solve_for_observables
# ─────────────────────────────────────────────────────────────────────────────

def solve_for_observables_jax(
    psi:          jnp.ndarray,
    dA_dt:        Union[float, jnp.ndarray],
    mu_boundary:  jnp.ndarray,
    jax_ops:      JaxOperators,
    *,
    poisson_backend: str = "klujax",
    mu_prev=None,
    cg_tol: float = CG_DEFAULT_TOL,
    cg_atol: float = CG_DEFAULT_ATOL,
    cg_maxiter: int = CG_DEFAULT_MAXITER,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """JAX port of TDGLSolver.solve_for_observables.

    Phase 3: fully inside JAX. The Poisson solve for mu is backend-selectable
    (Phase 5.2):
      - "klujax": SuiteSparse KLU sparse LU via klujax's custom VJP (CPU-only,
        exact, the original Phase 3 backend — good for validation).
      - "cg":     jax.scipy.sparse.linalg.cg, pure JAX (runs on whatever
        device psi/mu live on, including GPU) — see _mu_poisson_solve_cg for
        why the system is symmetrized and why the constant-offset ambiguity
        is harmless (TDGL gauge freedom).
    Either way, the entire function is differentiable end-to-end.
    """
    supercurrent = jax_ops.get_supercurrent_jax(psi)

    rhs = (
        jax_ops.divergence_bcoo @ (supercurrent - dA_dt)
        - jax_ops.mu_boundary_lap_bcoo @ mu_boundary
    )
    if poisson_backend == "klujax":
        assert KLUJAX_AVAILABLE, (
            "klujax is not installed — solve_for_observables_jax's default "
            "'klujax' backend requires it. Run: pip install klujax, or pass "
            "poisson_backend='cg' to use the pure-JAX CG solve instead."
        )
        # Phase 3: klujax direct sparse solve — no NumPy round-trip, AD-compatible
        mu = _klujax_solve_gauge_fixed(
            jax_ops._mu_lap_Ai,
            jax_ops._mu_lap_Aj,
            jax_ops._mu_lap_Ax,
            rhs,
            jax_ops.mu_pin,
        )
    elif poisson_backend == "cg":
        mu = jax_ops.mu_poisson_solve_cg(
            rhs, x0=mu_prev, tol=cg_tol, atol=cg_atol, maxiter=cg_maxiter
        )
    else:
        raise ValueError(
            f"Unknown poisson_backend {poisson_backend!r}; expected 'klujax' or 'cg'."
        )

    normal_current = -(jax_ops.mu_gradient_bcoo @ mu) - dA_dt
    return mu, supercurrent, normal_current


# ─────────────────────────────────────────────────────────────────────────────
# Drop-in subclass
# ─────────────────────────────────────────────────────────────────────────────

class JaxTDGLSolver(TDGLSolver):
    """TDGLSolver with Phase 1+2+3 hot methods replaced by JAX equivalents.

    Phase 1: psi update (solve_for_psi_squared_jax)
    Phase 2: sparse operators (BCOO psi_laplacian, divergence, gradients)
    Phase 3: Poisson solve via klujax (differentiable, no SciPy round-trip)

    All initialisation, I/O, screening, and runner logic is inherited
    unchanged from TDGLSolver.

    The first call to update() triggers JIT compilation (~seconds).
    Subsequent steps run the compiled kernels.

    AD is now available end-to-end through the full time step.
    """

    def __init__(self, *args, poisson_backend: Optional[str] = None, cg_tol: float = CG_DEFAULT_TOL,
                 cg_atol: float = CG_DEFAULT_ATOL, cg_maxiter: int = CG_DEFAULT_MAXITER, **kwargs):
        """See TDGLSolver for *args/**kwargs. Additional keyword-only args:

        poisson_backend: "klujax" (CPU-only, exact) or "cg" (pure JAX,
            GPU-native, iterative — see _mu_poisson_solve_cg). Default:
            "klujax", or "cg" when JAX_PLATFORMS excludes the CPU (klujax is
            then not imported, see the import block).
        cg_tol, cg_atol, cg_maxiter: only used when poisson_backend="cg".
        """
        assert JAX_AVAILABLE, (
            "JAX is not installed.  Run: pip install jax jaxlib"
        )
        if poisson_backend is None:
            poisson_backend = "cg" if _KLUJAX_SKIPPED else "klujax"
        if poisson_backend == "klujax":
            assert KLUJAX_AVAILABLE, (
                "klujax is not installed. JaxTDGLSolver's default 'klujax' "
                "Poisson-solve backend requires it. Run: pip install klujax, "
                "or pass poisson_backend='cg' to use the pure-JAX CG solve "
                "instead (no klujax needed, runs on GPU)."
            )
        elif poisson_backend != "cg":
            raise ValueError(
                f"Unknown poisson_backend {poisson_backend!r}; expected 'klujax' or 'cg'."
            )
        self.poisson_backend = poisson_backend
        self.cg_tol, self.cg_atol, self.cg_maxiter = cg_tol, cg_atol, cg_maxiter
        super().__init__(*args, **kwargs)

        # TDGLSolver.__init__ leaves mu_boundary at zero; only update() fills
        # in the terminal current densities. The scan path never calls
        # update(), so without this, solve_scan / any objective reading
        # self.mu_boundary would silently run with ZERO bias current. Apply
        # the t=0 currents here (the scan path supports constant bias only —
        # TOPOPT_ROADMAP.md 5.4). The dispatch loop is unaffected: update()
        # only rewrites mu_boundary when the current density changes.
        self.update_mu_boundary(0.0)

        # Build JAX operator mirrors after the parent __init__ has
        # already called build_operators() + set_link_exponents()
        self._jax_ops = JaxOperators(self.operators)

        # Convert initial state arrays to JAX
        self._psi_jax = jnp.array(self.psi_init)
        self._mu_jax  = jnp.array(self.mu_init)
        self._mu_boundary_jax = jnp.array(self.mu_boundary)
        self._epsilon_jax     = jnp.array(self.epsilon)

        logger.info(
            f"JaxTDGLSolver initialised — Phase 1+2+3 active "
            f"(poisson_backend={poisson_backend!r})."
        )

    # ------------------------------------------------------------------
    # Override: adaptive_euler_step
    # ------------------------------------------------------------------

    def adaptive_euler_step(
        self,
        step:       int,
        psi,
        abs_sq_psi,
        mu,
        epsilon,
        dt:         float,
    ):
        """Calls the JAX psi update instead of the NumPy/CuPy one."""
        psi_j        = jnp.array(psi)       if not isinstance(psi, jnp.ndarray)        else psi
        abs_sq_psi_j = jnp.array(abs_sq_psi) if not isinstance(abs_sq_psi, jnp.ndarray) else abs_sq_psi
        mu_j         = jnp.array(mu)        if not isinstance(mu, jnp.ndarray)         else mu
        epsilon_j    = jnp.array(epsilon)   if not isinstance(epsilon, jnp.ndarray)    else epsilon

        # Sync link variables from the scipy operator (set by parent's update())
        self._jax_ops.sync_from(self.operators)

        new_psi, new_sq_psi, dt = adaptive_euler_step_jax(
            step, psi_j, abs_sq_psi_j, mu_j, epsilon_j,
            self.gamma, self.u, dt,
            self._jax_ops.psi_laplacian_bcoo,
            self.options,
        )
        return new_psi, new_sq_psi, dt

    # ------------------------------------------------------------------
    # Override: solve_for_observables
    # ------------------------------------------------------------------

    def solve_for_observables(self, psi, dA_dt):
        """Calls the JAX supercurrent + normal-current; SciPy Poisson solve."""
        psi_j = jnp.array(psi) if not isinstance(psi, jnp.ndarray) else psi

        mu_boundary_j = (
            jnp.array(self.mu_boundary)
            if not isinstance(self.mu_boundary, jnp.ndarray)
            else self.mu_boundary
        )

        dA_dt_j = (
            jnp.array(dA_dt)
            if (isinstance(dA_dt, np.ndarray) and not isinstance(dA_dt, jnp.ndarray))
            else dA_dt
        )

        mu, supercurrent, normal_current = solve_for_observables_jax(
            psi_j, dA_dt_j, mu_boundary_j,
            self._jax_ops,
            poisson_backend=self.poisson_backend,
            # No warm start here: this dispatch-loop override doesn't track
            # the previous mu as instance state (the parent's update() keeps
            # it as a local variable). The lax.scan path (JaxTDGLSolverScan)
            # does warm-start CG from the carry's mu — see run_tdgl_scan.
            mu_prev=None,
            cg_tol=self.cg_tol, cg_atol=self.cg_atol, cg_maxiter=self.cg_maxiter,
        )
        return mu, supercurrent, normal_current


# ─────────────────────────────────────────────────────────────────────────────
# Phase 4: lax.scan time loop — no Python dispatch, AD-ready
# ─────────────────────────────────────────────────────────────────────────────

def run_tdgl_scan(
    psi_init:        jnp.ndarray,   # complex128 (N_sites,)
    mu_init:         jnp.ndarray,   # float64    (N_sites,)
    epsilon:         jnp.ndarray,   # float64    (N_sites,)
    mu_boundary:     jnp.ndarray,   # float64    (N_bdry_edges,)
    # psi_laplacian BCOO
    psi_lap_data:    jnp.ndarray,
    psi_lap_indices: jnp.ndarray,
    psi_lap_shape:   tuple,
    # psi_gradient BCOO
    psi_grad_data:   jnp.ndarray,
    psi_grad_indices:jnp.ndarray,
    psi_grad_shape:  tuple,
    # divergence BCOO
    div_data:        jnp.ndarray,
    div_indices:     jnp.ndarray,
    div_shape:       tuple,
    # mu_gradient BCOO
    mu_grad_data:    jnp.ndarray,
    mu_grad_indices: jnp.ndarray,
    mu_grad_shape:   tuple,
    # mu_boundary_laplacian BCOO
    mu_bdry_data:    jnp.ndarray,
    mu_bdry_indices: jnp.ndarray,
    mu_bdry_shape:   tuple,
    # klujax Poisson solve triplets
    edges0:          jnp.ndarray,
    mu_lap_Ai:       jnp.ndarray,
    mu_lap_Aj:       jnp.ndarray,
    mu_lap_Ax:       jnp.ndarray,
    areas:           jnp.ndarray,   # float64 (N_sites,) — only used by poisson_backend="cg"
    gamma:           float,
    u:               float,
    dt:              float,
    n_steps:         int,
    poisson_backend: str = "klujax",
    cg_tol:          float = CG_DEFAULT_TOL,
    cg_atol:         float = CG_DEFAULT_ATOL,
    cg_maxiter:      int = CG_DEFAULT_MAXITER,
    checkpoint_every: int = 0,
    mu_pin:          int = 0,
    max_substep_levels: int = 0,
    thermal=None,
    picard_iterations: int = 1,
    circuit=None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run n_steps of TDGL using jax.lax.scan (fixed dt, no Python dispatch).

    circuit: optional tdgl.circuit.CircuitCoupling (CIRCUIT_READOUT_ROADMAP
        R2): the device is biased through the readout circuit; the wire
        current fraction s = I_w / I_b is carried, the terminal bias is
        scaled by s each step, and s advances with the probe voltage of the
        new mu. Appends two arrays to the returned tuple: s (n_steps,) after
        each step and the device voltage V (n_steps,) in V_0. None (default)
        is the ideal current source, unchanged.

    picard_iterations: with `thermal`, the number of coupling iterations per
        step. 1 (default) is the staggered scheme; k > 1 repeats the psi, mu
        and heat updates with epsilon from the latest theta^{n+1} estimate
        (k times the cost), converging to the fully implicit coupling.

    mu_boundary: (N_bdry_edges,) for a constant bias, or (n_steps,
        N_bdry_edges) for a time-dependent one (row k is applied during step
        k — see JaxTDGLSolverScan.mu_boundary_schedule).

    epsilon: (N_sites,) constant, or (n_steps, N_sites) schedule (row k is
        used during step k, as the NumPy solver's `disorder_epsilon(r, t=t_k)`
        — see JaxTDGLSolverScan.epsilon_schedule). With `thermal`, epsilon is
        the bath-temperature design value epsilon_0 and must be (N_sites,).

    thermal: optional tdgl.thermal.ThermalCoupling (THERMAL_ROADMAP.md §4.1).
        Adds the local temperature theta to the carry, with staggered
        coupling per step: epsilon = (1 + epsilon_0)/theta - 1 for the psi
        update, then a backward-Euler heat step driven by the Joule power of
        the new mu and the external load. Returns two extra arrays:
        theta_final (N_sites,) and max_theta (n_steps,). None (default) runs
        the isothermal solver unchanged.

    mu_pin: gauge-pin site for the klujax solve (see _klujax_solve_gauge_fixed).

    max_substep_levels: adaptive sub-stepping. If > 0, a step whose psi
        update is invalid (negative discriminant) is replaced by two steps of
        dt/2, recursively, up to this many halvings (dt / 2**L). The time per
        scan step stays dt. It is built from lax.cond, so it is
        reverse-differentiable. Caveat: which branch runs is a discrete
        choice, so the objective can have small jumps (of the order of the
        time-discretization error) where the choice changes as the design
        varies. 0 (default) = fixed dt, invalid steps flagged as NaN.

    checkpoint_every: if > 0, run the steps in chunks of this many, each
        wrapped in jax.checkpoint: reverse-mode AD then stores only the
        chunk-boundary states and recomputes each chunk's internals during
        the backward pass. Memory drops from O(n_steps) to
        O(n_steps / K + K) step-states (K ~ sqrt(n_steps) is optimal), for
        roughly one extra forward pass of compute. The forward result is
        identical; 0 (default) disables it.

    All operator data passed as flat JAX arrays — fully JIT-able and
    differentiable via jax.grad / jax.jacrev.

    poisson_backend: "klujax" (default, CPU-only) or "cg" (pure JAX,
        GPU-native — see _mu_poisson_solve_cg). With "cg", each step warm-
        starts from the previous step's mu (the scan carry), which both
        speeds up convergence and makes the gauge-freedom offset (see
        _mu_poisson_solve_cg) vary smoothly instead of jumping step-to-step.

    dt is fixed, and there is no retry: a step whose psi update has a
    negative discriminant (dt too large — the NumPy solver would halve dt
    and retry) leaves those sites frozen and records NaN in `history`.
    Always check `jnp.isnan(history).any()` — outside jax.grad — before
    trusting a result. Stable dt is device/bias dependent and can be far
    below 0.05: a current-biased 4x12 xi strip needs dt <= ~5e-4.

    Returns:
        psi_final:  complex128 (N_sites,)
        mu_final:   float64   (N_sites,)
        history:    float64   (n_steps,) — mean |psi| per step, NaN on
                    steps where the psi update was invalid
    """
    if poisson_backend == "klujax":
        assert KLUJAX_AVAILABLE, (
            "klujax is not installed — run_tdgl_scan's default 'klujax' "
            "backend requires it. Run: pip install klujax, or pass "
            "poisson_backend='cg' to use the pure-JAX CG solve instead."
        )
    elif poisson_backend != "cg":
        raise ValueError(
            f"Unknown poisson_backend {poisson_backend!r}; expected 'klujax' or 'cg'."
        )
    psi_lap   = BCOO((psi_lap_data,   psi_lap_indices),  shape=psi_lap_shape)
    psi_grad  = BCOO((psi_grad_data,  psi_grad_indices), shape=psi_grad_shape)
    div_op    = BCOO((div_data,       div_indices),       shape=div_shape)
    mu_grad_op= BCOO((mu_grad_data,   mu_grad_indices),   shape=mu_grad_shape)
    mu_bdry_op= BCOO((mu_bdry_data,   mu_bdry_indices),   shape=mu_bdry_shape)
    mu_lap_bcoo = BCOO(
        (mu_lap_Ax, jnp.stack([mu_lap_Ai, mu_lap_Aj], axis=1)),
        shape=(areas.shape[0], areas.shape[0]),
    )

    scheduled = mu_boundary.ndim == 2
    if scheduled:
        assert mu_boundary.shape[0] == n_steps, (
            f"mu_boundary schedule has {mu_boundary.shape[0]} rows for {n_steps} steps")
    eps_scheduled = epsilon.ndim == 2
    if eps_scheduled:
        assert epsilon.shape[0] == n_steps, (
            f"epsilon schedule has {epsilon.shape[0]} rows for {n_steps} steps")
        assert thermal is None, "with thermal coupling, epsilon comes from theta; pass epsilon_0 (N,)"

    # Two-temperature model (tdgl.thermal.TwoTempCoupling) is selected by the
    # coupling type: it carries a phonon temperature.
    two_temp = thermal is not None and hasattr(thermal, "theta_ph0")
    if thermal is not None:
        from tdgl.thermal.coupling import HEAT_CG_MAXITER
        from tdgl.thermal.hightemp import epsilon_of_theta
        from tdgl.thermal.model import heat_step_arrays, laplacian_diagonal

        lap_idx = jnp.stack([mu_lap_Ai, mu_lap_Aj], axis=1)
        heat_lap = BCOO((thermal.lap_Ax, lap_idx), shape=(areas.shape[0], areas.shape[0]))
        heat_lap_diag = laplacian_diagonal(heat_lap)
        plain_grad = BCOO((thermal.grad_data, mu_grad_indices), shape=mu_grad_shape)
        n_sites = areas.shape[0]
        if two_temp:
            from tdgl.thermal.twotemp import twotemp_step_arrays
            heat_lap_ph = BCOO((thermal.lap_Ax_ph, lap_idx), shape=(areas.shape[0], areas.shape[0]))
            heat_lap_ph_diag = laplacian_diagonal(heat_lap_ph)

        # Optional 3D substrate under the film (tdgl.thermal.substrate,
        # THREE_D_ROADMAP A2/A3): its state (theta_s, t_s) rides at the end of
        # the thermal carry.
        substrate = getattr(thermal, "substrate", None)
        sigma_exp = getattr(thermal, "sigma_exponent", None)
        normal_above = getattr(thermal, "normal_above", None)

        def sigma_scaled_Ax(theta):
            """mu-Laplacian values with a temperature-dependent normal conductivity
            sigma(theta) = theta^(-s) per edge (tdgl.thermal.hightemp); None when the
            option is off, so the original values are used unchanged."""
            if sigma_exp is None:
                return None
            from tdgl.thermal.hightemp import conductivity_factor, edge_scaled_values
            return edge_scaled_values(mu_lap_Ai, mu_lap_Aj, mu_lap_Ax, conductivity_factor(theta, sigma_exp))[0]

        def heat_update(thetas, mu, load_t):
            """thetas: (theta,) for the one-temperature model, (theta_e,
            theta_ph) for the two-temperature model, each followed by
            (theta_s, t_s) when a substrate is attached; returns the same."""
            # Joule power of the normal current (see tdgl.thermal.joule_power_density):
            # sigma-weighted gradient x plain gradient, half to each endpoint.
            p_edge = (mu_grad_op @ mu) * (plain_grad @ mu) * thermal.edge_measure
            if sigma_exp is not None:
                from tdgl.thermal.hightemp import conductivity_factor
                w = conductivity_factor(thetas[0], sigma_exp)
                p_edge = p_edge * 0.5 * (w[edges0] + w[thermal.edges1])
            p_site = (jax.ops.segment_sum(0.5 * p_edge, edges0, num_segments=n_sites)
                      + jax.ops.segment_sum(0.5 * p_edge, thermal.edges1, num_segments=n_sites))
            joule = thermal.params.joule * p_site / areas
            bath_g, bath = 0.0, 1.0
            if substrate is not None:
                theta_s, t_s = thetas[-2], thetas[-1]
                thetas = thetas[:-2]
                bath_g, bath = substrate.g_top, theta_s[0]
            if two_temp:
                le, lp = load_t
                film = twotemp_step_arrays(thetas[0], thetas[1], dt, areas, heat_lap, heat_lap_diag,
                                           thermal.params, thermal.contact_mask, joule,
                                           0.0 if le is None else le, 0.0 if lp is None else lp,
                                           thermal.tol, HEAT_CG_MAXITER, heat_lap_ph, heat_lap_ph_diag,
                                           bath_g, bath)
            else:
                load = 0.0 if load_t is None else load_t
                film = (heat_step_arrays(thetas[0], dt, areas, heat_lap, heat_lap_diag, thermal.params,
                                         thermal.relax, joule, load, thermal.tol, HEAT_CG_MAXITER,
                                         thermal.c_exponent, thermal.escape_exponent, bath_g, bath),)
            if substrate is None:
                return film
            from tdgl.thermal.substrate import substrate_scan_step
            # the substrate couples to the film's phonons (2T) or its single temperature (1T)
            theta_s = substrate_scan_step(substrate, theta_s, t_s, film[-1], bath, areas, dt)
            return (*film, theta_s, t_s + dt)

    def solve_mu(psi, mu, mub, Ax=None):
        # Supercurrent via covariant gradient, then the Poisson solve for mu
        # (backend-selectable, Phase 5.2). Ax: mu-Laplacian values, e.g.
        # rescaled by a temperature-dependent normal conductivity (hightemp).
        Ax = mu_lap_Ax if Ax is None else Ax
        supercurrent = (psi.conjugate()[edges0] * (psi_grad @ psi)).imag
        rhs = div_op @ supercurrent - mu_bdry_op @ mub
        if poisson_backend == "klujax":
            return _klujax_solve_gauge_fixed(mu_lap_Ai, mu_lap_Aj, Ax, rhs, mu_pin)
        lap = mu_lap_bcoo if Ax is mu_lap_Ax else BCOO((Ax, mu_lap_bcoo.indices), shape=mu_lap_bcoo.shape)
        return _mu_poisson_solve_cg(
            lap, areas, rhs,
            x0=mu, tol=cg_tol, atol=cg_atol, maxiter=cg_maxiter,
        )

    def advance(psi, mu, mub, eps, h, level, Ax=None):
        # psi update (no inner jit — the outer scan is the JIT boundary).
        # Where the discriminant is negative, the update keeps the old psi
        # (NaN-safe); the step is then either subdivided (level > 0) or
        # flagged invalid, never silently accepted.
        new_psi, _, valid = _solve_for_psi_squared_nojit(
            psi, jnp.abs(psi) ** 2, mu, eps, gamma, u, h, psi_lap)

        def accept(_):
            return new_psi, solve_mu(new_psi, mu, mub, Ax), valid

        if level == 0:
            return accept(None)

        def halves(_):
            p1, m1, v1 = advance(psi, mu, mub, eps, h / 2, level - 1, Ax)
            p2, m2, v2 = advance(p1, m1, mub, eps, h / 2, level - 1, Ax)
            return p2, m2, v1 & v2

        return jax.lax.cond(valid, accept, halves, None)

    def step_fn(carry, xs_t):
        if circuit is None:
            return core_step(carry, xs_t, 1.0)
        # readout circuit (tdgl.circuit): the bias is scaled by the wire-current
        # fraction s; s advances with the device (probe) voltage of the new mu
        from tdgl.circuit import circuit_step
        core, s = carry[:-1], carry[-1]
        core, out = core_step(core, xs_t, s)
        mu_new = core[1]
        V = circuit.probe_a @ mu_new - circuit.probe_b @ mu_new
        s_new = circuit_step(circuit, s, V, dt)
        return (*core, s_new), (out, s_new, V)

    def core_step(carry, xs_t, bias_scale):
        mub_t, eps_t, load_t = xs_t
        mub = (mub_t if scheduled else mu_boundary) * bias_scale
        if thermal is None:
            psi, mu = carry
            eps = eps_t if eps_scheduled else epsilon
            psi, mu, valid = advance(psi, mu, mub, eps, dt, max_substep_levels)
            return (psi, mu), jnp.where(valid, jnp.abs(psi).mean(), jnp.nan)
        psi_n, mu_n, thetas_n = carry[0], carry[1], carry[2:]
        # Picard iteration on the coupling: k = 1 is the staggered scheme
        # (epsilon from theta^n); k > 1 re-evaluates epsilon at the latest
        # theta^{n+1} estimate, converging to the fully implicit coupling.
        # With two temperatures, epsilon comes from the electrons, thetas[0].
        thetas = thetas_n
        for _ in range(picard_iterations):
            # step 1: epsilon(theta); eps_bcs = 0 is the GL form (1 + eps0)/theta - 1 exactly
            eps = epsilon_of_theta(epsilon, thetas[0], getattr(thermal, "eps_bcs", 0.0))
            Ax_t = sigma_scaled_Ax(thetas[0])
            psi, mu, valid = advance(psi_n, mu_n, mub, eps, dt, max_substep_levels, Ax_t)  # 2-3
            if normal_above is not None:
                # cells beyond the validity limit are normal metal: psi = 0 there, instead of the
                # slow TDGL decay (tdgl.thermal.hightemp); they regrow from their neighbours when cool
                psi = jnp.where(thetas_n[0] > normal_above, 0.0, psi)
            thetas = heat_update(thetas_n, mu, load_t)                            # step 4
        snapshot = jnp.where(valid, jnp.abs(psi).mean(), jnp.nan)
        return (psi, mu, *thetas), (snapshot, jnp.max(thetas[0]))

    if thermal is None:
        carry = (psi_init, mu_init)
        load_xs = None
    elif two_temp:
        carry = (psi_init, mu_init, thermal.theta_e0, thermal.theta_ph0)
        load_xs = (thermal.load_e, thermal.load_ph)
    else:
        carry = (psi_init, mu_init, thermal.theta0)
        load_xs = thermal.load
    if thermal is not None and getattr(thermal, "substrate", None) is not None:
        sub = thermal.substrate
        carry = (*carry, sub.theta0, jnp.asarray(sub.t0, dtype=sub.theta0.dtype))
    if circuit is not None:
        carry = (*carry, jnp.asarray(circuit.s0, dtype=mu_init.dtype))
    xs = (mu_boundary if scheduled else None,
          epsilon if eps_scheduled else None,
          load_xs)

    def finish(carry, out):
        if circuit is None:
            return finish_core(carry, out)
        out_core, s_hist, v_hist = out
        return (*finish_core(carry[:-1], out_core), s_hist, v_hist)

    def finish_core(carry, out):
        if thermal is None:
            return (*carry, out)
        history, max_theta = out
        # 1T: (psi, mu, history, theta, max_theta);
        # 2T: (psi, mu, history, theta_e, max_theta_e, theta_ph);
        # with a 3D substrate, (theta_s, t) are appended.
        return (*carry[:2], history, carry[2], max_theta, *carry[3:])

    if checkpoint_every <= 0 or checkpoint_every >= n_steps:
        carry, out = jax.lax.scan(step_fn, carry, xs, length=n_steps)
        return finish(carry, out)

    n_chunks, remainder = divmod(n_steps, checkpoint_every)
    n_main = n_chunks * checkpoint_every
    xs_main = jax.tree_util.tree_map(
        lambda a: a[:n_main].reshape((n_chunks, checkpoint_every) + a.shape[1:]), xs)
    xs_rest = jax.tree_util.tree_map(lambda a: a[n_main:], xs)

    @jax.checkpoint
    def chunk_fn(carry, xs_chunk):
        return jax.lax.scan(step_fn, carry, xs_chunk, length=checkpoint_every)

    carry, chunk_out = jax.lax.scan(chunk_fn, carry, xs_main, length=n_chunks)
    out = jax.tree_util.tree_map(lambda a: a.reshape(-1), chunk_out)
    if remainder:
        carry, rest = jax.lax.scan(step_fn, carry, xs_rest, length=remainder)
        out = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), out, rest)
    return finish(carry, out)


# JIT-compiled entry point (n_steps, poisson_backend, cg_maxiter,
# checkpoint_every must be static).
# Guarded for the same import-time reason as solve_for_psi_squared_jax.
if JAX_AVAILABLE:
    run_tdgl_scan_jit = jax.jit(
        run_tdgl_scan,
        static_argnames=(
            "psi_lap_shape", "psi_grad_shape", "div_shape", "mu_grad_shape",
            "mu_bdry_shape", "n_steps", "poisson_backend", "cg_maxiter",
            "checkpoint_every", "max_substep_levels", "picard_iterations",
        ),
    )


def run_tdgl_scan_from_ops(
    psi_init:    jnp.ndarray,
    mu_init:     jnp.ndarray,
    epsilon:     jnp.ndarray,
    mu_boundary: jnp.ndarray,
    jax_ops:     "JaxOperators",
    gamma:       float,
    u:           float,
    dt:          float,
    n_steps:     int,
    poisson_backend: str = "klujax",
    cg_tol:      float = CG_DEFAULT_TOL,
    cg_atol:     float = CG_DEFAULT_ATOL,
    cg_maxiter:  int = CG_DEFAULT_MAXITER,
    operator_data: Optional[OperatorData] = None,
    checkpoint_every: int = 0,
    max_substep_levels: int = 0,
    thermal=None,
    picard_iterations: int = 1,
    circuit=None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Convenience wrapper: unpacks JaxOperators and calls run_tdgl_scan_jit.

    circuit: optional tdgl.circuit.CircuitCoupling (readout circuit, R2);
        appends the wire-current fraction and device voltage histories.

    picard_iterations: coupling iterations per step with `thermal` (1 =
        staggered; see run_tdgl_scan).

    mu_boundary: constant (N_bdry,) or scheduled (n_steps, N_bdry) bias —
        see run_tdgl_scan.
    epsilon: constant (N,) or scheduled (n_steps, N) — see run_tdgl_scan.
    thermal: optional tdgl.thermal.ThermalCoupling (build it with
        tdgl.thermal.thermal_coupling); adds theta_final and max_theta to the
        returned tuple.
    operator_data: optional reweighted operator values (same frozen
        indices), e.g. from tdgl.topopt.material.weighted_operator_data.
        Defaults to jax_ops.operator_data() (uniform material).
    checkpoint_every: gradient checkpointing chunk size (see run_tdgl_scan);
        use ~sqrt(n_steps) for long horizons under jax.grad.
    max_substep_levels: adaptive sub-stepping depth (see run_tdgl_scan).
    """
    ops = jax_ops
    d = ops.operator_data() if operator_data is None else operator_data
    return run_tdgl_scan_jit(
        psi_init, mu_init, epsilon, mu_boundary,
        d.psi_lap_data,                ops.psi_laplacian_bcoo.indices, ops._lap_shape,
        d.psi_grad_data,               ops.psi_gradient_bcoo.indices,  ops._grad_shape,
        ops.divergence_bcoo.data,      ops.divergence_bcoo.indices,    ops.divergence_bcoo.shape,
        d.mu_grad_data,                ops.mu_gradient_bcoo.indices,   ops.mu_gradient_bcoo.shape,
        ops.mu_boundary_lap_bcoo.data, ops.mu_boundary_lap_bcoo.indices, ops.mu_boundary_lap_bcoo.shape,
        ops.edges0,
        ops._mu_lap_Ai, ops._mu_lap_Aj, d.mu_lap_Ax, ops.areas,
        gamma, u, dt, n_steps,
        poisson_backend, cg_tol, cg_atol, cg_maxiter,
        checkpoint_every,
        mu_pin=ops.mu_pin,
        max_substep_levels=max_substep_levels,
        thermal=thermal,
        picard_iterations=picard_iterations,
        circuit=circuit,
    )


class JaxTDGLSolverScan(JaxTDGLSolver):
    """JaxTDGLSolver with Phase 4: the time loop replaced by jax.lax.scan.

    Use solve_scan() instead of solve() for maximum speed and AD access.
    solve() (inherited) still works for compatibility and adaptive stepping.

    solve_scan() returns (psi_final, mu_final, history) directly — no HDF5,
    no runner, no Python overhead.  It compiles on the first call.
    """

    def mu_boundary_schedule(self, n_steps: int, dt: float, t0: float = 0.0) -> jnp.ndarray:
        """Terminal boundary data for each scan step, (n_steps, N_bdry_edges).

        Row k is `update_mu_boundary(t0 + k * dt)` — the same time the NumPy
        dispatch loop uses for step k — so any `terminal_currents(t)`
        callable (ramps, pulses) is reproduced. Leaves self.mu_boundary at
        its t0 value afterwards.
        """
        rows = []
        for k in range(n_steps):
            self.update_mu_boundary(t0 + k * dt)
            rows.append(np.array(self.mu_boundary))
        self.update_mu_boundary(t0)
        return jnp.asarray(np.stack(rows))

    def epsilon_schedule(self, n_steps: int, dt: float, t0: float = 0.0) -> jnp.ndarray:
        """epsilon for each scan step, (n_steps, N_sites): row k is
        `disorder_epsilon(sites, t=t0 + k * dt)`, the value the NumPy solver
        uses for step k. Only for a time-dependent `disorder_epsilon`."""
        assert self.dynamic_epsilon, "disorder_epsilon does not depend on t"
        return jnp.asarray(np.stack([np.asarray(self.update_epsilon(t0 + k * dt))
                                     for k in range(n_steps)]))

    def solve_scan(
        self,
        n_steps: int,
        dt: Optional[float] = None,
        max_substep_levels: int = 0,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Run n_steps using lax.scan.

        Time-dependent terminal currents are applied through
        `mu_boundary_schedule` automatically; a constant bias uses the cheaper
        single-row form. A time-dependent `disorder_epsilon(r, *, t)` is
        applied through `epsilon_schedule` the same way.

        Args:
            n_steps: Number of fixed time steps.
            dt:      Time step. Defaults to options.dt_init.
            max_substep_levels: adaptive sub-stepping depth (see run_tdgl_scan).

        Returns:
            psi_final : complex128 (N_sites,)
            mu_final  : float64   (N_sites,)
            history   : float64   (n_steps,) — mean |psi| per step

        Raises:
            RuntimeError: if any step's psi update was invalid (dt too large;
                see run_tdgl_scan) — the NumPy solver raises in the same case.
        """
        if dt is None:
            dt = self.options.dt_init

        schedule = self.mu_boundary_schedule(n_steps, dt)
        if bool(jnp.all(schedule == schedule[0])):
            schedule = schedule[0]
        epsilon = (self.epsilon_schedule(n_steps, dt) if self.dynamic_epsilon
                   else jnp.array(self.epsilon))
        psi_f, mu_f, history = run_tdgl_scan_from_ops(
            jnp.array(self.psi_init),
            jnp.array(self.mu_init),
            epsilon,
            schedule,
            self._jax_ops,
            self.gamma,
            self.u,
            dt,
            n_steps,
            self.poisson_backend,
            self.cg_tol, self.cg_atol, self.cg_maxiter,
            max_substep_levels=max_substep_levels,
        )
        n_invalid = int(jnp.isnan(history).sum())
        if n_invalid:
            first = int(jnp.argmax(jnp.isnan(history)))
            raise RuntimeError(
                f"lax.scan psi update invalid (negative discriminant) on {n_invalid}"
                f" of {n_steps} steps, first at step {first}, with fixed dt = {dt:.2e}."
                f" Use a smaller dt."
            )
        return psi_f, mu_f, history

    def grad_mean_psi_wrt_epsilon(
        self,
        n_steps: int,
        dt: Optional[float] = None,
    ) -> jnp.ndarray:
        """Example AD use: gradient of mean |psi| at final time w.r.t. epsilon.

        Demonstrates end-to-end differentiability through the scan loop.

        Returns:
            grad_epsilon : float64 (N_sites,)
        """
        if dt is None:
            dt = self.options.dt_init

        jax_ops     = self._jax_ops
        mu_boundary = jnp.array(self.mu_boundary)
        psi_init    = jnp.array(self.psi_init)
        mu_init     = jnp.array(self.mu_init)
        gamma, u    = self.gamma, self.u

        def objective(epsilon):
            psi_f, _mu, _hist = run_tdgl_scan_from_ops(
                psi_init, mu_init, epsilon, mu_boundary,
                jax_ops, gamma, u, dt, n_steps,
                self.poisson_backend, self.cg_tol, self.cg_atol, self.cg_maxiter,
            )
            return jnp.mean(jnp.abs(psi_f))

        return jax.grad(objective)(jnp.array(self.epsilon))
