"""
material.py — void models for density-based topopt
=====================================================
Two ways to interpret a design density of 0, selected per call:

* **Normal metal** (default, ``void_model=None``): x -> epsilon only (SIMP in
  `density.py`). epsilon < 0 kills superconductivity, but the normal
  conductivity stays uniform, so "void" regions are a normal metal that still
  carries current and proximity-suppresses psi at the interface. Right model
  for metallic inclusions / pinning sites.

* **Vacuum / insulator** (``void_model=VacuumModel(...)``, usually with
  ``epsilon_min=None``): weights every mesh edge by a material factor

      w_e = interpolate(rho_e, w_min, 1),   rho_e = (x_i + x_j) / 2

  (SIMP rho**p or RAMP, see `interpolate`)

  applied to the mu Laplacian and mu gradient (normal conductivity,
  div(sigma grad mu) = div J_s, J_n = -sigma grad mu) and to the covariant psi
  Laplacian and psi gradient (superfluid stiffness, so J_s is consistent
  with the psi equation). Neither current crosses into the void, and a
  superconductor/void interface behaves like a free (Neumann) edge instead of
  a normal-metal contact. Right model for etched / patterned films and
  insulating fill (SiO2). Leave epsilon alone (epsilon_min=None): pushing
  epsilon negative as well suppresses psi at the interface like a metal
  contact and removes void sensitivities (psi = 0 is a fixed point, so the
  response to epsilon there is ~psi -> 0). See MATERIALS.md for numbers.

The weighting only rewrites operator `.data` (indices stay frozen): each
off-diagonal is scaled by w_e and each diagonal gets back sum_row |off| (1 - w),
which keeps zero row sums (Neumann), keeps D @ L symmetric (so the CG backend
still applies), and leaves fixed-terminal rows untouched. `w_min > 0` keeps
the mu problem well posed; the price is CG conditioning ~ 1 / w_min (klujax
is unaffected). Pin terminal regions to x=1 — current injected into void has
to leave through w_min-weighted edges.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

from ..solver.jax_solver import JAX_AVAILABLE, OperatorData
from .density import (
    CG_DEFAULT_ATOL,
    CG_DEFAULT_MAXITER,
    CG_DEFAULT_TOL,
    filter_density,
    heaviside_projection,
)

if JAX_AVAILABLE:
    import jax
    import jax.numpy as jnp


def interpolate(rho, low, high, *, method: str = "simp", p: float = 3.0, q: float = 8.0):
    """Material interpolation low -> high as rho goes 0 -> 1.

    "simp": low + (high - low) * rho**p. Slope at rho=0 is 0 for p > 1:
        fully void regions get zero derivative from the interpolation.
    "ramp": low + (high - low) * rho / (1 + q (1 - rho)) (Stolpe & Svanberg).
        Same penalization of intermediate values, but slope (high-low)/(1+q)
        at rho=0, so void regions always keep a nonzero derivative.
    """
    if method == "simp":
        f = rho**p
    elif method == "ramp":
        f = rho / (1.0 + q * (1.0 - rho))
    else:
        raise ValueError(f"Unknown interpolation {method!r}; expected 'simp' or 'ramp'.")
    return low + (high - low) * f


class VacuumModel(NamedTuple):
    """Parameters of the vacuum/insulator void model (see module docstring).

    weight_min: edge weight of fully-void edges relative to solid ones.
        Smaller is closer to true vacuum but worsens CG conditioning.
    method: "simp" or "ramp" interpolation of the edge weight (see
        `interpolate`); p is the SIMP exponent, q the RAMP parameter.
    """

    weight_min: float = 1e-3
    p: float = 3.0
    method: str = "simp"
    q: float = 8.0


def edge_weights(x_proj, i, j, model: VacuumModel):
    """w for the edge (or matrix entry) between sites i and j."""
    rho = 0.5 * (x_proj[i] + x_proj[j])
    return interpolate(rho, model.weight_min, 1.0, method=model.method, p=model.p, q=model.q)


def _reweight_laplacian_data(data, rows, cols, w, n_sites):
    off = rows != cols
    delta = jax.ops.segment_sum(
        jnp.where(off, jnp.abs(data) * (1.0 - w), 0.0), rows, num_segments=n_sites
    )
    return jnp.where(off, data * w, data + delta[rows])


def weighted_operator_data(jax_ops, x_proj, model: VacuumModel = VacuumModel()) -> OperatorData:
    """Vacuum-model operator values for `run_tdgl_scan_from_ops(...,
    operator_data=...)` and `objectives.edge_currents`. Differentiable in x_proj."""
    assert JAX_AVAILABLE, "JAX is not installed."
    n = jax_ops.areas.shape[0]
    base = jax_ops.operator_data()

    lap_rows = jax_ops.psi_laplacian_bcoo.indices[:, 0]
    lap_cols = jax_ops.psi_laplacian_bcoo.indices[:, 1]
    psi_lap = _reweight_laplacian_data(
        base.psi_lap_data, lap_rows, lap_cols,
        edge_weights(x_proj, lap_rows, lap_cols, model), n,
    )
    mu_rows, mu_cols = jax_ops._mu_lap_Ai, jax_ops._mu_lap_Aj
    mu_lap = _reweight_laplacian_data(
        base.mu_lap_Ax, mu_rows, mu_cols,
        edge_weights(x_proj, mu_rows, mu_cols, model), n,
    )
    # Gradient rows are edges, in the same order as edges0/edges1.
    w_edge = edge_weights(x_proj, jax_ops.edges0, jax_ops.edges1, model)
    psi_grad = base.psi_grad_data * w_edge[jax_ops.psi_gradient_bcoo.indices[:, 0]]
    mu_grad = base.mu_grad_data * w_edge[jax_ops.mu_gradient_bcoo.indices[:, 0]]
    return OperatorData(psi_lap, psi_grad, mu_grad, mu_lap)


class DesignDomain(NamedTuple):
    """Sites excluded from the design: `fixed_solid` stays x = 1 (e.g.
    terminals, pads), `fixed_void` stays x = 0 (e.g. a required gap). Boolean
    arrays over the mesh sites. Applied before the filter (fixed material
    also shapes its neighborhood) and after the projection (fixed sites are
    exactly 0/1), so dJ/dx is exactly 0 on them."""

    fixed_solid: "jnp.ndarray"
    fixed_void: "jnp.ndarray"

    def apply(self, x):
        return jnp.where(self.fixed_solid, 1.0, jnp.where(self.fixed_void, 0.0, x))

    @property
    def free(self):
        return ~(self.fixed_solid | self.fixed_void)


def terminal_design_domain(solver, margin: float = 1.0, fixed_void=None) -> DesignDomain:
    """DesignDomain with every site within `margin` (units of xi) of a current
    terminal fixed solid. Essential with the insulator model: current
    injected into void has nowhere to go. A margin of about one filter radius
    keeps the filter from greying the terminals' neighborhood."""
    import numpy as np

    sites = np.asarray(solver.operators.mesh.sites)
    terminal_sites = np.concatenate([np.asarray(t.site_indices) for t in solver.terminal_info])
    d2 = ((sites[:, None, :] - sites[None, terminal_sites, :]) ** 2).sum(-1).min(axis=1)
    solid = d2 <= margin**2
    void = np.zeros(len(sites), bool) if fixed_void is None else np.asarray(fixed_void, bool)
    assert not (solid & void).any(), "a site cannot be both fixed solid and fixed void"
    return DesignDomain(jnp.asarray(solid), jnp.asarray(void))


class MaterialFields(NamedTuple):
    x_filt: "jnp.ndarray"
    x_proj: "jnp.ndarray"
    epsilon: "jnp.ndarray"
    operator_data: Optional[OperatorData]  # None for the normal-metal model


def density_to_material(
    x,
    jax_ops,
    *,
    radius: float,
    beta,
    eta: float = 0.5,
    epsilon_min: Optional[float] = None,
    epsilon_max: float = 1.0,
    p: float = 3.0,
    epsilon_method: str = "simp",
    q: float = 8.0,
    void_model: Optional[VacuumModel] = None,
    domain: Optional[DesignDomain] = None,
    filter_tol: float = CG_DEFAULT_TOL,
    filter_atol: float = CG_DEFAULT_ATOL,
    filter_maxiter: int = CG_DEFAULT_MAXITER,
    filter_x0=None,
) -> MaterialFields:
    """filter -> projection -> material fields. Pass the result on as
    `run_tdgl_scan_from_ops(..., m.epsilon, ..., operator_data=m.operator_data)`.

    Material definitions (see tdgl/topopt/MATERIALS.md):
      * normal-metal void: `epsilon_min=<negative>`, `void_model=None`.
        Identical to `density.density_pipeline` for epsilon_method="simp".
      * insulator/vacuum void (recommended for etched films or SiO2 fill):
        `void_model=VacuumModel()`, `epsilon_min=None` — epsilon stays at
        epsilon_max everywhere and the void is defined by the edge weights
        alone. Matches a real cut-out geometry and keeps void sensitivities.
      * both: `void_model=VacuumModel()` and a negative `epsilon_min`.

    epsilon_method / p / q: "simp" or "ramp" interpolation of epsilon
    (see `interpolate`); ignored when epsilon_min is None.
    domain: optional DesignDomain of fixed solid / void sites (see
    `terminal_design_domain`).
    """
    if epsilon_min is None and void_model is None:
        raise ValueError("epsilon_min=None (no epsilon interpolation) needs a void_model.")
    assert epsilon_max <= 1.0, f"epsilon_max must be <= 1, got {epsilon_max}"
    if domain is not None:
        x = domain.apply(x)
    x_filt = filter_density(
        x, jax_ops, radius,
        tol=filter_tol, atol=filter_atol, maxiter=filter_maxiter, x0=filter_x0,
    )
    x_proj = heaviside_projection(x_filt, beta, eta=eta)
    if domain is not None:
        x_proj = domain.apply(x_proj)
    if epsilon_min is None:
        epsilon = jnp.full_like(x_proj, epsilon_max)
    else:
        epsilon = interpolate(x_proj, epsilon_min, epsilon_max, method=epsilon_method, p=p, q=q)
    op_data = None if void_model is None else weighted_operator_data(jax_ops, x_proj, void_model)
    return MaterialFields(x_filt, x_proj, epsilon, op_data)
