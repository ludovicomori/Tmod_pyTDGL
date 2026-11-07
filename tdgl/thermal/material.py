"""
material.py — thermal properties from the design density (THERMAL_ROADMAP T5)
===============================================================================
The film (rho = 1) and the void (rho = 0) conduct and store heat
differently: an etched gap is vacuum (no conduction, no heat capacity), an
oxide-filled gap (e.g. SiO2) conducts and stores heat, but much less than
the film's electrons + phonons. Both are described by two ratios relative to
the film:

    k_void = kappa_void / kappa_film,     c_void = C_void / C_film.

Interpolation (same machinery as the insulator model of tdgl.topopt):

    conductance of edge e:   kappa_e = kappa * interp(rho_e, k_void, 1; SIMP p)
                             rho_e = (x_i + x_j) / 2
    heat capacity of site i: C_i = C * (c_void + (1 - c_void) x_i)   (linear:
                             heat capacities add by volume)

The weighted Laplacian keeps the frozen indices of the mu Laplacian, its rows
sum to zero (Neumann; energy conservation is exact) and D L stays symmetric,
so the backward-Euler system stays SPD for Jacobi-CG. For vacuum, k_void and
c_void must stay > 0 (a floor, as for the TDGL vacuum model): void sites then
keep the bath temperature up to O(k_void) and carry no heat.
"""

from __future__ import annotations

from typing import NamedTuple

from ..solver.jax_solver import JAX_AVAILABLE
from ..topopt.material import VacuumModel, _reweight_laplacian_data, edge_weights
from .model import ThermalParameters

if JAX_AVAILABLE:
    import jax.numpy as jnp
    from jax.experimental.sparse import BCOO


class ThermalMaterial(NamedTuple):
    """Void-to-film ratios of conductivity and heat capacity.

    Presets: VACUUM (etched gap), and an oxide gap via e.g.
    ThermalMaterial(k_void=0.1, c_void=0.5) — the ratios must come from the
    T0 parameter table for the actual film and oxide.
    """

    k_void: float = 1e-3
    c_void: float = 1e-3
    p: float = 3.0


VACUUM = ThermalMaterial()


def thermal_laplacian_data(jax_ops, x_proj, mat: ThermalMaterial = VACUUM):
    """Values of the conductance-weighted heat Laplacian (mu-Laplacian
    indices), for `thermal_coupling(..., laplacian_data=...)`."""
    rows, cols = jax_ops._mu_lap_Ai, jax_ops._mu_lap_Aj
    w = edge_weights(x_proj, rows, cols, VacuumModel(weight_min=mat.k_void, p=mat.p))
    return _reweight_laplacian_data(jax_ops._mu_lap_Ax, rows, cols, w, jax_ops.areas.shape[0])


def thermal_laplacian(jax_ops, x_proj, mat: ThermalMaterial = VACUUM):
    """The weighted heat Laplacian as a BCOO (for heat_step / run_heat)."""
    n = jax_ops.areas.shape[0]
    return BCOO((thermal_laplacian_data(jax_ops, x_proj, mat),
                 jnp.stack([jax_ops._mu_lap_Ai, jax_ops._mu_lap_Aj], axis=1)), shape=(n, n))


def thermal_parameters(params: ThermalParameters, x_proj, mat: ThermalMaterial = VACUUM):
    """`params` with a per-site heat capacity C_i = C (c_void + (1 - c_void) x_i).
    Substrate escape then acts with each site's own C (C_i / tau_esc)."""
    C = params.heat_capacity * (mat.c_void + (1.0 - mat.c_void) * x_proj)
    return params._replace(heat_capacity=C)
