"""
coupling.py — staggered TDGL + heat coupling inside the lax.scan
=================================================================
THERMAL_ROADMAP.md §4.1. Per scan step n -> n+1:

  1. epsilon^n = (1 + epsilon_0) / theta^n - 1
  2. psi update with epsilon^n                      (unchanged TDGL step)
  3. mu solve                                       (unchanged)
  4. theta^{n+1}: backward-Euler heat step with the Joule power of mu^{n+1}
     and the external load q^{n+1}

`ThermalCoupling` is the pytree that `run_tdgl_scan(..., thermal=...)`
consumes; build it with `thermal_coupling`. Passing `thermal=None` (default)
runs the unchanged isothermal solver.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

from ..solver.jax_solver import JAX_AVAILABLE
from .model import GaussianHotspot, ThermalParameters, relaxation_rate

if JAX_AVAILABLE:
    import jax.numpy as jnp


HEAT_CG_MAXITER = 500  # static; the mass-dominated system converges in a few iterations


class ThermalCoupling(NamedTuple):
    """Arrays the scan needs for the heat step (all JAX leaves).

    theta0:       initial temperature (N,)
    params:       ThermalParameters (scalars; differentiable)
    relax:        per-site cooling rate C / tau_esc + h_c * mask (N,)
    load:         external load per step (n_steps, N), row k = q(t0 + (k+1) dt),
                  or None
    lap_Ax:       values of the (uniform) heat Laplacian on the mu_laplacian
                  indices (Ai, Aj)
    grad_data:    values of the uniform mu gradient (Joule power)
    edge_measure: edge length x dual edge length (Joule power)
    edges1:       second endpoint of each edge (edges0 is already in the scan)
    tol:          heat CG relative tolerance
    """

    theta0: "jnp.ndarray"
    params: ThermalParameters
    relax: "jnp.ndarray"
    load: Optional["jnp.ndarray"]
    lap_Ax: "jnp.ndarray"
    grad_data: "jnp.ndarray"
    edge_measure: "jnp.ndarray"
    edges1: "jnp.ndarray"
    tol: float = 1e-12
    c_exponent: float = 0.0          # C(theta) = C theta^n (1: electrons, 3: phonons)
    escape_exponent: float = 0.0     # tau_esc(theta) = tau_esc theta^(-m)
    substrate: object = None         # tdgl.thermal.substrate.SubstrateCoupling (3D substrate), or None
    eps_bcs: float = 0.0             # 0: epsilon(theta) in GL form; 1: BCS-consistent below T_c (hightemp.py)
    sigma_exponent: object = None    # None: constant normal conductivity; s: sigma ~ theta^(-s) (hightemp.py)
    normal_above: object = None      # None: off; theta_v: psi = 0 where theta > theta_v (normal metal)


def load_schedule(sources: Sequence[GaussianHotspot], sites, areas, n_steps: int, dt: float,
                  t0: float = 0.0):
    """External load per scan step, (n_steps, N): row k is q at t0 + (k+1) dt,
    the end of step k (backward Euler)."""
    t = t0 + dt * (jnp.arange(n_steps) + 1.0)
    q = jnp.zeros((n_steps, areas.shape[0]))
    for s in sources:
        q = q + s.energy * s.temporal(t)[:, None] * s.spatial(sites, areas)[None, :]
    return q


def thermal_coupling(jax_ops, params: ThermalParameters, n_steps: int, dt: float, *,
                     theta0=None, sources: Sequence[GaussianHotspot] = (), sites=None,
                     contact_mask=None, t0: float = 0.0, tol: float = 1e-12,
                     laplacian_data=None, extra_load=None, c_exponent: float = 0.0,
                     escape_exponent: float = 0.0, eps_bcs: float = 0.0, sigma_exponent=None,
                     normal_above=None) -> ThermalCoupling:
    """Build the ThermalCoupling for `run_tdgl_scan(..., thermal=...)`.

    theta0: initial temperature (default: bath, theta = 1 everywhere).
    sources: GaussianHotspot loads (need `sites`).
    contact_mask: per-site 0/1 array where the contact sink h_c applies.
    laplacian_data: weighted heat-Laplacian values from a design
        (tdgl.thermal.thermal_laplacian_data); params.heat_capacity may be
        per-site (tdgl.thermal.thermal_parameters). Default: uniform film.
    extra_load: precomputed load schedule (n_steps, N), e.g. external
        deposits from tdgl.thermal.deposits_to_load (same t0 / dt window).
    c_exponent, escape_exponent: temperature-dependent heat capacity and
        escape time (see tdgl.thermal.model.heat_step_arrays); 0 = constant.
    eps_bcs: weight of the BCS-consistent epsilon(theta) below T_c
        (tdgl.thermal.hightemp); 0 (default) = the GL form.
    sigma_exponent: normal conductivity sigma(theta) = theta^(-s) in the mu
        Poisson operator and the Joule power; None (default) = constant.
    normal_above: theta_v; cells hotter than theta_v at the start of a step
        are set normal (psi = 0) after the TDGL update; None (default) = off.
    """
    n = jax_ops.areas.shape[0]
    theta0 = jnp.ones(n) if theta0 is None else jnp.asarray(theta0)
    load = None
    if sources:
        assert sites is not None, "hotspot sources need the mesh sites"
        load = load_schedule(sources, jnp.asarray(sites), jax_ops.areas, n_steps, dt, t0)
    if extra_load is not None:
        load = jnp.asarray(extra_load) if load is None else load + jnp.asarray(extra_load)
    return ThermalCoupling(
        theta0=theta0,
        params=params,
        relax=relaxation_rate(params, contact_mask) * jnp.ones(n),
        load=load,
        lap_Ax=jax_ops._mu_lap_Ax if laplacian_data is None else laplacian_data,
        grad_data=jax_ops.mu_gradient_bcoo.data,
        edge_measure=jax_ops.edge_lengths * jax_ops.dual_edge_lengths,
        edges1=jax_ops.edges1,
        tol=tol,
        c_exponent=float(c_exponent),
        escape_exponent=float(escape_exponent),
        eps_bcs=float(eps_bcs),
        sigma_exponent=None if sigma_exponent is None else float(sigma_exponent),
        normal_above=None if normal_above is None else float(normal_above),
    )
