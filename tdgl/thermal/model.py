"""
model.py — single-temperature Fourier heat equation on the TDGL mesh
=======================================================================
The default thermal model of THERMAL_ROADMAP.md §2.1, in dimensionless
form (time in tau_0, lengths in xi, temperature as theta = T / T_bath):

    C dtheta/dt = kappa lap(theta) + eta P_J - C (theta - 1)/tau_esc
                  - h_c (theta - 1) + q(r, t)

  C        heat capacity                     (ThermalParameters.heat_capacity)
  kappa    thermal conductivity              (.conductivity)
  eta      Joule-heating prefactor           (.joule)
  tau_esc  escape time to the substrate      (.escape_time; inf = none)
  h_c      extra cooling at contact sites    (.contact_sink, applied on a mask:
           a Robin-type heat sink that keeps the system symmetric)
  q        external load (GaussianHotspot)

Coupling to TDGL (T1 only needs the heat part):

    epsilon(r, t) = (1 + epsilon_0(r)) / theta(r, t) - 1,

which equals the design epsilon_0 at theta = 1 (bath temperature).

Discretization: the same finite-volume Laplacian L (pure Neumann: film
edges are adiabatic) and site areas a_i as the mu problem, backward Euler:

    (D (C/dt + C/tau_esc + h_c) - kappa D L) theta^{n+1}
        = D (C/dt theta^n + (C/tau_esc + h_c) + eta P_J + q^{n+1}),

with D = diag(a). The matrix is symmetric positive definite and
mass-dominated, so Jacobi-preconditioned CG converges in few iterations;
it is pure JAX (differentiable, GPU-capable). Because 1^T D L = 0, the
scheme conserves energy exactly:

    sum_i a_i C (theta^{n+1} - theta^n)
        = dt sum_i a_i [eta P_J + q - (C/tau_esc + h_c)(theta^{n+1} - 1)].
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional, Sequence

from ..solver.jax_solver import JAX_AVAILABLE

if JAX_AVAILABLE:
    import jax
    import jax.numpy as jnp
    from jax.scipy.sparse.linalg import cg as _jax_cg


class ThermalParameters(NamedTuple):
    """Dimensionless parameters of the heat equation (see module docstring).
    Physical-unit conversion is roadmap phase T0; values here are
    dimensionless (time tau_0, length xi, temperature T_bath)."""

    heat_capacity: float = 1.0
    conductivity: float = 1.0
    escape_time: float = math.inf
    joule: float = 1.0
    contact_sink: float = 0.0


class GaussianHotspot(NamedTuple):
    """External heat load: energy `energy` deposited with a Gaussian profile
    of standard deviation `radius` around `center`, over a Gaussian pulse
    of width `duration` centred at `t0`. The spatial profile is normalized
    on the mesh (sum_i a_i g_i = 1) and the time profile per step, so the
    injected energy is exactly `energy` on any mesh and time step (as long
    as the pulse lies inside the simulated window)."""

    center: tuple
    radius: float
    energy: float
    t0: float
    duration: float

    def spatial(self, sites, areas):
        r2 = jnp.sum((sites - jnp.asarray(self.center)) ** 2, axis=1)
        g = jnp.exp(-r2 / (2 * self.radius**2))
        return g / jnp.sum(areas * g)

    def temporal(self, t):
        return jnp.exp(-((t - self.t0) ** 2) / (2 * self.duration**2)) / (
            math.sqrt(2 * math.pi) * self.duration)


class InitialHotspot(NamedTuple):
    """Initial condition theta(r, 0) = 1 + amplitude * exp(-|r - c|^2 / 2 radius^2)."""

    center: tuple
    radius: float
    amplitude: float

    def theta0(self, sites):
        r2 = jnp.sum((sites - jnp.asarray(self.center)) ** 2, axis=1)
        return 1.0 + self.amplitude * jnp.exp(-r2 / (2 * self.radius**2))


def epsilon_from_theta(epsilon0, theta):
    """epsilon = (1 + epsilon0) / theta - 1: the TDGL pair-breaking parameter
    at local temperature theta = T / T_bath, for a design whose bath-
    temperature value is epsilon0 (= T_c / T_bath - 1). Stays <= 1 for
    theta >= 1 because epsilon0 <= 1."""
    return (1.0 + epsilon0) / theta - 1.0


def joule_power_density(mu, jax_ops, operator_data=None):
    """Joule power density of the normal current, per site.

    Edge power P_e = sigma_e (grad mu)_e^2 e_e s_e, so that sum_e P_e equals
    the discrete dissipation mu^T (-D L^sigma) mu of the Poisson problem
    exactly; each edge gives half to each endpoint, divided by the site
    area. With `operator_data` (insulator model), sigma_e (grad mu)_e is the
    weighted gradient, so no division by the weight is needed.
    """
    grad = jax_ops.mu_gradient_bcoo @ mu
    if operator_data is None:
        sig_grad = grad
    else:
        from jax.experimental.sparse import BCOO
        sig_grad = BCOO((operator_data.mu_grad_data, jax_ops.mu_gradient_bcoo.indices),
                        shape=jax_ops.mu_gradient_bcoo.shape) @ mu
    p_edge = sig_grad * grad * jax_ops.edge_lengths * jax_ops.dual_edge_lengths
    n = jax_ops.areas.shape[0]
    p_site = jax.ops.segment_sum(0.5 * p_edge, jax_ops.edges0, num_segments=n) + \
        jax.ops.segment_sum(0.5 * p_edge, jax_ops.edges1, num_segments=n)
    return p_site / jax_ops.areas


def laplacian_diagonal(L):
    rows, cols = L.indices[:, 0], L.indices[:, 1]
    return jax.ops.segment_sum(jnp.where(rows == cols, L.data, 0.0), rows,
                               num_segments=L.shape[0])


def relaxation_rate(params: ThermalParameters, contact_mask=None):
    """Per-site cooling rate C / tau_esc + h_c * mask. Works with traced
    parameters: an infinite escape time gives C / inf = 0."""
    relax = params.heat_capacity / params.escape_time
    if contact_mask is not None:
        relax = relax + params.contact_sink * contact_mask
    return relax


def heat_step_arrays(theta, dt, areas, L, L_diag, params: ThermalParameters, relax,
                     joule=0.0, load=0.0, tol=1e-12, maxiter=2000,
                     c_exponent=0.0, escape_exponent=0.0, bath_g=0.0, bath_theta=1.0):
    """Backward-Euler heat step on raw arrays (usable inside the TDGL scan).

    bath_g, bath_theta: an extra sink -bath_g (theta - bath_theta) per area
    (the 3D substrate's interface; tdgl.thermal.substrate). The defaults
    (0, 1) leave the step unchanged.
    L: BCOO Laplacian (same indices as mu_laplacian), L_diag its diagonal,
    relax: per-site cooling rate (relaxation_rate) at theta = 1.

    Temperature-dependent heat capacity and escape time (lagged: evaluated
    at the start of the step), C(theta) = C theta^c_exponent and
    tau_esc(theta) = tau_esc theta^(-escape_exponent): c_exponent = 1 for
    normal electrons, 3 for phonons. Both exponents 0 (default) reproduce the
    constant-parameter step exactly."""
    C0, kappa = params.heat_capacity, params.conductivity
    C = C0 * theta**c_exponent
    # escape rate 1/tau(theta) = theta^m / tau_esc, written as a rate so that
    # tau_esc = inf (no escape) has a finite derivative: the form
    # C / (tau_esc theta^-m) differentiates to inf * 0 and gave wrong
    # gradients through the scan for tau_esc = inf.
    rate = theta**escape_exponent / params.escape_time
    relax = relax + (C * rate - C0 / params.escape_time)       # contact sink part unchanged
    a = C / dt + relax + bath_g

    def matvec(v):
        return areas * (a * v) - kappa * areas * (L @ v)

    diag = areas * a - kappa * areas * L_diag
    b = areas * (C / dt * theta + relax * 1.0 + joule + load + bath_g * bath_theta)
    # atol floor: see twotemp.twotemp_step_arrays (zero adjoint right-hand side
    # with the reused x0 would otherwise iterate to 0/0 in reverse mode).
    theta_new, _ = _jax_cg(matvec, b, x0=theta, tol=tol, atol=1e-12, maxiter=maxiter, M=lambda r: r / diag)
    return theta_new


def heat_step(theta, dt, jax_ops, params: ThermalParameters, *, joule=0.0, load=0.0,
              contact_mask=None, laplacian=None, tol=1e-12, maxiter=2000,
              c_exponent=0.0, escape_exponent=0.0):
    """One backward-Euler step theta^n -> theta^{n+1} (see module docstring).

    joule: eta * P_J already evaluated (per-site density) or 0.
    load:  q^{n+1} (per-site density) or 0.
    laplacian: optional BCOO with the same indices as mu_laplacian (e.g. a
        conductance-weighted one, roadmap T5); default the uniform one.
    """
    L = jax_ops.mu_laplacian_bcoo if laplacian is None else laplacian
    return heat_step_arrays(theta, dt, jax_ops.areas, L, laplacian_diagonal(L), params,
                            relaxation_rate(params, contact_mask), joule, load, tol, maxiter,
                            c_exponent, escape_exponent)


def thermal_energy(theta, jax_ops, params: ThermalParameters):
    """Excess thermal energy sum_i a_i C (theta_i - 1)."""
    return jnp.sum(jax_ops.areas * params.heat_capacity * (theta - 1.0))


def run_heat(theta0, jax_ops, params: ThermalParameters, dt: float, n_steps: int, *,
             sites=None, sources: Sequence[GaussianHotspot] = (), contact_mask=None,
             laplacian=None, load=None, tol=1e-12, maxiter=2000,
             c_exponent=0.0, escape_exponent=0.0):
    """Standalone heat equation (no TDGL) over n_steps with lax.scan.

    c_exponent, escape_exponent: temperature-dependent C and tau_esc (see
    heat_step_arrays). With them, the "energy" diagnostic below is still the
    constant-C expression; use the enthalpy for balances.

    load: optional precomputed load schedule (n_steps, N), e.g. from
    tdgl.thermal.deposits_to_load; added to the `sources`.
    laplacian: optional weighted heat Laplacian (tdgl.thermal.material);
    params.heat_capacity may be per-site (tdgl.thermal.thermal_parameters).

    Returns theta_final and per-step diagnostics (dict of arrays): thermal
    energy, max theta, injected energy and escaped energy of the step — the
    terms of the discrete energy balance.
    """
    areas = jax_ops.areas
    relax = relaxation_rate(params, contact_mask)
    profiles = [s.spatial(sites, areas) for s in sources]

    extra = jnp.zeros((n_steps, areas.shape[0])) if load is None else jnp.asarray(load)

    def step(theta, xs):
        k, q_extra = xs
        t_next = (k + 1) * dt
        load = sum((s.energy * s.temporal(t_next) * g for s, g in zip(sources, profiles)),
                   jnp.zeros_like(theta)) + q_extra
        theta_new = heat_step(theta, dt, jax_ops, params, load=load, contact_mask=contact_mask,
                              laplacian=laplacian, tol=tol, maxiter=maxiter,
                              c_exponent=c_exponent, escape_exponent=escape_exponent)
        diag = dict(
            energy=thermal_energy(theta_new, jax_ops, params),
            max_theta=jnp.max(theta_new),
            injected=dt * jnp.sum(areas * load),
            escaped=dt * jnp.sum(areas * relax * (theta_new - 1.0)),
        )
        return theta_new, diag

    theta_f, hist = jax.lax.scan(step, theta0, (jnp.arange(n_steps), extra))
    return theta_f, hist
