"""
twotemp.py — optional two-temperature (electron-phonon) heat model
===================================================================
TWO_TEMPERATURE_ROADMAP.md. Independent of the one-temperature model in
model.py (which stays the default):

    C_e(th_e) d th_e/dt   = div(k_e grad th_e)   + eta P_J + q_e  - G (th_e - th_ph) - h_c m (th_e - 1)
    C_ph(th_ph) d th_ph/dt = div(k_ph grad th_ph) + q_ph          + G (th_e - th_ph) - C_ph (th_ph - 1)/tau_esc

with C_e = C_e0 th_e^n_e, C_ph = C_ph0 th_ph^n_ph, G = G0 thbar^p
(thbar = (th_e + th_ph)/2), all lagged at the start of the step. TDGL
couples through th_e: epsilon = (1 + eps0)/th_e - 1.

Backward Euler: one symmetric positive-definite block solve per step for
X = (th_e, th_ph) in R^{2N} (equal off-diagonal blocks -D G), by
Jacobi-preconditioned CG. With constant C, no escape and no sink, the
exchange cancels in the total and the energy is conserved exactly.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

from ..solver.jax_solver import JAX_AVAILABLE
from .model import GaussianHotspot, laplacian_diagonal

if JAX_AVAILABLE:
    import jax
    import jax.numpy as jnp
    from jax.scipy.sparse.linalg import cg as _jax_cg


class TwoTempParameters(NamedTuple):
    """Dimensionless two-temperature parameters (time tau_0, length xi,
    temperature T_bath). C_e0 / C_ph0 may be per-site arrays (design map)."""

    C_e0: float = 0.5
    C_ph0: float = 0.5
    kappa_e: float = 0.02
    kappa_ph: float = 0.0
    G0: float = 0.05                 # = C_e0 / tau_e-ph
    escape_time: float = math.inf    # phonons -> substrate
    joule: float = 1.0               # into the electrons
    contact_sink: float = 0.0        # electrons, on the contact mask
    n_e: float = 0.0                 # C_e ~ th_e^n_e   (1: normal electrons)
    n_ph: float = 0.0                # C_ph ~ th_ph^n_ph (3: phonons)
    p_exchange: float = 0.0          # G ~ thbar^p      (4: linearized T^5 law)
    kappa_e_exponent: float = 0.0    # kappa_e ~ th_e^q (1: Wiedemann-Franz at constant sigma); hightemp.py
    ce_gap: float = 0.0              # weight of the gap-reduced (superconducting) C_e below T_c; hightemp.py
    theta_c: float = 2.0             # T_c / T_b (= 1 + eps0) for ce_gap


def from_one_temperature(C: float, kappa: float, escape_time: float, *, ratio_ph_e: float,
                         tau_eph: float, kappa_ph_fraction: float = 0.0, joule: float = 1.0,
                         contact_sink: float = 0.0, n_e: float = 0.0, n_ph: float = 0.0,
                         p_exchange: float = 0.0) -> TwoTempParameters:
    """Split one-temperature groups into a two-temperature set with the same
    total heat capacity: C_e0 = C / (1 + r), C_ph0 = C r / (1 + r)
    (r = C_ph / C_e at the bath), electronic conduction kappa (minus the
    phonon share), G0 = C_e0 / tau_e-ph."""
    C_e0 = C / (1.0 + ratio_ph_e)
    C_ph0 = C - C_e0
    return TwoTempParameters(C_e0=C_e0, C_ph0=C_ph0, kappa_e=kappa * (1 - kappa_ph_fraction),
                             kappa_ph=kappa * kappa_ph_fraction, G0=C_e0 / tau_eph,
                             escape_time=escape_time, joule=joule, contact_sink=contact_sink,
                             n_e=n_e, n_ph=n_ph, p_exchange=p_exchange)


def twotemp_step_arrays(th_e, th_ph, dt, areas, L, L_diag, p: TwoTempParameters, contact_mask=0.0,
                        joule=0.0, q_e=0.0, q_ph=0.0, tol=1e-12, maxiter=2000, L_ph=None, L_ph_diag=None,
                        bath_g=0.0, bath_theta=1.0):
    """One backward-Euler step (th_e, th_ph)^n -> ^{n+1} (see module docstring).
    joule: eta P_J already evaluated (electrons); q_e, q_ph: loads.
    L_ph: optional separate Laplacian for the phonons (e.g. phonons also
    conduct through the oxide while electrons only through the wire).
    bath_g, bath_theta: an extra phonon sink -bath_g (th_ph - bath_theta)
    per area (the 3D substrate's interface; tdgl.thermal.substrate). The
    defaults (0, 1) leave the step unchanged."""
    n = th_e.shape[0]
    if L_ph is None:
        L_ph, L_ph_diag = L, L_diag
    # temperature-dependent electronic conductivity (lagged); exponent 0 leaves L unchanged exactly
    from .hightemp import edge_scaled_laplacian
    L, L_diag = edge_scaled_laplacian(L, L_diag, th_e ** p.kappa_e_exponent)
    from .hightemp import electron_heat_capacity
    C_e = electron_heat_capacity(p.C_e0, p.n_e, th_e, p.ce_gap, p.theta_c)
    C_ph = p.C_ph0 * th_ph**p.n_ph
    G = p.G0 * (0.5 * (th_e + th_ph)) ** p.p_exchange
    sink = p.contact_sink * contact_mask
    esc = C_ph / p.escape_time
    a_e = C_e / dt + G + sink
    a_ph = C_ph / dt + G + esc + bath_g

    def matvec(X):
        ve, vp = X[:n], X[n:]
        re = areas * (a_e * ve) - p.kappa_e * areas * (L @ ve) - areas * G * vp
        rp = areas * (a_ph * vp) - p.kappa_ph * areas * (L_ph @ vp) - areas * G * ve
        return jnp.concatenate([re, rp])

    diag = jnp.concatenate([areas * a_e - p.kappa_e * areas * L_diag,
                            areas * a_ph - p.kappa_ph * areas * L_ph_diag])
    b = jnp.concatenate([areas * (C_e / dt * th_e + sink + joule + q_e),
                         areas * (C_ph / dt * th_ph + esc + q_ph + bath_g * bath_theta)])
    # atol: a floor for the stopping test. In the adjoint (reverse-mode) solve
    # jax's cg reuses this x0 with a cotangent that can be exactly zero; with
    # a purely relative tolerance it then iterates to an exactly zero
    # residual and divides 0/0 (NaN gradients). The forward relative test
    # (tol * |b|, |b| ~ 1e2-1e4 here) is far above this floor.
    X, _ = _jax_cg(matvec, b, x0=jnp.concatenate([th_e, th_ph]), tol=tol, atol=CG_ATOL, maxiter=maxiter,
                   M=lambda r: r / diag)
    return X[:n], X[n:]


CG_ATOL = 1e-12


class TwoTempCoupling(NamedTuple):
    """What `run_tdgl_scan(..., thermal=...)` needs for the two-temperature
    model (selected by passing this instead of a ThermalCoupling). Build it
    with `twotemp_coupling`. All leaves are JAX arrays / floats."""

    theta_e0: "jnp.ndarray"
    theta_ph0: "jnp.ndarray"
    params: TwoTempParameters
    contact_mask: "jnp.ndarray"
    load_e: object                 # (n_steps, N) or None
    load_ph: object                # (n_steps, N) or None
    lap_Ax: "jnp.ndarray"          # electron heat Laplacian values (mu-Laplacian indices)
    lap_Ax_ph: "jnp.ndarray"       # phonon heat Laplacian values
    grad_data: "jnp.ndarray"
    edge_measure: "jnp.ndarray"
    edges1: "jnp.ndarray"
    tol: float = 1e-12
    substrate: object = None       # tdgl.thermal.substrate.SubstrateCoupling (3D substrate), or None
    eps_bcs: float = 0.0           # 0: epsilon(theta_e) in GL form; 1: BCS-consistent below T_c (hightemp.py)
    sigma_exponent: object = None  # None: constant normal conductivity; s: sigma ~ theta_e^(-s) (hightemp.py)
    normal_above: object = None    # None: off; theta_v: psi = 0 where theta_e > theta_v (normal metal)


def twotemp_coupling(jax_ops, params: TwoTempParameters, n_steps: int, dt: float, *, theta_e0=None,
                     theta_ph0=None, sources_e=(), sources_ph=(), sites=None, contact_mask=None,
                     t0: float = 0.0, tol: float = 1e-12, laplacian_data=None, laplacian_data_ph=None,
                     extra_load_e=None, extra_load_ph=None, eps_bcs: float = 0.0,
                     sigma_exponent=None, normal_above=None) -> TwoTempCoupling:
    """Build the TwoTempCoupling for `run_tdgl_scan(..., thermal=...)`.

    sources_e / sources_ph: GaussianHotspot loads into the electrons (direct
    deposits) / phonons (e.g. substrate phonons); extra_load_*: schedules
    (n_steps, N) over the same window. laplacian_data(_ph): design-weighted
    heat Laplacians (tdgl.thermal.thermal_laplacian_data); default uniform.
    """
    from .coupling import load_schedule
    n = jax_ops.areas.shape[0]

    def loads(sources, extra):
        q = None
        if sources:
            assert sites is not None, "hotspot sources need the mesh sites"
            q = load_schedule(sources, jnp.asarray(sites), jax_ops.areas, n_steps, dt, t0)
        if extra is not None:
            q = jnp.asarray(extra) if q is None else q + jnp.asarray(extra)
        return q

    lap = jax_ops._mu_lap_Ax if laplacian_data is None else laplacian_data
    return TwoTempCoupling(
        theta_e0=jnp.ones(n) if theta_e0 is None else jnp.asarray(theta_e0),
        theta_ph0=jnp.ones(n) if theta_ph0 is None else jnp.asarray(theta_ph0),
        params=params,
        contact_mask=jnp.zeros(n) if contact_mask is None else jnp.asarray(contact_mask, dtype=float),
        load_e=loads(sources_e, extra_load_e),
        load_ph=loads(sources_ph, extra_load_ph),
        lap_Ax=lap,
        lap_Ax_ph=lap if laplacian_data_ph is None else laplacian_data_ph,
        grad_data=jax_ops.mu_gradient_bcoo.data,
        edge_measure=jax_ops.edge_lengths * jax_ops.dual_edge_lengths,
        edges1=jax_ops.edges1,
        tol=tol,
        eps_bcs=float(eps_bcs),
        sigma_exponent=None if sigma_exponent is None else float(sigma_exponent),
        normal_above=None if normal_above is None else float(normal_above),
    )


def twotemp_energy(th_e, th_ph, areas, p: TwoTempParameters):
    """Excess thermal energy (enthalpy) sum_i a_i [int_1^th_e C_e + int_1^th_ph C_ph]."""
    from .hightemp import electron_enthalpy

    def enth(C0, nexp, th):
        return C0 * (th ** (nexp + 1) - 1.0) / (nexp + 1)
    return jnp.sum(areas * (electron_enthalpy(p.C_e0, p.n_e, th_e, p.ce_gap, p.theta_c)
                            + enth(p.C_ph0, p.n_ph, th_ph)))


def run_twotemp(th_e0, th_ph0, jax_ops, p: TwoTempParameters, dt: float, n_steps: int, *, sites=None,
                sources_e: Sequence[GaussianHotspot] = (), sources_ph: Sequence[GaussianHotspot] = (),
                load_e=None, load_ph=None, contact_mask=None, laplacian=None, tol=1e-12, maxiter=2000):
    """Heat-only two-temperature run (no TDGL) with lax.scan. Loads: Gaussian
    sources and/or schedules (n_steps, N) for each subsystem. Returns
    (th_e, th_ph) and per-step diagnostics: energy, max th_e, max th_ph,
    injected and escaped energy."""
    L = jax_ops.mu_laplacian_bcoo if laplacian is None else laplacian
    L_diag = laplacian_diagonal(L)
    areas = jax_ops.areas
    N = areas.shape[0]
    mask = 0.0 if contact_mask is None else contact_mask
    prof_e = [s.spatial(sites, areas) for s in sources_e]
    prof_ph = [s.spatial(sites, areas) for s in sources_ph]
    ext_e = jnp.zeros((n_steps, N)) if load_e is None else jnp.asarray(load_e)
    ext_ph = jnp.zeros((n_steps, N)) if load_ph is None else jnp.asarray(load_ph)

    def step(carry, xs):
        th_e, th_ph = carry
        k, le, lp = xs
        t_next = (k + 1) * dt
        qe = sum((s.energy * s.temporal(t_next) * g for s, g in zip(sources_e, prof_e)), jnp.zeros(N)) + le
        qp = sum((s.energy * s.temporal(t_next) * g for s, g in zip(sources_ph, prof_ph)), jnp.zeros(N)) + lp
        C_ph = p.C_ph0 * th_ph**p.n_ph
        ne, nph = twotemp_step_arrays(th_e, th_ph, dt, areas, L, L_diag, p, mask, 0.0, qe, qp, tol, maxiter)
        diag = dict(energy=twotemp_energy(ne, nph, areas, p), max_theta_e=jnp.max(ne),
                    max_theta_ph=jnp.max(nph), injected=dt * jnp.sum(areas * (qe + qp)),
                    escaped=dt * jnp.sum(areas * (C_ph / p.escape_time * (nph - 1.0)
                                                  + p.contact_sink * mask * (ne - 1.0))))
        return (ne, nph), diag

    (th_e, th_ph), hist = jax.lax.scan(step, (th_e0, th_ph0), (jnp.arange(n_steps), ext_e, ext_ph))
    return th_e, th_ph, hist
