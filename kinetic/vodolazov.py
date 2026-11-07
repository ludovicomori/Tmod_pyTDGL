"""
vodolazov.py — Vodolazov's modified TDGL, valid at all temperatures (Phys. Rev. Appl. 7, 034014 (2017), Eq. 36)
================================================================================================================
pyTDGL's equation, u (d/dt + i mu) psi = (eps - |psi|^2) psi + lap psi (gamma = 0), has Ginzburg-Landau
coefficients: right near T_c, and in this repository capped at eps <= 1 (T_b >= T_c / 2). Vodolazov modifies
the coefficients of the gradient and nonlinear terms so that the uniform gap follows the BCS-like
interpolation |Delta(T)| = Delta_0 tanh(1.74 sqrt(T_c/T - 1)) at every T, replaces the GL supercurrent by the
dirty-limit (Usadel) one, and adds a term that makes the stationary state conserve that current. In
pyTDGL's units (lengths xi = sqrt(pi hbar D / 8 k_B T_c), the dirty-limit xi(0); time tau_0; potentials V_0;
the same u) and with psi = Delta / (1.74 Delta_0), t = T_e / T_c per site:

    u (d/dt + i mu) psi = zeta(t) lap psi + (a(t) - b(t) |psi|^2) psi + i (div J_Us - zeta Im(psi* lap psi)) psi / |psi|^2
    zeta = sqrt(2 / (1 + t)),   a = 1 - t,   b = t (x / tanh x)^2,  x = 1.74 sqrt(1/t - 1)   (b = t for t >= 1)
    J_Us = g J_GL per edge,      g = tanh(1.5312 |psi| / t) / (1.5312 |psi|)    (-> 1/t for |psi| -> 0)
    lap mu = div J_Us   (normal current -grad mu, total current conserved; pyTDGL's Poisson step)

  * zeta, a, b, g -> 1, 1 - t (= eps), 1, 1 at T_c: pyTDGL is the T -> T_c limit (exactly so with the
    correction switched off and the coefficients set to the GL ones: tested against pyTDGL to round-off);
  * the uniform equilibrium is |psi|^2 = a / b = tanh(x)^2 / 1.74^2, i.e. |Delta| = Delta_0 tanh(x): his Eq. 28;
  * zeta: his xi_mod^2 = sqrt(2) pi hbar D / (8 k_B T_c sqrt(1 + T_e/T_c)) in units of xi^2;
  * b: his |Delta|^2 / Delta_mod^2, Delta_mod^2 = (Delta_0 tanh x)^2 / (1 - t), with psi's normalization;
  * g: his Eq. 33 over Eq. 34, j_Us / j_GL = 2 k_B T_c tanh(|Delta| / 2 k_B T_e) / |Delta|, |Delta| = 3.0624 k_B T_c |psi|;
  * the last term: the phase equation's source becomes div J_Us (its stationary state conserves the Usadel
    current, the role of his i (div j_Us - div j_GL) term), regularized by max(|psi|^2, delta) in vortex cores.
The time scale stays pyTDGL's (u = 5.79, Kramer-Watts-Tobin); Vodolazov's prefactor pi hbar / (8 k_B T_c) would
set a different absolute time unit, and his charge-imbalance terms are neglected as in his paper.

Time stepping: pyTDGL's scheme at gamma = 0, which is explicit, psi' = e^(-i mu dt) (psi + dt/u RHS), then the
Poisson solve for mu with the Usadel current. Nothing in tdgl/ is modified; the operators are pyTDGL's (with
insulator weights, if operator_data is given).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.sparse import BCOO

X = 1.74
C_US = 1.74 * 1.76 / 2.0          # 1.5312: |Delta| / (2 k_B T_c) per unit |psi|


def coefficients(t):
    """(zeta, a, b) per site for t = T_e / T_c."""
    t = jnp.maximum(t, 1e-6)
    x = X * jnp.sqrt(jnp.maximum(1.0 / t - 1.0, 0.0))
    xt = jnp.where(x > 1e-6, x / jnp.tanh(jnp.maximum(x, 1e-6)), 1.0)
    zeta = jnp.sqrt(2.0 / (1.0 + t))
    return zeta, 1.0 - t, jnp.where(t < 1.0, t * xt**2, t)


def equilibrium_abs_psi(t):
    """Uniform equilibrium |psi| = tanh(1.74 sqrt(1/t - 1)) / 1.74 (0 above T_c)."""
    t = jnp.maximum(jnp.asarray(t, float), 1e-6)
    return jnp.where(t < 1.0, jnp.tanh(X * jnp.sqrt(jnp.maximum(1.0 / t - 1.0, 0.0))) / X, 0.0)


def usadel_factor(abs_psi, t):
    """g = J_Us / J_GL = tanh(1.5312 |psi| / t) / (1.5312 |psi|)."""
    y = C_US * abs_psi
    return jnp.where(y > 1e-8, jnp.tanh(y / t) / jnp.maximum(y, 1e-8), 1.0 / t)


class VodolazovOps:
    """pyTDGL's operators (JaxOperators, optionally reweighted operator_data) for the modified step."""

    def __init__(self, jax_ops, operator_data=None):
        o = jax_ops
        d = o.operator_data() if operator_data is None else operator_data
        self.psi_lap = BCOO((d.psi_lap_data, o.psi_laplacian_bcoo.indices), shape=o._lap_shape)
        self.psi_grad = BCOO((d.psi_grad_data, o.psi_gradient_bcoo.indices), shape=o._grad_shape)
        self.div = o.divergence_bcoo
        self.mu_bdry = o.mu_boundary_lap_bcoo
        self.Ai, self.Aj, self.Ax = o._mu_lap_Ai, o._mu_lap_Aj, d.mu_lap_Ax
        self.mu_lap = BCOO((d.mu_lap_Ax, jnp.stack([o._mu_lap_Ai, o._mu_lap_Aj], axis=1)), shape=o._mu_lap_shape)
        self.areas = o.areas
        self.e0, self.e1 = o.edges0, o.edges1
        self.pin = o.mu_pin

    def j_gl(self, psi):
        return (psi.conjugate()[self.e0] * (self.psi_grad @ psi)).imag

    def j_usadel(self, psi, t):
        ap = jnp.abs(psi)
        return self.j_gl(psi) * usadel_factor(0.5 * (ap[self.e0] + ap[self.e1]), 0.5 * (t[self.e0] + t[self.e1]))


def _solve_mu(ops: VodolazovOps, rhs, mu, backend, tol, atol, maxiter):
    from tdgl.solver import jax_solver as JS
    if backend == "klujax":
        return JS._klujax_solve_gauge_fixed(ops.Ai, ops.Aj, ops.Ax, rhs, ops.pin)
    return JS._mu_poisson_solve_cg(ops.mu_lap, ops.areas, rhs, x0=mu, tol=tol, atol=atol, maxiter=maxiter)


def step(ops: VodolazovOps, psi, mu, t, mub, u, dt, *, correction=True, gl_limit=False, usadel=True,
         delta_reg=1e-4, backend="cg", tol=1e-10, atol=1e-12, maxiter=2000):
    """One step of the modified TDGL. t: T_e / T_c per site. usadel: the Usadel current (False: GL's).
    gl_limit (tests): zeta = b = 1 with a = 1 - t, i.e. pyTDGL's equation with eps = 1 - t."""
    zeta, a, b = coefficients(t)
    if gl_limit:
        zeta, b = jnp.ones_like(t), jnp.ones_like(t)
    L = ops.psi_lap @ psi
    abs2 = jnp.abs(psi) ** 2
    rhs = zeta * L + (a - b * abs2) * psi
    if correction:
        J = ops.j_usadel(psi, t) if usadel else ops.j_gl(psi)
        src = ops.div @ J - zeta * (psi.conjugate() * L).imag
        rhs = rhs + 1j * src * psi / jnp.maximum(abs2, delta_reg)
    new = jnp.exp(-1j * mu * dt) * (psi + (dt / u) * rhs)
    J_new = ops.j_usadel(new, t) if usadel else ops.j_gl(new)
    mu_new = _solve_mu(ops, ops.div @ J_new - ops.mu_bdry @ mub, mu, backend, tol, atol, maxiter)
    return new, mu_new


def run(ops: VodolazovOps, psi, mu, t, mub, u, dt, n_steps, **kw):
    """n_steps of `step` with fixed t (T_e / T_c per site) and bias mub, as a jitted lax.scan.
    Returns (psi, mu, mean |psi| per step)."""
    return _run(ops, psi, mu, jnp.asarray(t, float), jnp.asarray(mub), float(u), float(dt), int(n_steps),
                tuple(sorted(kw.items())))


@partial(jax.jit, static_argnums=(0, 5, 6, 7, 8))
def _run(ops, psi, mu, t, mub, u, dt, n_steps, kw):
    kw = dict(kw)

    def body(c, _):
        p, m = step(ops, c[0], c[1], t, mub, u, dt, **kw)
        return (p, m), jnp.abs(p).mean()
    (psi, mu), hist = jax.lax.scan(body, (psi, mu), None, length=n_steps)
    return psi, mu, hist


def depairing_current(t, n=4001):
    """Depairing current density of the modified model (J_0 units) at t = T / T_c: the maximum over the phase
    gradient q of the uniform state's J_Us = g |psi|^2 q, |psi|^2 = (a - zeta q^2) / b. GL limit (t -> 1):
    (2 / (3 sqrt 3)) (1 - t)^(3/2)."""
    zeta, a, b = (float(v) for v in coefficients(jnp.asarray(t)))
    if a <= 0:
        return 0.0
    q = np.linspace(0, np.sqrt(a / zeta), n)
    p2 = np.maximum((a - zeta * q**2) / b, 0.0)
    g = np.asarray(usadel_factor(jnp.sqrt(jnp.asarray(p2)), t))
    return float(np.max(g * p2 * q))


def superfluid_density_t0():
    """g |psi|^2 of the uniform state at T -> 0 (about 0.3754): the modified model's superfluid density at zero
    temperature, in the units where pyTDGL's |psi| = 1. pyTDGL's current unit J_0 is built from the London depth;
    if that is the physical lambda(0) of the film, it belongs to n_s = 0.3754 here, not to |psi| = 1. Physical
    currents of the modified model are therefore its J_0-unit currents divided by this number (see
    physical_current_factor); its depairing current then agrees with Kupriyanov-Lukichev within a few per cent."""
    t = 1e-3
    p = float(equilibrium_abs_psi(t))
    return float(usadel_factor(jnp.asarray(p), t)) * p * p


def physical_current_factor():
    """Multiply a modified-TDGL current in pyTDGL J_0 units (lambda = the physical lambda(0)) by this to get the
    physical current in the same J_0 units: 1 / superfluid_density_t0()."""
    return 1.0 / superfluid_density_t0()


def depairing_ratio(t, eps_gl=1.0):
    """The modified model's depairing current over pyTDGL's GL one at epsilon = eps_gl (the bias scale factor
    that puts both models at the same fraction of their own depairing current)."""
    return depairing_current(t) / (2 / (3 * np.sqrt(3)) * eps_gl**1.5)


def t_from_gap(gap_ratio, t_b):
    """The effective t whose interpolated gap equals gap_ratio x the bath's: Delta_0 tanh(x(t)) =
    gap_ratio Delta(t_b) -> x = artanh(gap_ratio tanh(x_b)), t = 1 / (1 + (x / 1.74)^2); gap_ratio = 0 -> t = 1.
    This lets the kinetic gap Delta[f] drive the modified TDGL without the eps <= 1 cap."""
    xb = X * np.sqrt(max(1.0 / t_b - 1.0, 0.0))
    r = jnp.clip(jnp.asarray(gap_ratio, float) * np.tanh(xb), 0.0, 1.0 - 1e-15)
    x = jnp.arctanh(r)
    return 1.0 / (1.0 + (x / X) ** 2)
