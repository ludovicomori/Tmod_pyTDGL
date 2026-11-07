"""
vodolazov_heat.py — Vodolazov's two-temperature model of the hot spot (PR Applied 7, 034014, Eqs. 30-32)
========================================================================================================
An optional heat model for the coupled runs (kinetic.coupled.run_coupled), with the same step interface as
the kinetic stepper (kinetic.spatial.make_stepper) and on the same mesh and units (KineticMesh: energies in the
kinetic model's E_0 normalization, a normal electron gas holds pi^2 T^2 / 12; temperatures in T_c; model time in
TDGL tau_0, collisions in Kaplan tau_0 via time_scale). Per site:

  electrons (wire sites):  u_e = pi^2 T_e^2 / 12 - E_s(T_e, |Delta|)        (his Eq. 25, 26: the condensation
                           energy E_s depends on T_e and on the gap TDGL has, |Delta| = 3.0624 |psi| k_B T_c
                           in the modified TDGL's normalization, kinetic.vodolazov)
  phonons (all sites):     u_ph = c_ph beta pi^4 T_ph^4 / 15                (Debye; beta = 1 / gamma)
  exchange:                P = 12 zeta(5) (T_e^5 - T_ph^5) per Kaplan tau_0 (the normal-state power of the
                           kinetic model's collision integrals; his Eq. 30 with his tau_0 = 2 Kaplan tau_0)
  conduction:              electrons k_s grad T_e with k_s = D_e (pi^2 T_e / 6) f_s(T_e, |Delta|),
                           f_s = 1 - (6 / pi^2) T^-3 int_0^Delta e^2 e^(e/T) / (e^(e/T) + 1)^2 de   (his Eq. 32);
                           phonons D_ph C_ph grad T_ph (as the kinetic model)
  escape:                  u_ph -> u_ph(T_b) with tau_esc (his Eq. 31)
  loads:                   Joule power and electron-channel deposits on the wire electrons; deposits on oxide sites
                           into the phonons (as the kinetic model's thermal spectrum)
  contacts:                T_e = T_b on the contact wire sites (the kinetic model's contact rule)

u_e and u_ph are the conserved variables (explicit conservative updates with sub-steps sized by the fastest
rate); T_e follows from u_e at the current |Delta| by Newton. A drop of |Delta| at fixed u_e lowers E_s and so
T_e: the latent heat of the condensate, which the plain 2T model has not got.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import spatial as SP
from .zerod import DELTA0                # pi e^-gamma_E, the BCS gap at T = 0 in k_B T_c

ZETA5 = 1.0369277551433699
GAP_PER_PSI = 1.74 * 1.76            # |Delta| / (k_B T_c) per unit |psi| (modified TDGL normalization)
_X, _W = np.polynomial.legendre.leggauss(48)
GL_X, GL_W = jnp.asarray(0.5 * (_X + 1)), jnp.asarray(0.5 * _W)        # on [0, 1]


class V2TState(NamedTuple):
    Te: jnp.ndarray          # (Nw,) electron temperature on the wire, T_c
    u_e: jnp.ndarray         # (Nw,) electron energy density (kinetic units)
    Tph: jnp.ndarray         # (N,) phonon temperature, T_c
    u_ph: jnp.ndarray        # (N,) phonon energy density
    t: float
    delta: jnp.ndarray       # (Nw,) the gap the energies were evaluated at, k_B T_c


def _fermi(e, T):
    return jax.nn.sigmoid(-e / T)


def condensation_energy(T, d):
    """E_s(T, |Delta|) of his Eq. 26 (energies in k_B T_c, E_0 units): int_0^d e n de - int_d^inf e (N1 - 1) n de
    + (d / 2)^2 (1/2 + ln(Delta_0 / d)); with e = d cosh u the second integrand is d^2 cosh u (cosh u - sinh u) n."""
    T = jnp.maximum(T, 1e-3)
    ds = jnp.maximum(d, 1e-12)
    e1 = ds * GL_X
    I1 = ds * jnp.sum(GL_W * e1 * _fermi(e1, T))
    U = jnp.arccosh(jnp.maximum(60.0 * T / ds, 1.0) + 1.0)
    u = U * GL_X
    I2 = U * jnp.sum(GL_W * ds**2 * jnp.cosh(u) * (jnp.cosh(u) - jnp.sinh(u)) * _fermi(ds * jnp.cosh(u), T))
    out = I1 - I2 + (ds / 2) ** 2 * (0.5 + jnp.log(DELTA0 / ds))
    return jnp.where(d > 1e-9, out, 0.0)


def ks_factor(T, d):
    """f_s = k_s / k_n (his Eq. 32)."""
    T = jnp.maximum(T, 1e-3)
    e = jnp.maximum(d, 0.0) * GL_X
    x = e / T
    integrand = e**2 * jnp.exp(-x) / (1 + jnp.exp(-x)) ** 2              # e^2 e^x / (e^x + 1)^2, overflow-safe
    I = jnp.maximum(d, 0.0) * jnp.sum(GL_W * integrand)
    return jnp.clip(1.0 - 6.0 / (np.pi**2 * T**3) * I, 0.0, 1.0)


_Es = jax.vmap(condensation_energy)
_fs = jax.vmap(ks_factor)


def electron_energy(T, d):
    return np.pi**2 * T**2 / 12 - _Es(T, d)


def _invert_Te(u, d, T0, iters=30):
    """T_e with electron_energy(T_e, d) = u, by Newton from T0 (C_e = dU/dT > 0)."""
    def body(_, T):
        f = electron_energy(T, d) - u
        dfdT = jax.vmap(jax.grad(lambda t, dd: np.pi**2 * t**2 / 12 - condensation_energy(t, dd)))(T, d)
        return jnp.clip(T - f / jnp.maximum(dfdT, 1e-6), 1e-3, 100.0)
    return jax.lax.fori_loop(0, iters, body, T0)


def _uph(m: SP.KineticMesh, T):
    return m.c_ph * m.g.beta * np.pi**4 * T**4 / 15


def gap_from_psi(abs_psi_w):
    return GAP_PER_PSI * abs_psi_w


def equilibrium(m: SP.KineticMesh, delta_w) -> V2TState:
    Tb = m.p.T_b
    nw, N = m.wire_idx.shape[0], m.areas.shape[0]
    Te = jnp.full(nw, Tb)
    return V2TState(Te, electron_energy(Te, delta_w), jnp.full(N, Tb), _uph(m, jnp.full(N, Tb)), 0.0, delta_w)


def energies(m: SP.KineticMesh, s: V2TState):
    """(electron, phonon) energy, area-weighted (kinetic units x xi^2), as kinetic.spatial.energies."""
    a = m.areas
    return float(jnp.sum(a[m.wire_idx] * s.u_e)), float(jnp.sum(a * s.u_ph))


def make_stepper(m: SP.KineticMesh, contacts=True, escape=True, max_sub=4000):
    """Returns step(state, dt, q=None, P_w=None, delta_w=None, **ignored) -> state (dt in TDGL tau_0).
    delta_w: the gap TDGL has at the wire sites (k_B T_c); changing it moves energy between E_s and the
    thermal electrons at fixed u_e (T_e is re-solved)."""
    nw, N = m.wire_idx.shape[0], m.areas.shape[0]
    a_w = m.areas[m.wire_idx]
    s_k = m.time_scale                          # Kaplan tau_0 per TDGL tau_0
    Tb = m.p.T_b
    oxide = jnp.ones(N, bool).at[m.wire_idx].set(False)
    rw, cw, Lw = m.ew_rows, m.ew_cols, m.ew_data
    rp, cp, Lp = m.ep_rows, m.ep_cols, m.ep_data
    tau_esc = float(m.tau_esc)

    def rates(Te, Tph, d):
        fs = _fs(Te, d)
        k = m.D_e * (np.pi**2 * Te / 6) * fs                               # electron conductivity per site
        kij = 0.5 * (k[rw] + k[cw])
        div_e = jax.ops.segment_sum(kij * Lw * (Te[cw] - Te[rw]), rw, num_segments=nw)
        kph = m.D_ph * m.c_ph * m.g.beta * 4 * np.pi**4 * Tph**3 / 15     # phonon conductivity D C_ph
        kpij = 0.5 * (kph[rp] + kph[cp])
        div_p = jax.ops.segment_sum(kpij * Lp * (Tph[cp] - Tph[rp]), rp, num_segments=N)
        Tphw = Tph[m.wire_idx]
        P = s_k * 12 * ZETA5 * (Te**5 - Tphw**5)                          # e -> ph, per TDGL tau_0
        due = div_e - P
        duph = div_p.at[m.wire_idx].add(P)
        if escape and np.isfinite(tau_esc):
            duph = duph - (_uph(m, Tph) - _uph(m, jnp.full(N, Tb))) / tau_esc
        # fastest rates (for sub-steps): conduction, exchange, escape
        Ce = jnp.maximum(np.pi**2 * Te / 6, 1e-6)
        r_ex = s_k * 60 * ZETA5 * jnp.maximum(Te, Tphw) ** 4 / jnp.minimum(Ce, m.g.beta * 4 * np.pi**4 * Tphw**3 / 15)
        r_c = jnp.max(k / Ce) * jnp.max(jnp.abs(Lw)) * 4
        return due, duph, jnp.maximum(jnp.max(r_ex), r_c)

    @jax.jit
    def advance(s: V2TState, dt, q, P_w, d):
        # the gap moved since the last step: re-solve T_e at fixed u_e (latent heat of the condensate)
        Te = _invert_Te(s.u_e, d, s.Te)
        u_e, u_ph, Tph = s.u_e, s.u_ph, s.Tph
        # deposits: electron channel on the wire, phonons on the oxide
        u_e = u_e + q[m.wire_idx] + P_w * dt
        u_ph = u_ph + jnp.where(oxide, q, 0.0)                 # u_ph already carries the c_ph weight
        Te = _invert_Te(u_e, d, Te)
        Tph = jnp.maximum((u_ph / (m.c_ph * m.g.beta * np.pi**4 / 15)) ** 0.25, 1e-3)

        # explicit conservative sub-steps, re-sized from the fastest rate as the temperatures change
        def cond(c):
            return (c[0] < dt * (1 - 1e-12)) & (c[5] < max_sub)

        def body(c):
            t, u_e, u_ph, Te, Tph, k = c
            due, duph, r = rates(Te, Tph, d)
            h = jnp.minimum(0.25 / r, dt - t)
            u_e2, u_ph2 = u_e + h * due, u_ph + h * duph
            Te2 = _invert_Te(u_e2, d, Te, iters=6)
            Tph2 = jnp.maximum((u_ph2 / (m.c_ph * m.g.beta * np.pi**4 / 15)) ** 0.25, 1e-3)
            return t + h, u_e2, u_ph2, Te2, Tph2, k + 1
        _, u_e, u_ph, Te, Tph, n = jax.lax.while_loop(cond, body, (0.0, u_e, u_ph, Te, Tph, 0))
        if contacts:
            Te = jnp.where(m.contact_w, Tb, Te)
            u_e = jnp.where(m.contact_w, electron_energy(jnp.full(nw, Tb), d), u_e)
        return V2TState(Te, u_e, Tph, u_ph, s.t + dt, d), n

    def step(s: V2TState, dt, q=None, P_w=None, delta_w=None, **ignored):
        d = s.delta if delta_w is None else jnp.asarray(delta_w)
        qq = jnp.zeros(N) if q is None else jnp.asarray(q)
        pw = jnp.zeros(nw) if P_w is None else jnp.asarray(P_w)
        out, n = advance(s, dt, qq, pw, d)
        step.last_substeps = int(n)
        return out
    step.wants_delta = True
    return step
