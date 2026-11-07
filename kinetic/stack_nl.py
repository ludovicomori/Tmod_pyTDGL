"""
stack_nl.py — the 3D stack with temperature-dependent heat capacity and conductivity (nonlinear)
=================================================================================================
tdgl.thermal.substrate solves the stack with constant C and kappa per layer: right for small excursions,
wrong for a particle track in a sub-kelvin glass. There c(T) = a1 T + a3 T^3 is ~4 J/(m^3 K) at 0.8 K, and
a few eV in a nm-wide column read, at that constant c, as 1e5-1e7 K. With the T^3 term the same energy
gives tens of K (u ~ a3 T^4 / 4). This module keeps the prism geometry of tdgl.thermal.substrate (Prism,
graded layers, track_power) and replaces the step:

  per cell, at temperature T = theta T_b:   c(T) = a1 T + a3 T^3,   E(T) = a1 T^2/2 + a3 T^4/4,
                                            1/kappa(T) = inv_kb2 / T^2 + 1 / (c(T) vl3)
  backward Euler in energy:   [E(T') - E(T)] V / dt = div(kappa grad T') + P
  solved by Newton with the tangent c(T') (exact energy at convergence), started from the exact per-cell
  storage-only solution (E is quadratic in T^2); kappa lagged at the mean of the old and current iterate.
  Each Newton iterate is one CG solve with the column-exact (tridiagonal) preconditioner of the linear
  solver. (A Picard iteration on the secant heat capacity oscillates for c ~ T^3 and is not used.)

Units: the film's (lengths xi, time tau_0, energy c_f T_b xi^2 d with c_f the film's c at T_b): a cell of
area a and height dz holds (E(T) - E(T_b)) / (c_f T_b) * dz / delta * a.
The top boundary: film-stack conductance h_K per film area (constant) in series with the half top cell;
the far boundary: a cold plate at T_b through the half bottom cell (a vacuum cap layer makes it adiabatic).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import cg


class NLStack(NamedTuple):
    prism: object            # tdgl.thermal.substrate.Prism
    a1: jnp.ndarray          # (Nz,) J/(m^3 K^2)
    a3: jnp.ndarray          # (Nz,) J/(m^3 K^4)
    inv_kb2: jnp.ndarray     # (Nz,) (m K^3)/W
    vl3: jnp.ndarray         # (Nz,) m^2/s
    T_b: float               # K
    c_f: float               # film c at T_b, J/(m^3 K)
    kscale: float            # tau_0 / (c_f xi^2): W/(m K) -> film units
    delta: float             # d / xi
    h_K: float               # film units, per film area
    theta_bottom: float = 1.0


def from_stack(mat, stack: dict, prism, h_K) -> NLStack:
    """An NLStack for kinetic.stack.build_stack output and a kinetic.materials film."""
    T = mat.T_b
    return NLStack(prism, jnp.asarray(stack["a1"]), jnp.asarray(stack["a3"]), jnp.asarray(stack["inv_kb2"]),
                   jnp.asarray(stack["vl3"]), float(T), float(mat.c_film(T)),
                   float(mat.tau0_ps * 1e-12 / (mat.c_film(T) * (mat.xi_nm * 1e-9) ** 2)),
                   float(mat.d_nm / mat.xi_nm), float(h_K))


def _c(st: NLStack, T):                       # (Nz, N) J/(m^3 K)
    return st.a1[:, None] * T + st.a3[:, None] * T**3


def _E(st: NLStack, T):                       # (Nz, N) J/m^3
    return st.a1[:, None] * T**2 / 2 + st.a3[:, None] * T**4 / 4


def _kappa(st: NLStack, T):                   # (Nz, N) film units
    c = _c(st, T)
    inv = st.inv_kb2[:, None] / T**2 + 1.0 / jnp.maximum(c * st.vl3[:, None], 1e-300)
    return st.kscale / inv


def energy(st: NLStack, theta):
    """Excess energy (film units) of the stack at theta (Nz, N)."""
    pr = st.prism
    T = st.T_b * theta
    vol = (pr.dz / st.delta)[:, None] * pr.areas[None, :]
    return jnp.sum((_E(st, T) - _E(st, jnp.full_like(T, st.T_b))) / (st.c_f * st.T_b) * vol)


def g_top(st: NLStack, theta):
    """Film-stack conductance per film area at each site (N,): h_K in series with the half top cell."""
    k0 = _kappa(st, st.T_b * theta)[0]
    return 1.0 / (1.0 / st.h_K + st.delta * st.prism.dz[0] / (2.0 * k0))


def bottom_power(st: NLStack, theta):
    pr = st.prism
    kb = _kappa(st, st.T_b * theta)[-1]
    gb = 1.0 / (st.delta * pr.dz[-1] / (2.0 * kb))
    return gb * pr.areas * (theta[-1] - st.theta_bottom)


def _operators(st: NLStack, kap, dt, M):
    """A x = M/dt x + K(kap) x + boundary x, and its column-exact preconditioner."""
    pr = st.prism
    nz, n = pr.dz.shape[0], pr.areas.shape[0]
    i, j = pr.edges[:, 0], pr.edges[:, 1]
    k_lat = 0.5 * (kap[:, i] + kap[:, j]) * (pr.dz / st.delta)[:, None] * pr.w[None, :]       # (Nz, E)
    half = (pr.dz[:, None] / (2.0 * kap))                                                    # (Nz, N)
    g_mid = 1.0 / (st.delta * (half[:-1] + half[1:])) * pr.areas[None, :]                   # (Nz-1, N)
    g_bot = 1.0 / (st.delta * half[-1]) * pr.areas
    gt = 1.0 / (1.0 / st.h_K + st.delta * half[0]) * pr.areas
    bd = jnp.zeros((nz, n)).at[-1].add(g_bot).at[0].add(gt)

    def A(x):
        fl = k_lat * (x[:, i] - x[:, j])
        lat = jnp.zeros_like(x).at[:, i].add(fl).at[:, j].add(-fl)
        vf = g_mid * (x[:-1] - x[1:])
        vert = jnp.zeros_like(x).at[:-1].add(vf).at[1:].add(-vf)
        return M / dt * x + lat + vert + bd * x

    lat_diag = jnp.zeros((nz, n)).at[:, i].add(k_lat).at[:, j].add(k_lat)
    diag = M / dt + lat_diag + bd + jnp.concatenate([g_mid, jnp.zeros((1, n))]) \
        + jnp.concatenate([jnp.zeros((1, n)), g_mid])
    dl = jnp.concatenate([jnp.zeros((1, n)), -g_mid]).T
    du = jnp.concatenate([-g_mid, jnp.zeros((1, n))]).T
    d = diag.T

    def P(r):
        return jax.lax.linalg.tridiagonal_solve(dl, d, du, r.T[:, :, None])[:, :, 0].T
    return A, P, g_bot, gt


def _storage_only(st: NLStack, T0, de):
    """Per cell, the T with E(T) = E(T0) + de (no conduction): E is quadratic in T^2, so exactly
    T^2 = (-a1/2 + sqrt(a1^2/4 + a3 target)) / (a3/2)  (or 2 target / a1 when a3 = 0)."""
    a1, a3 = st.a1[:, None], st.a3[:, None]
    target = _E(st, T0) + de
    q = jnp.where(a3 > 0, (-a1 / 2 + jnp.sqrt(a1**2 / 4 + a3 * target)) / jnp.where(a3 > 0, a3 / 2, 1.0),
                  2 * target / jnp.where(a1 > 0, a1, 1.0))
    return jnp.sqrt(jnp.maximum(q, 0.0))


def step(st: NLStack, theta, dt, power, theta_film=None, newton=40, rtol=1e-13, tol=1e-13, maxiter=2000):
    """One backward-Euler step of the nonlinear stack, in energy form:
        R(x) = (E(T_b x) - E(T_b theta)) / (c_f T_b) vol / dt + K(kappa) x + boundary(x) - power - sources = 0,
    solved by Newton with the tangent heat capacity (kappa at the current iterate, not differentiated),
    started from the exact per-cell storage-only solution (_storage_only), so that only the conduction is
    left for Newton. At convergence the energy balance is exact. power: (Nz, N) heat input (film units /
    time); theta_film: film temperature per site at the top (None: adiabatic top apart from `power`, the way
    the kinetic film hands its released energy over). Returns theta' (Nz, N)."""
    pr = st.prism
    vol = (pr.dz / st.delta)[:, None] * pr.areas[None, :]
    T0 = st.T_b * theta
    E0 = _E(st, T0)
    x0 = _storage_only(st, T0, power * dt * st.c_f * st.T_b / vol) / st.T_b

    def newton_update(x):
        T1 = st.T_b * x
        M = _c(st, T1) / st.c_f * vol                                 # tangent, film units per unit theta
        kap = _kappa(st, T1)                                          # fully implicit: kappa(T')
        A, Pc, g_bot, gt = _operators(st, kap, dt, M)
        top = gt if theta_film is not None else jnp.zeros_like(gt)

        def J(z):                                                     # A has the top conductance; drop it if
            return A(z) - jnp.zeros_like(z).at[0].add((gt - top) * z[0])     # the top is adiabatic
        Kx = J(x) - M / dt * x                                        # conduction + boundary part at x
        R = (_E(st, T1) - E0) / (st.c_f * st.T_b) * vol / dt + Kx - power   # the exact stored energy
        R = R.at[-1].add(-g_bot * st.theta_bottom)
        if theta_film is not None:
            R = R.at[0].add(-gt * theta_film)
        d, _ = cg(J, R, tol=tol, atol=1e-15, maxiter=maxiter, M=Pc)
        return jnp.maximum(x - d, 1e-6), jnp.max(jnp.abs(d)) / jnp.max(jnp.abs(x))

    def cond(c):
        k, _, rel = c
        return (k < newton) & (rel > rtol)

    def body(c):
        k, x, _ = c
        x, rel = newton_update(x)
        return k + 1, x, rel
    _, x, _ = jax.lax.while_loop(cond, body, (0, x0, jnp.inf))
    return x
