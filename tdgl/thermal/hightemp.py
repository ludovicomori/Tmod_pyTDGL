"""
hightemp.py — options for temperatures far from the GL regime
=============================================================
The model's temperature dependence is minimal: epsilon(theta) = (1 +
epsilon_0)/theta - 1 (linear in 1/T, the GL form) and constant transport
coefficients. Two opt-in extensions (both default off, so existing runs are
unchanged bit for bit):

1. BCS-consistent epsilon below T_c (`eps_bcs` weight in [0, 1] on the
   thermal coupling). In GL the equilibrium |psi|^2 equals epsilon; with
   psi proportional to the gap,

       epsilon_BCS(theta) = epsilon_0 [Delta(T) / Delta(T_b)]^2      (T < T_c)
       epsilon_BCS(theta) = (1 + epsilon_0)/theta - 1                 (T >= T_c, the GL normal side)

   with the standard interpolation Delta(T)/Delta(0) = tanh(1.74 sqrt(T_c/T - 1)).
   Both branches vanish at T_c, so epsilon is continuous. The superconductor
   then stays strong until close to T_c (BCS), instead of weakening linearly
   in 1/T from the bath (GL). eps = (1 - w) eps_GL + w eps_BCS.

2. Temperature-dependent electronic conductivity in the two-temperature
   model (`kappa_e_exponent` q of TwoTempParameters): kappa_e(theta_e) =
   kappa_e theta_e^q, q = 1 for Wiedemann-Franz at constant normal
   conductivity. Applied per edge with the mean of the two sites (lagged:
   theta_e at the start of the step), so the Laplacian keeps its row sums
   and its area-weighted symmetry: energy is still conserved exactly.

Not (yet) here: a gap-reduced electronic heat capacity below T_c, sigma(T),
and switching TDGL off in cells above the validity limit (paper,
"Limitations"; slides, spare "above theta ~ 4").
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO

BCS_A = 1.74


def gap_ratio(t):
    """Delta(T)/Delta(0) for t = T/T_c (tanh interpolation of the BCS gap; 0 for t >= 1)."""
    # safe sqrt: the argument is floored at a tiny positive value, so the derivative stays finite where it
    # is clipped (a bare sqrt(0) has an infinite slope and turns 0 * inf into NaN in reverse mode)
    arg = 1.0 / jnp.maximum(t, 1e-12) - 1.0
    x = jnp.sqrt(jnp.maximum(arg, 1e-30))
    return jnp.where(arg > 0.0, jnp.tanh(BCS_A * x), 0.0)


def epsilon_of_theta(epsilon0, theta, bcs_weight=0.0):
    """epsilon used by TDGL at temperature theta = T/T_b.

    epsilon0: bath value (array or scalar, epsilon_0 = T_c/T_b - 1);
    bcs_weight: 0 = GL form (the default model), 1 = BCS-consistent below T_c.
    """
    gl = (1.0 + epsilon0) / theta - 1.0
    t = theta / (1.0 + epsilon0)                    # T / T_c
    tb = 1.0 / (1.0 + epsilon0)                     # T_b / T_c
    ratio = gap_ratio(t) / jnp.maximum(gap_ratio(tb), 1e-12)
    bcs = jnp.where(t < 1.0, epsilon0 * ratio**2, gl)
    return gl + bcs_weight * (bcs - gl)


BCS_JUMP = 2.43     # C_es / C_en at T_c^- (BCS: Delta C / C_n = 1.43)


def electron_heat_capacity(C_e0, n_e, theta, gap_weight=0.0, theta_c=2.0):
    """Electronic heat capacity per area. Normal: C_e0 theta^n_e. With gap_weight w > 0, below T_c the
    superconducting (two-fluid, Gorter-Casimir) form C_es = 2.43 C_en(T_c) (theta/theta_c)^3 is blended in:
    C = C_en + w (C_es - C_en). It jumps by 2.43 at T_c (BCS) and is reduced well below T_c
    (0.61 C_en at the bath for theta_c = 2)."""
    c_n = C_e0 * theta**n_e
    c_s = BCS_JUMP * C_e0 * theta_c**n_e * (theta / theta_c) ** 3
    return c_n + gap_weight * jnp.where(theta < theta_c, c_s - c_n, 0.0)


def electron_enthalpy(C_e0, n_e, theta, gap_weight=0.0, theta_c=2.0):
    """int_1^theta of electron_heat_capacity (for energy diagnostics; same blend)."""
    h_n = C_e0 * (theta ** (n_e + 1) - 1.0) / (n_e + 1)
    tm = jnp.minimum(theta, theta_c)
    h_s = (BCS_JUMP * C_e0 * theta_c ** (n_e - 3) * (tm**4 - 1.0) / 4.0
           + jnp.where(theta > theta_c, C_e0 * (theta ** (n_e + 1) - theta_c ** (n_e + 1)) / (n_e + 1), 0.0))
    return h_n + gap_weight * (h_s - h_n)


def edge_scaled_values(Ai, Aj, Ax, w):
    """Triplet values (Ai, Aj, Ax) of a Laplacian-like matrix with every off-diagonal entry (i, j) multiplied
    by (w_i + w_j)/2 and each row's diagonal shifted so that the row sum is unchanged (each row's diagonal
    must appear once in the triplets). Returns (values, per-row diagonal shift). w = 1 returns Ax exactly."""
    off = Ai != Aj
    f = jnp.where(off, 0.5 * (w[Ai] + w[Aj]), 1.0)
    new_off = jnp.where(off, Ax * f, 0.0)
    old_off = jnp.where(off, Ax, 0.0)
    shift = jax.ops.segment_sum(new_off - old_off, Ai, num_segments=w.shape[0])
    data = jnp.where(off, new_off, Ax - shift[Ai])
    return data, shift


def edge_scaled_laplacian(L: BCOO, L_diag, w):
    """L with every off-diagonal entry (i, j) multiplied by (w_i + w_j)/2 and
    the diagonal shifted so that each row sum is unchanged. Returns (L_w,
    L_w_diag). w = 1 returns L exactly."""
    data, shift = edge_scaled_values(L.indices[:, 0], L.indices[:, 1], L.data, w)
    return BCOO((data, L.indices), shape=L.shape), L_diag - shift


def conductivity_factor(theta, sigma_exponent=0.0):
    """Normal conductivity relative to the bath, sigma(theta)/sigma_b = theta^(-s) (s = 0: constant, the
    default; s > 0: resistivity rising with T, as in clean metals; disordered films have s ~ 0)."""
    return theta ** (-sigma_exponent)
