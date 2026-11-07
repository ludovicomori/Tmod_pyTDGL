"""
charge.py — the charge mode (charge imbalance) for the kinetic coupling (EXPERIMENTAL, off by default)
=====================================================================================================
KNOWN PROBLEM — do not use for results. On the biased WSi strip it drives the wire normal: Phi grows without
saturating and the conversion region spreads (with the 3 xi terminal Joule mask, heating starts at the mask
edge; the same run with the charge mode off stays at the bath). Two reasons in the equations below:
  1. double counting: generalized TDGL already carries the charge imbalance in its gauge-invariant
     potential mu + d(theta)/dt (Kramer-Watts-Tobin, Schmid-Schoen); Phi is a second one on top;
  2. no feedback: Phi shifts the pairs' potential but never enters the normal current (TDGL's Poisson step
     keeps J_n = -grad mu), so it is a pure integrator of div J_s, drained only by tau_Q.
At T_b << T_c the one-potential description of f_T (and the Schmid-Schoen tau_Q) is outside its range too.
Vodolazov's SNSPD model (Phys. Rev. Appl. 7, 034014 (2017)) neglects the charge imbalance in its
time-dependent stage (j_n = -sigma grad phi, div j = 0). A consistent version would carry f_T(E) with
charge neutrality and J_n from f_T, in its own scan step.

TDGL has one potential mu, fixed by current conservation (nabla^2 mu = div J_s, J_n = -grad mu). That
is the quasiparticles' electrochemical potential mu_n. When normal current converts into supercurrent,
quasiparticles of one branch accumulate (a charge imbalance), the pair potential mu_p differs from mu_n,
and the difference

    Phi = mu_n - mu_p

relaxes on the charge-imbalance time tau_Q over Lambda_Q = sqrt(D tau_Q) (Tinkham-Clarke; Schmid-Schoen).
In TDGL units (lengths xi, time tau_0, potentials V_0), with the Einstein relation sigma = 2 N_0 e^2 D,
the conversion coefficient is the same dimensionless D' = D tau_0 / xi^2 as the quasiparticle diffusion:

    d Phi / dt = D' nabla^2 Phi - Phi / tau_Q + D' div J_s            (on the wire; Phi = 0 elsewhere)

and the order parameter feels the pair potential: (d/dt + i mu_p) psi = (d/dt + i mu - i Phi) psi. The
extra term i Phi psi is a local phase rotation, split off exactly after each TDGL segment:

    psi <- psi exp(i Phi dt)

(the unmodified TDGL scan does the rest). tau_Q -> 0 gives Phi = 0, i.e. plain TDGL, exactly.
tau_Q(Delta): optional Schmid-Schoen-like scaling tau_Q = tau_Q0 Delta_b / Delta (longer where the gap is
suppressed), capped.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import cg


class ChargeMode(NamedTuple):
    tau_Q0: float                   # charge-imbalance time at the bath gap (TDGL tau_0)
    gap_scaling: bool = False       # tau_Q = tau_Q0 Delta_b / Delta (capped at tau_Q_max)
    tau_Q_max: float = 1e4
    D: Optional[float] = None       # D' (xi^2 / tau_0); None: the kinetic mesh's D_e


def div_supercurrent(jax_ops, psi, operator_data=None):
    """div J_s per site, with the operators the TDGL Poisson step uses (insulator weights if given)."""
    from jax.experimental.sparse import BCOO
    if operator_data is None:
        grad = jax_ops.psi_gradient_bcoo
    else:
        grad = BCOO((operator_data.psi_grad_data, jax_ops._grad_indices), shape=jax_ops._grad_shape)
    J = (psi.conjugate()[jax_ops.edges0] * (grad @ psi)).imag
    return jax_ops.divergence_bcoo @ J


def charge_step(km, phi_w, src_w, dt, cm: ChargeMode, delta_w=None, d_b=None, tol=1e-13):
    """One backward-Euler step of the charge-imbalance equation on the wire subgraph (wire-local arrays):
    a_i (Phi' - Phi)/dt = D' sum_j w_ij (Phi'_j - Phi'_i) - a_i Phi' / tau_Q,i + a_i D' src_i."""
    D = km.D_e if cm.D is None else cm.D
    nw = km.wire_idx.shape[0]
    a = km.areas[km.wire_idx]
    if cm.gap_scaling and delta_w is not None:
        tau = jnp.minimum(cm.tau_Q0 * d_b / jnp.maximum(delta_w, 1e-12), cm.tau_Q_max)
    else:
        tau = jnp.full(nw, cm.tau_Q0)
    r, c = km.ew_rows, km.ew_cols
    w = a[r] * km.ew_data * D
    rowsum = jax.ops.segment_sum(w, r, num_segments=nw)
    cap = a / dt + a / tau

    def A(v):
        return cap * v - (jax.ops.segment_sum(w * v[c], r, num_segments=nw) - rowsum * v)
    b = a * phi_w / dt + a * D * src_w
    x, _ = cg(A, b, x0=phi_w, tol=tol, M=lambda v: v / (cap + rowsum))
    return x


def phase_rotate(psi, phi_sites, dt):
    """The pair-potential term (d/dt - i Phi) psi split off exactly: psi <- psi exp(i Phi dt)."""
    return psi * jnp.exp(1j * phi_sites * dt)


def decay_factor(D, tau_Q, h):
    """Hand value: the steady discrete solution of (1/tau - D Delta_h) Phi = 0 on a uniform chain decays by
    q per site, q + 1/q = 2 + h^2 / (D tau) (continuum: exp(-h / Lambda_Q), Lambda_Q = sqrt(D tau))."""
    s = 2.0 + h * h / (D * tau_Q)
    return 0.5 * (s - np.sqrt(s * s - 4.0))
