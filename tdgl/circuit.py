"""
circuit.py — readout circuit inside the TDGL scan (CIRCUIT_READOUT_ROADMAP R2)
==============================================================================
The device is current-biased through the readout circuit instead of an ideal
current source: the bias source I_b feeds the load R_L (amplifier input) in
parallel with the wire branch, which is the kinetic inductance L_k of the rest
of the meander in series with the simulated device:

    L_k dI_w/dt = R_L (I_b - I_w) - V,        V_out = R_L (I_b - I_w)

V is the device voltage, taken as the difference of mu averaged over two
probe regions inside the wire (probe_a near the source terminal, probe_b
near the drain), so the voltage of the current conversion at the normal-metal
terminals (a model artefact of ~1 V0, see the paper's readout section) is not
fed to the circuit. Positive V opposes the bias.

Dimensionless form (state s = I_w / I_b, time in tau_0, voltage in V_0):

    L~ ds/dt = R~ (1 - s) - V,   L~ = L_k I_b / (V_0 tau_0),   R~ = R_L I_b / V_0

Inside run_tdgl_scan the terminal bias is scaled by s each step (the
boundary condition is linear in the terminal current), and s is advanced
implicitly with V from the step's new mu (staggered, like the heat
coupling):

    s^{n+1} = (L~/dt s^n + R~ - V^{n+1/2}) / (L~/dt + R~)

R~ -> infinity recovers the ideal current source (s = 1). Everything is
differentiable (R~, L~, the probes are traced values).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np


class CircuitCoupling(NamedTuple):
    """Readout circuit for run_tdgl_scan(..., circuit=...)."""
    L: float                    # L~ = L_k I_b / (V_0 tau_0)
    R: float                    # R~ = R_L I_b / V_0
    probe_a: jnp.ndarray        # (N,) weights summing to 1 (source side)
    probe_b: jnp.ndarray        # (N,) weights summing to 1 (drain side)
    s0: float = 1.0             # initial I_w / I_b


def probe_weights(sites, areas, mask) -> jnp.ndarray:
    """Area-weighted average over the sites in `mask` (sum of weights = 1)."""
    w = np.where(np.asarray(mask), np.asarray(areas), 0.0)
    assert w.sum() > 0, "empty probe region"
    return jnp.asarray(w / w.sum())


def circuit_coupling(*, L_k: float, R_L: float, I_b: float, V0: float, tau0: float, probe_a, probe_b,
                     s0: float = 1.0) -> CircuitCoupling:
    """Build the coupling from physical values: L_k (H), R_L (ohm), I_b (A),
    V0 (V), tau0 (s); probe_a / probe_b from probe_weights."""
    return CircuitCoupling(L=float(L_k * I_b / (V0 * tau0)), R=float(R_L * I_b / V0),
                           probe_a=jnp.asarray(probe_a), probe_b=jnp.asarray(probe_b), s0=float(s0))


def circuit_step(c: CircuitCoupling, s, V, dt):
    """One implicit (backward-Euler) step of the circuit for the wire-current fraction."""
    k = c.L / dt
    return (k * s + c.R - V) / (k + c.R)


def output_voltage(c: CircuitCoupling, s):
    """V_out / V_0 = R~ (1 - s)."""
    return c.R * (1.0 - s)
