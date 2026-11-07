"""
detector.py — trigger measures for wire detectors (DETECTOR_ROADMAP D3)
========================================================================
A wire "triggers" when some cross-section loses its superfluid density (a
normal belt across the wire). These helpers measure that, differentiably,
so the same quantities serve as data in the detector studies
(examples/detector/) and as objectives in a later topology optimization:

  section_labels      assign each wire site to its nearest centerline point
                      (one cross-section per point; works for straight wires,
                      bends and meanders)
  section_means       area-weighted mean of a site field per cross-section
  belt_measure        soft minimum over cross-sections of the mean |psi|^2
                      across each section (-> 0 when a belt forms)
  trigger_margin      threshold - soft-min over time of the belt measure
                      (> 0: triggered); smooth in the design
  soft_trigger_time   expected first time the belt measure drops below the
                      threshold, with a sigmoid of width `s` instead of a
                      hard crossing (differentiable latency)
"""

from __future__ import annotations

import numpy as np

from ..solver.jax_solver import JAX_AVAILABLE
from ..topopt.objectives import aggregate

if JAX_AVAILABLE:
    import jax
    import jax.numpy as jnp


def section_labels(sites, wire_mask, centerline):
    """Index of the nearest centerline point for each wire site, -1 elsewhere."""
    sites = np.asarray(sites, dtype=float)
    centerline = np.asarray(centerline, dtype=float)
    d2 = ((sites[:, None, :] - centerline[None, :, :]) ** 2).sum(-1)
    labels = np.argmin(d2, axis=1)
    labels[~np.asarray(wire_mask, dtype=bool)] = -1
    return labels


def section_means(values, labels, areas, n_sections: int):
    """Area-weighted mean of `values` over each cross-section (0 for empty ones)."""
    labels = jnp.asarray(labels)
    w = jnp.where(labels >= 0, areas, 0.0)
    idx = jnp.where(labels >= 0, labels, 0)
    num = jax.ops.segment_sum(w * values, idx, num_segments=n_sections)
    den = jax.ops.segment_sum(w, idx, num_segments=n_sections)
    return num / jnp.maximum(den, 1e-300)


def belt_measure(psi, labels, areas, n_sections: int, active=None, p: float = -16.0):
    """Soft minimum (p-norm, p < 0) over the active cross-sections of the
    mean |psi|^2 across each section. `active`: 0/1 per section (e.g. to
    exclude sections next to the current terminals, where psi = 0)."""
    m = section_means(jnp.abs(psi) ** 2, labels, areas, n_sections)
    w = jnp.ones(n_sections) if active is None else jnp.asarray(active, dtype=float)
    return aggregate(m, w, method="pnorm", p=p)


def trigger_margin(belt_series, threshold: float, p: float = -16.0):
    """threshold - (soft minimum over time of the belt measure): > 0 means the
    wire triggered (a section fell below `threshold`)."""
    return threshold - aggregate(jnp.asarray(belt_series), None, method="pnorm", p=p)


def soft_trigger_time(times, belt_series, threshold: float, s: float = 0.02):
    """Smooth first-passage time: integral of the probability of not having
    triggered yet, with a per-sample trigger probability
    sigma((threshold - b) / s). Equals the hard first-crossing time (to
    within the sampling interval) as s -> 0; times[-1] if never triggered."""
    times = jnp.asarray(times)
    b = jnp.asarray(belt_series)
    p_trig = jax.nn.sigmoid((threshold - b) / s)
    survival = jnp.cumprod(1.0 - p_trig)
    dt = jnp.diff(times, prepend=times[0])
    return times[0] + jnp.sum(dt[1:] * survival[:-1])
