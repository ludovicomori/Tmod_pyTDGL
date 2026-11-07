"""
reference.py — NumPy/SciPy reference for the coupled TDGL + heat model
========================================================================
`ThermalTDGLSolver` subclasses the ORIGINAL `TDGLSolver` (unmodified) and
adds the staggered heat step of THERMAL_ROADMAP.md §4.1 around its
`update()`:

  1. epsilon^n = (1 + epsilon_0) / theta^n - 1          (set before the step)
  2-3. the parent's psi update and mu solve, unchanged
  4. backward-Euler heat step with the Joule power of mu^{n+1}, solved with
     a sparse direct solver (scipy).

It is deliberately independent of the JAX implementation (NumPy/SciPy,
direct solve instead of CG) and exists only to cross-check it.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..solver.solver import TDGLSolver


class ThermalTDGLSolver(TDGLSolver):
    """TDGLSolver + staggered heat equation (reference implementation).

    Extra keyword arguments:
        thermal_params: tdgl.thermal.ThermalParameters
        sources: sequence of tdgl.thermal.GaussianHotspot
        contact_mask: per-site array (1 at contact sites) for the contact sink
        theta0: initial temperature (default: bath, 1)
    """

    def __init__(self, *args, thermal_params, sources=(), contact_mask=None, theta0=None, **kwargs):
        super().__init__(*args, **kwargs)
        mesh = self.operators.mesh
        self.thermal_params = thermal_params
        self.eps0 = np.array(self.epsilon, dtype=float)
        n = len(mesh.sites)
        self.theta = np.ones(n) if theta0 is None else np.array(theta0, dtype=float)
        self.contact_mask = np.zeros(n) if contact_mask is None else np.asarray(contact_mask, float)
        areas = np.asarray(mesh.areas)
        self._areas = areas
        em = mesh.edge_mesh
        self._edges = np.asarray(em.edges)
        self._edge_measure = np.asarray(em.edge_lengths) * np.asarray(em.dual_edge_lengths)
        self._L = sp.csr_matrix(self.operators.mu_laplacian)
        self._profiles = []
        for s in sources:
            r2 = np.sum((mesh.sites - np.asarray(s.center)) ** 2, axis=1)
            g = np.exp(-r2 / (2 * s.radius**2))
            self._profiles.append(g / np.sum(areas * g))
        self._sources = list(sources)
        self.theta_history = []

    def _heat_step(self, mu, t_next, dt):
        p = self.thermal_params
        grad = self.operators.mu_gradient @ mu
        p_edge = grad * grad * self._edge_measure
        p_site = np.zeros_like(self._areas)
        np.add.at(p_site, self._edges[:, 0], 0.5 * p_edge)
        np.add.at(p_site, self._edges[:, 1], 0.5 * p_edge)
        joule = p.joule * p_site / self._areas
        load = np.zeros_like(self._areas)
        for s, g in zip(self._sources, self._profiles):
            load += s.energy * g * np.exp(-((t_next - s.t0) ** 2) / (2 * s.duration**2)) / (
                np.sqrt(2 * np.pi) * s.duration)
        relax = p.heat_capacity / p.escape_time + p.contact_sink * self.contact_mask
        a = p.heat_capacity / dt + relax
        D = sp.diags(self._areas)
        A = sp.diags(self._areas * a) - p.conductivity * (D @ self._L)
        b = self._areas * (p.heat_capacity / dt * self.theta + relax + joule + load)
        return spla.spsolve(sp.csc_matrix(A), b)

    def update(self, state, running_state, dt, **kwargs):
        # Step 1: epsilon from the current temperature (dynamic_epsilon is off,
        # so the parent update reads self.epsilon).
        self.epsilon = (1.0 + self.eps0) / self.theta - 1.0
        result = super().update(state, running_state, dt, **kwargs)
        # Step 4: heat step with the Joule power of the new mu.
        self.theta = self._heat_step(np.asarray(result.mu), state["time"] + result.dt, result.dt)
        self.theta_history.append(self.theta.copy())
        return result
