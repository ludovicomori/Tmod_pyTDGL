"""
deposits.py — energy deposits (t, x, y, E) -> heat-load schedule on the mesh
=============================================================================
The bridge between an external energy-deposition / transport code (e.g.
Geant4 + G4CMP phonon hits at the film plane, see DETECTOR_ROADMAP.md §7)
and the 2D heat equation: a list of point deposits

    t_k (time), (x_k, y_k) (position in the film plane), E_k (energy)

becomes the load q of `run_heat(..., load=...)` /
`ThermalCoupling.load`, shape (n_steps, N):

  * time: deposit k lands in step j = floor((t_k - t0) / dt) (backward Euler:
    the load of step j acts during step j); deposits outside the window
    [t0, t0 + n_steps dt) are dropped (process long records in segments);
  * space: spread with a Gaussian of standard deviation `radius` (the
    thermalization length / hit footprint, or ~ the mesh size), normalized
    on the mesh (sum_i a_i g_i = 1) so that the injected energy is exactly
    sum_k E_k on any mesh: dt * sum_i a_i q_ji = energy of the step.

All quantities dimensionless (pyTDGL units); `deposits_from_physical` converts
SI arrays with the T0 scales (tdgl/thermal/units.py).
"""

from __future__ import annotations

import numpy as np

from ..solver.jax_solver import JAX_AVAILABLE
from .units import FilmScales, PhysicalThermal, dimensionless_energy

if JAX_AVAILABLE:
    import jax.numpy as jnp


def deposits_to_load(t, xy, energy, sites, areas, dt: float, n_steps: int, *,
                     radius: float, t0: float = 0.0, chunk: int = 4096):
    """Load schedule (n_steps, N) from point deposits (see module docstring).

    t: (K,), xy: (K, 2), energy: (K,) — dimensionless. Returns a jnp array.
    Deposits are processed in chunks of `chunk` to bound memory (K can be
    ~10^5-10^6 phonon hits).
    """
    t = np.asarray(t, dtype=float)
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    energy = np.asarray(energy, dtype=float)
    sites = np.asarray(sites, dtype=float)
    areas = np.asarray(areas, dtype=float)
    step = np.floor((t - t0) / dt).astype(np.int64)
    keep = (step >= 0) & (step < n_steps)
    step, xy, energy = step[keep], xy[keep], energy[keep]
    q = np.zeros((n_steps, sites.shape[0]))
    for s in range(0, len(energy), chunk):
        r2 = ((sites[None, :, :] - xy[s:s + chunk, None, :]) ** 2).sum(-1)     # (k, N)
        g = np.exp(-r2 / (2 * radius**2))
        g /= (g * areas).sum(axis=1, keepdims=True)                             # sum_i a_i g_i = 1
        np.add.at(q, step[s:s + chunk], (energy[s:s + chunk] / dt)[:, None] * g)
    return jnp.asarray(q)


class AthermalCloud:
    """A deposit that starts as a (near-)point and spreads before it heats.

    Energy `energy` is released at `center` at time `t_hit` into an athermal
    population (hot carriers / high-frequency phonons) of initial size `s0`
    (std, e.g. the electron-phonon length of the host). It turns into heat
    (enters the temperature equation) at rate 1/tau_th, so the heat released
    up to time t is E F(t), F = 1 - exp(-(t - t_hit)/tau_th). Until then the
    population moves as a persistent random walk with speed `v` and mean
    free path `mfp` (persistence time tau_p = mfp / v): per in-plane
    direction its variance grows as

        s(tau)^2 = s0^2 + (2/dims) v^2 tau_p [tau - tau_p (1 - exp(-tau/tau_p))],

    ballistic, s0^2 + (v tau)^2 / dims, for tau << tau_p, and diffusive,
    2 D tau with D = v mfp / dims, for tau >> tau_p (dims = 3: an isotropic
    3D walk seen in the film plane). Heat released at age tau lands with the
    Gaussian profile of width s(tau). Limits: tau_th -> 0 is an instantaneous
    Gaussian of std s0 (GaussianHotspot with a short pulse); v -> 0 is a point
    that only spreads by the heat equation afterwards.
    All quantities dimensionless (xi, tau_0, E')."""

    def __init__(self, center, energy: float, t_hit: float, *, s0: float, v: float, mfp: float,
                 tau_th: float, dims: int = 3):
        self.center = tuple(float(c) for c in center)
        self.energy, self.t_hit = float(energy), float(t_hit)
        self.s0, self.v, self.mfp, self.tau_th, self.dims = float(s0), float(v), float(mfp), float(tau_th), dims

    def width(self, tau):
        """Std s(tau) of the athermal population at age tau >= 0."""
        tau = np.maximum(np.asarray(tau, dtype=float), 0.0)
        if self.v == 0.0:
            return np.full_like(tau, self.s0)
        tp = self.mfp / self.v
        msd = (2.0 / self.dims) * self.v**2 * tp * (tau - tp * (-np.expm1(-tau / tp)))
        return np.sqrt(self.s0**2 + msd)

    def released(self, t):
        """Fraction of the energy turned into heat by time t."""
        tau = np.maximum(np.asarray(t, dtype=float) - self.t_hit, 0.0)
        return -np.expm1(-tau / self.tau_th) if self.tau_th > 0 else (tau > 0).astype(float)

    def load(self, sites, areas, n_steps: int, dt: float, t0: float = 0.0):
        """Load schedule (n_steps, N) for the window [t0, t0 + n_steps dt):
        step k receives the heat released during (t0 + k dt, t0 + (k+1) dt]
        (exact energy per step), spread with s(age at mid-step)."""
        sites = np.asarray(sites, dtype=float)
        areas = np.asarray(areas, dtype=float)
        edges = t0 + dt * np.arange(n_steps + 1)
        de = self.energy * np.diff(self.released(edges))
        q = np.zeros((n_steps, sites.shape[0]))
        live = np.nonzero(de > 1e-14 * max(self.energy, 1e-300))[0]
        if live.size == 0:
            return jnp.asarray(q)
        r2 = ((sites - np.asarray(self.center)) ** 2).sum(-1)
        s = self.width(0.5 * (edges[live] + edges[live + 1]) - self.t_hit)
        # shifted by the nearest site: a width below the mesh size collapses
        # onto the nearest site(s) instead of underflowing (energy still exact)
        g = np.exp(-(r2 - r2.min())[None, :] / (2 * s[:, None] ** 2))
        g /= (g * areas).sum(axis=1, keepdims=True)
        q[live] = (de[live] / dt)[:, None] * g
        return jnp.asarray(q)


def deposits_from_physical(t_s, xy_m, energy_J, film: FilmScales, phys: PhysicalThermal,
                           thickness_m: float, *, absorbed_fraction: float = 1.0,
                           origin_m=(0.0, 0.0)):
    """SI deposits -> dimensionless (t', xy', E').

    absorbed_fraction: the part of each deposit that heats the film's
    electrons (e.g. the pair-breaking efficiency of absorbed phonons).
    origin_m: the film-plane point that maps to the mesh origin.
    """
    t = np.asarray(t_s, dtype=float) / film.tau0
    xy = (np.asarray(xy_m, dtype=float).reshape(-1, 2) - np.asarray(origin_m)) / film.xi
    e = absorbed_fraction * np.asarray(energy_J, dtype=float)
    e = np.array([dimensionless_energy(v, phys, film, thickness_m) for v in e]) if e.size else e
    return t, xy, e
