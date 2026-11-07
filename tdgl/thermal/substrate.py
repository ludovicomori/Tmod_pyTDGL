"""
substrate.py — 3D substrate heat under the 2D film (THREE_D_ROADMAP Track A)
=============================================================================
A standalone, differentiable heat solver for the substrate below a thin
film. It needs only the 2D mesh arrays (sites, cell areas, edges with their
dual/primal length ratio): the 2D Voronoi mesh is extruded into N_z graded
layers (a prism grid) and the heat equation is solved by backward Euler with
conjugate gradients, preconditioned exactly along each vertical column
(tridiagonal solve). Nothing here depends on TDGL; `prism_from_mesh` adapts a
pyTDGL mesh.

Units — the film's (tdgl.thermal): lengths in xi, time in tau_0, energy in
the film unit c_f T_b xi^2 d (so a film site of area a holds C a (theta - 1)).
With delta = d / xi the film thickness in xi, a substrate cell of area a_i
and height dz_k (in xi) holds

    (C_k dz_k / delta) a_i (theta - 1)        C_k = c_substrate / c_film

and the conductances are (kappa in the film's dimensionless units)

    lateral (layer k, edge ij):     kappa_k dz_k / delta * w_ij      (w = dual length / length)
    vertical (k, k+1; per area):    1 / (delta [dz_k / 2 kappa_k + dz_{k+1} / 2 kappa_{k+1}])
    bottom (cold plate at theta_b): 1 / (delta dz_last / 2 kappa_last)
    top (film at theta_f; per area): 1 / (1 / h_K + delta dz_0 / 2 kappa_0)

h_K is the film-substrate thermal boundary conductance per film area, in film
units: a film with heat capacity C_f relaxing into a cold substrate has
tau_esc = C_f / h_K. The top is adiabatic when no film temperature is given.

Interface to the 2D film (TDGL): the film keeps its own temperature (theta,
or theta_e / theta_ph in the two-temperature model); TDGL sees that film
temperature, never a substrate average. Film and substrate exchange the
flux `interface_power` = g_top (theta_f - theta_s,top) per site: on the film
side the escape term C (theta - 1) / tau_esc becomes g (theta - theta_s,top)
(a relaxation towards the substrate's top temperature instead of the bath).

Loads: a particle track crossing the stack (`track_segments`): each layer
gets energy LET_k x path length, split into sub-segments with arrival times
t_hit + s / v along the path, and each segment releases its energy as heat
like `AthermalCloud` (thermalization rate 1/tau_th, lateral width growing as
a persistent random walk), in the layer it lies in.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np

from ..solver.jax_solver import JAX_AVAILABLE

if JAX_AVAILABLE:
    import jax
    import jax.numpy as jnp
    from jax.scipy.sparse.linalg import cg

CG_ATOL = 1e-12


def graded_layers(depth: float, dz0: float, ratio: float = 1.3) -> np.ndarray:
    """Layer heights from the top (z = 0) down to `depth`: dz0, dz0 r, ...;
    a short remainder is merged into the last layer."""
    dz, z = [], 0.0
    while depth - z > 1e-12 * depth:
        h = dz0 * ratio ** len(dz)
        if depth - z - h < 0.5 * h:
            h = depth - z
        dz.append(h)
        z += h
    return np.asarray(dz)


class Prism(NamedTuple):
    """2D mesh extruded into layers (layer 0 at the top, z = 0)."""
    sites: jnp.ndarray     # (N, 2)
    areas: jnp.ndarray     # (N,)
    edges: jnp.ndarray     # (E, 2) int
    w: jnp.ndarray         # (E,) dual edge length / edge length
    dz: jnp.ndarray        # (Nz,)


class SubstrateParams(NamedTuple):
    C: jnp.ndarray         # (Nz,) volumetric heat capacity relative to the film's
    kappa: jnp.ndarray     # (Nz,) conductivity (film's dimensionless units)
    delta: float           # film thickness d / xi
    h_K: float             # film-substrate boundary conductance per film area (film units)
    theta_bottom: float = 1.0


def make_prism(sites, areas, edges, edge_lengths, dual_edge_lengths, dz) -> Prism:
    return Prism(jnp.asarray(sites, dtype=float), jnp.asarray(areas, dtype=float),
                 jnp.asarray(edges, dtype=jnp.int32),
                 jnp.asarray(np.asarray(dual_edge_lengths) / np.asarray(edge_lengths), dtype=float),
                 jnp.asarray(dz, dtype=float))


def prism_from_mesh(mesh, dz) -> Prism:
    """Adapter for a pyTDGL mesh (device.mesh)."""
    em = mesh.edge_mesh
    return make_prism(mesh.sites, mesh.areas, em.edges, em.edge_lengths, em.dual_edge_lengths, dz)


def uniform_params(nz: int, *, C: float, kappa: float, delta: float, h_K: float,
                   theta_bottom: float = 1.0) -> SubstrateParams:
    return SubstrateParams(jnp.full(nz, float(C)), jnp.full(nz, float(kappa)), float(delta), float(h_K),
                           float(theta_bottom))


# ── operators ────────────────────────────────────────────────────────────────

def _mass(pr: Prism, sp: SubstrateParams):
    return (sp.C * pr.dz / sp.delta)[:, None] * pr.areas[None, :]                  # (Nz, N)


def _vertical_g(pr: Prism, sp: SubstrateParams):
    """Per-area conductances between layers k, k+1 (Nz-1,), bottom, top."""
    half = pr.dz / (2.0 * sp.kappa)
    g_mid = 1.0 / (sp.delta * (half[:-1] + half[1:]))
    g_bot = 1.0 / (sp.delta * half[-1])
    g_top = 1.0 / (1.0 / sp.h_K + sp.delta * half[0])
    return g_mid, g_bot, g_top


def _conduct(theta, pr: Prism, sp: SubstrateParams):
    """Interior conduction K theta (lateral + vertical), without boundary terms."""
    i, j = pr.edges[:, 0], pr.edges[:, 1]
    flux = (sp.kappa * pr.dz / sp.delta)[:, None] * pr.w[None, :] * (theta[:, i] - theta[:, j])
    lat = jnp.zeros_like(theta).at[:, i].add(flux).at[:, j].add(-flux)
    g_mid, _, _ = _vertical_g(pr, sp)
    vflux = g_mid[:, None] * pr.areas[None, :] * (theta[:-1] - theta[1:])
    vert = jnp.zeros_like(theta).at[:-1].add(vflux).at[1:].add(-vflux)
    return lat + vert


def _boundary_diag(pr: Prism, sp: SubstrateParams, top_coupled):
    _, g_bot, g_top = _vertical_g(pr, sp)
    d = jnp.zeros((pr.dz.shape[0], pr.areas.shape[0]))
    d = d.at[-1].add(g_bot * pr.areas)
    return d.at[0].add(top_coupled * g_top * pr.areas)


def interface_power(theta_s, theta_film, pr: Prism, sp: SubstrateParams):
    """Power per site from the film into the substrate, g_top a_i (theta_f - theta_s,top)."""
    _, _, g_top = _vertical_g(pr, sp)
    return g_top * pr.areas * (theta_film - theta_s[0])


def bottom_power(theta_s, pr: Prism, sp: SubstrateParams):
    """Power per site leaving through the cold plate."""
    _, g_bot, _ = _vertical_g(pr, sp)
    return g_bot * pr.areas * (theta_s[-1] - sp.theta_bottom)


def excess_energy(theta_s, pr: Prism, sp: SubstrateParams):
    return jnp.sum(_mass(pr, sp) * (theta_s - 1.0))


def _column_preconditioner(pr: Prism, sp: SubstrateParams, dt, top_coupled):
    """Exact inverse of the vertical part (+ mass, lateral and boundary
    diagonals) along each column: a batched tridiagonal solve."""
    nz, n = pr.dz.shape[0], pr.areas.shape[0]
    g_mid, _, _ = _vertical_g(pr, sp)
    lat_diag_site = jnp.zeros(n).at[pr.edges[:, 0]].add(pr.w).at[pr.edges[:, 1]].add(pr.w)
    diag = (_mass(pr, sp) / dt + (sp.kappa * pr.dz / sp.delta)[:, None] * lat_diag_site[None, :]
            + _boundary_diag(pr, sp, top_coupled))
    off = g_mid[:, None] * pr.areas[None, :]                                        # (Nz-1, N)
    diag = diag + jnp.concatenate([off, jnp.zeros((1, n))]) + jnp.concatenate([jnp.zeros((1, n)), off])
    dl = jnp.concatenate([jnp.zeros((1, n)), -off]).T                               # (N, Nz)
    du = jnp.concatenate([-off, jnp.zeros((1, n))]).T
    d = diag.T

    def apply(r):
        x = jax.lax.linalg.tridiagonal_solve(dl, d, du, r.T[:, :, None])
        return x[:, :, 0].T
    return apply


def substrate_step(theta, dt, pr: Prism, sp: SubstrateParams, power=0.0, theta_film=None,
                   tol=1e-10, maxiter=500):
    """One backward-Euler step. power: (Nz, N) heat input per cell (energy /
    time) during the step; theta_film: film temperature per site (None:
    adiabatic top). Returns the new theta (Nz, N)."""
    top_coupled = 0.0 if theta_film is None else 1.0
    mass = _mass(pr, sp)
    bdiag = _boundary_diag(pr, sp, top_coupled)

    def A(x):
        return mass / dt * x + _conduct(x, pr, sp) + bdiag * x

    _, g_bot, g_top = _vertical_g(pr, sp)
    b = mass / dt * theta + power
    b = b.at[-1].add(g_bot * pr.areas * sp.theta_bottom)
    if theta_film is not None:
        b = b.at[0].add(g_top * pr.areas * theta_film)
    M = _column_preconditioner(pr, sp, dt, top_coupled)
    x, _ = cg(A, b, x0=theta, tol=tol, atol=CG_ATOL, maxiter=maxiter, M=M)
    return x


# ── particle track ───────────────────────────────────────────────────────────

class TrackSegments(NamedTuple):
    xy: jnp.ndarray        # (S, 2) segment centre in the plane
    layer: jnp.ndarray     # (S,) int layer index
    energy: jnp.ndarray    # (S,) energy (film units)
    t_arr: jnp.ndarray     # (S,) arrival time of the particle at the segment


def track_segments(pr: Prism, entry_xy, let, *, t_hit: float, polar_deg: float = 0.0,
                   azimuth_deg: float = 0.0, speed: float = 6000.0, lateral_step: float = 0.5,
                   min_sub: int = 2) -> TrackSegments:
    """Straight track entering the substrate top at entry_xy (z = 0) at t_hit.

    let: energy per unit path length (film energy units per xi), scalar or
    per layer (Nz,). speed: particle speed in xi / tau_0 (c ~ 6000 xi/tau_0
    for xi = 5 nm, tau_0 = 0.1 ps). Each layer is split into sub-segments
    of lateral extent <= lateral_step (and at least min_sub). Arrival time
    t_hit + s / speed, with s the path length to the segment centre."""
    dz = np.asarray(pr.dz)
    let = np.broadcast_to(np.asarray(let, dtype=float), dz.shape)
    a, phi = np.radians(polar_deg), np.radians(azimuth_deg)
    ca, ta = np.cos(a), np.tan(a)
    u = np.array([np.cos(phi), np.sin(phi)])
    xy, layer, energy, t_arr = [], [], [], []
    z_top = 0.0
    for k, h in enumerate(dz):
        n_sub = max(min_sub, int(np.ceil(h * ta / lateral_step)))
        for m in range(n_sub):
            depth = z_top + (m + 0.5) * h / n_sub
            s = depth / ca
            xy.append(np.asarray(entry_xy, dtype=float) + depth * ta * u)
            layer.append(k)
            energy.append(let[k] * (h / n_sub) / ca)
            t_arr.append(t_hit + s / speed)
        z_top += h
    return TrackSegments(jnp.asarray(np.array(xy)), jnp.asarray(layer, dtype=jnp.int32),
                         jnp.asarray(energy), jnp.asarray(t_arr))


def _released(t, t_arr, tau_th):
    return -jnp.expm1(-jnp.maximum(t - t_arr, 0.0) / tau_th)


def _width(tau, s0, v, mfp):
    tau = jnp.maximum(tau, 0.0)
    tp = mfp / v
    msd = (2.0 / 3.0) * v**2 * tp * (tau - tp * (-jnp.expm1(-tau / tp)))
    return jnp.sqrt(s0**2 + msd)


def track_power(seg: TrackSegments, pr: Prism, t_start, dt, *, s0: float, v: float, mfp: float,
                tau_th: float):
    """Heat input (Nz, N) during (t_start, t_start + dt]: each segment releases
    E_s [F(t+dt) - F(t)] (exact), spread in its layer with a Gaussian of width
    s(age at mid-step) normalized on the cell areas (sum = 1)."""
    de = seg.energy * (_released(t_start + dt, seg.t_arr, tau_th) - _released(t_start, seg.t_arr, tau_th))
    s = _width(t_start + 0.5 * dt - seg.t_arr, s0, v, mfp)
    r2 = jnp.sum((pr.sites[None, :, :] - seg.xy[:, None, :]) ** 2, axis=-1)          # (S, N)
    g = pr.areas[None, :] * jnp.exp(-(r2 - r2.min(axis=1, keepdims=True)) / (2.0 * s[:, None] ** 2))
    g = g / g.sum(axis=1, keepdims=True)
    per_seg = (de / dt)[:, None] * g
    return jax.ops.segment_sum(per_seg, seg.layer, num_segments=pr.dz.shape[0])


# ── coupling to the film inside the TDGL scan (THREE_D_ROADMAP A2/A3) ────────

class SubstrateCoupling(NamedTuple):
    """The 3D substrate under the film, for `run_tdgl_scan(..., thermal=...)`.
    Attach it to a ThermalCoupling / TwoTempCoupling with `attach_substrate`.

    Per scan step (staggered, energy-conserving):
      1. the film heat step (1T theta, or 2T theta_ph) has the extra sink
         g_top (theta - theta_s,top^n) per area (theta_s,top^n is known);
      2. exactly that power, g_top a_i (theta^{n+1} - theta_s,top^n), enters
         the substrate's top layer, plus the track's heat;
      3. backward-Euler substrate step (bottom cold plate, adiabatic top
         except for that power).
    The coupling term is explicit on the substrate side; stable for
    g_top dt << C_0 dz_0 / delta (the top cell's heat capacity per area)."""
    prism: Prism
    params: SubstrateParams
    theta0: "jnp.ndarray"          # (Nz, N)
    g_top: "jnp.ndarray"           # per-area film-substrate conductance (h_K + half top cell)
    track: Optional[TrackSegments] = None
    cloud: tuple = (0.6, 0.1, 0.2, 10.0)   # (s0, v, mfp, tau_th) of the track's heat release
    t0: float = 0.0


SCAN_TOL, SCAN_MAXITER = 1e-10, 500   # substrate CG inside the scan (static)


def substrate_coupling(prism: Prism, params: SubstrateParams, *, theta0=None, track=None,
                       cloud=(0.6, 0.1, 0.2, 10.0), t0: float = 0.0) -> SubstrateCoupling:
    """t0: the scan's start time (the track's arrival times are absolute)."""
    _, _, g_top = _vertical_g(prism, params)
    th0 = jnp.ones((prism.dz.shape[0], prism.areas.shape[0])) if theta0 is None else jnp.asarray(theta0)
    return SubstrateCoupling(prism, params, th0, jnp.asarray(g_top), track, tuple(float(c) for c in cloud),
                             float(t0))


def attach_substrate(thermal, sub: SubstrateCoupling):
    """Return the film coupling (ThermalCoupling or TwoTempCoupling) with the
    substrate attached and the film's own escape term switched off: heat
    now leaves the film only through the substrate (the 1T relax keeps its
    contact-sink part)."""
    p = thermal.params
    if hasattr(thermal, "theta_ph0"):                                     # two temperatures
        return thermal._replace(params=p._replace(escape_time=jnp.inf), substrate=sub)
    relax = thermal.relax - p.heat_capacity / p.escape_time
    return thermal._replace(params=p._replace(escape_time=jnp.inf), relax=relax, substrate=sub)


def substrate_scan_step(sub: SubstrateCoupling, theta_s, t_s, theta_film_new, bath_old, areas, dt):
    """Steps 2-3 above (called by the scan after the film step)."""
    nz, n = theta_s.shape
    power = jnp.zeros((nz, n)).at[0].add(sub.g_top * areas * (theta_film_new - bath_old))
    if sub.track is not None:
        s0, v, mfp, tau_th = sub.cloud
        power = power + track_power(sub.track, sub.prism, t_s, dt, s0=s0, v=v, mfp=mfp, tau_th=tau_th)
    return substrate_step(theta_s, dt, sub.prism, sub.params, power, None, tol=SCAN_TOL, maxiter=SCAN_MAXITER)


# ── standalone run ───────────────────────────────────────────────────────────

class SubstrateDiag(NamedTuple):
    energy: jnp.ndarray        # (n_steps,) excess energy stored
    injected: jnp.ndarray      # (n_steps,) cumulative track energy
    bottom_out: jnp.ndarray    # (n_steps,) cumulative energy through the cold plate
    film_in: jnp.ndarray       # (n_steps,) cumulative energy from the film
    max_top: jnp.ndarray       # (n_steps,) max temperature of the top layer


def run_substrate(theta0, pr: Prism, sp: SubstrateParams, dt: float, n_steps: int, *,
                  track: Optional[TrackSegments] = None, cloud=(0.6, 0.1, 0.2, 10.0),
                  theta_film=None, t0: float = 0.0, tol: float = 1e-10, maxiter: int = 500):
    """Heat-only substrate run (lax.scan). theta_film: None (adiabatic top),
    a fixed per-site array, or a schedule (n_steps, N). cloud: (s0, v, mfp,
    tau_th) of the track's heat release. Returns (theta, SubstrateDiag)."""
    s0, v, mfp, tau_th = cloud
    nz, n = pr.dz.shape[0], pr.areas.shape[0]
    film_sched = None
    if theta_film is not None:
        tf = jnp.asarray(theta_film, dtype=float)
        film_sched = jnp.broadcast_to(tf, (n_steps, n)) if tf.ndim < 2 else tf

    def step(carry, xs):
        theta, inj, out, fin = carry
        k, tf = xs
        t = t0 + k * dt
        power = jnp.zeros((nz, n)) if track is None else track_power(track, pr, t, dt, s0=s0, v=v, mfp=mfp,
                                                                     tau_th=tau_th)
        new = substrate_step(theta, dt, pr, sp, power, tf, tol=tol, maxiter=maxiter)
        inj = inj + dt * jnp.sum(power)
        out = out + dt * jnp.sum(bottom_power(new, pr, sp))
        if tf is not None:
            fin = fin + dt * jnp.sum(interface_power(new, tf, pr, sp))
        return (new, inj, out, fin), (excess_energy(new, pr, sp), inj, out, fin, jnp.max(new[0]))

    xs = (jnp.arange(n_steps), film_sched)
    zero = jnp.zeros((), dtype=jnp.asarray(theta0, dtype=float).dtype)
    init = (jnp.asarray(theta0, dtype=float), zero, zero, zero)
    (theta, *_), hist = jax.lax.scan(step, init, xs)
    return theta, SubstrateDiag(*hist)
