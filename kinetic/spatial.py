"""
spatial.py — the kinetic model on the TDGL mesh (KINETIC_ROADMAP K3)
====================================================================
State: quasiparticles f[wire site, E] (electrons exist only in the wire) and
phonons n[site, Omega] (wire, oxide, everywhere). Model time is the TDGL
tau_0; the 0D collision integrals (Kaplan tau_0) are applied with
`time_scale` = (Kaplan tau_0 per TDGL tau_0).

One step of length dt (Lie splitting, first order):

  1. loads      energy into quasiparticles (spectrum) on wire sites, into phonons
                elsewhere (an electron-channel deposit on the oxide goes to its
                phonons: the oxide has no electrons); Joule heating of the
                quasiparticles (energy diffusion of f, scaled to the TDGL power)
  2. collisions the 0D linearly implicit step per wire site (batched)
  3. diffusion  rho dF/dt = D_e L_w f per energy bin on the wire subgraph, with
                an edge open at energy E only if both ends have states at E
                (E above both gaps); c_ph dn/dt = D_ph L_ph n per phonon bin;
                implicit (CG), conservative
  4. escape     n -> n_B + (n - n_B) exp(-dt / tau_esc)        (exact)
  5. contacts   f = Fermi(T_b) on the wire sites next to the terminals

Energy density unit: N_0 (k_B T_c)^2 (the 0D unit). `TwoTempMatch` converts the
2T model's units (energy c T_b xi^2 d, its C_e0, kappa, tau_e-ph) so that the
thermal limits coincide: same C_e(T_b), C_ph/C_e, electron-phonon G at T_b,
and diffusivities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import cg

from . import zerod as Z


@dataclass(frozen=True)
class TwoTempMatch:
    """Parameters of the 2T model whose thermal limit the kinetic model must reproduce."""
    T_b: float = 0.5           # bath / T_c (eps0 = 1)
    C_e0: float = 0.2          # 2T electron heat capacity at the bath (units c)
    ratio_ph_e: float = 4.0    # C_ph / C_e at the bath
    tau_eph: float = 20.0      # 2T: G0 = C_e0 / tau_eph (TDGL tau_0)
    kappa_e: float = 0.018     # 2T electronic conductivity
    kappa_ph: float = 0.002    # 2T phonon conductivity (film)
    tau_esc: float = 400.0     # phonon escape (TDGL tau_0)


class KineticMesh(NamedTuple):
    g: Z.Grid
    p: Z.KineticParams          # tau_esc unused here (escape is step 4)
    areas: jnp.ndarray          # (N,)
    wire_idx: jnp.ndarray       # (Nw,) site indices of the wire
    contact_w: jnp.ndarray      # (Nw,) bool, wire sites held at the bath
    c_ph: jnp.ndarray           # (N,) phonon capacity factor (1 film, < 1 oxide)
    ew_rows: jnp.ndarray        # wire-subgraph Laplacian, off-diagonal entries (wire-local indices)
    ew_cols: jnp.ndarray
    ew_data: jnp.ndarray
    ep_rows: jnp.ndarray        # phonon Laplacian, off-diagonal entries (site indices)
    ep_cols: jnp.ndarray
    ep_data: jnp.ndarray
    D_e: float                  # quasiparticle diffusivity above the gap (xi^2 / tau_0)
    D_ph: float
    tau_esc: float
    time_scale: float           # Kaplan tau_0 per model time unit
    energy_unit: float          # N_0 (k_B T_c)^2 per 2T energy unit (c T_b xi^2 d per xi^2)
    eps0: object = None         # TDGL epsilon at the bath (None: T_c / T_b - 1)


def _offdiag(L):
    """Off-diagonal (rows, cols, data) of a BCOO Laplacian; the diagonal is rebuilt as minus the row sum."""
    r, c = np.asarray(L.indices[:, 0]), np.asarray(L.indices[:, 1])
    d = np.asarray(L.data)
    keep = r != c
    return r[keep], c[keep], d[keep]


def rect_mesh(nx, ny=1, h=0.5):
    """A rectangular finite-volume grid (for analytic checks): areas h^2, Laplacian with 1/h^2 couplings
    between neighbours (Neumann boundaries). Returns (sites (N, 2), areas (N,), L as BCOO)."""
    from jax.experimental.sparse import BCOO
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    ix, iy = ix.ravel(), iy.ravel()
    idx = lambda i, j: i * ny + j
    rows, cols = [], []
    for i, j in zip(ix, iy):
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= i + di < nx and 0 <= j + dj < ny:
                rows.append(idx(i, j))
                cols.append(idx(i + di, j + dj))
    rows, cols = np.array(rows, dtype=int), np.array(cols, dtype=int)
    N = nx * ny
    deg = np.bincount(rows, minlength=N)
    r = np.concatenate([rows, np.arange(N)])
    c = np.concatenate([cols, np.arange(N)])
    d = np.concatenate([np.full(len(rows), 1 / h**2), -deg / h**2])
    L = BCOO((jnp.asarray(d), jnp.asarray(np.stack([r, c], 1))), shape=(N, N))
    sites = np.stack([ix * h, iy * h], 1).astype(float)
    return sites, np.full(N, h * h), L


def build_mesh(areas, wire, L_e, L_ph, c_ph, contact=None, match: TwoTempMatch = TwoTempMatch(),
               dE=0.25, E_max=16.0, self_consistent_gap=True, eph_power=2.0, eps0=None) -> KineticMesh:
    """areas (N,), wire (N,) bool, L_e: Laplacian whose wire-wire edges carry the electrons (BCOO, e.g.
    tdgl.thermal.thermal_laplacian), L_ph: conductance-weighted phonon Laplacian, c_ph: phonon capacity
    factor per site, contact: (N,) bool, wire sites held at the bath. The 2T match sets the units.
    self_consistent_gap=False freezes the gap at the bath value (exact energy bookkeeping, for tests).
    eph_power: alpha^2 F ~ Omega^n (2 = Debye, the default); the time scale is matched with that law.
    eps0: TDGL's epsilon at the bath (default T_c / T_b - 1; see zerod.epsilon_effective, kinetic.materials)."""
    wire = np.asarray(wire, bool)
    p = Z.KineticParams(dE=dE, E_max=E_max, T_b=match.T_b, ratio_ph_e=match.ratio_ph_e, T_ref=match.T_b,
                        self_consistent_gap=self_consistent_gap, eph_power=eph_power)
    g = Z.make_grid(p)
    idx = np.nonzero(wire)[0]
    loc = -np.ones(len(wire), int)
    loc[idx] = np.arange(len(idx))
    r, c, d = _offdiag(L_e)
    k = wire[r] & wire[c]
    er, ec, ed = loc[r[k]], loc[c[k]], d[k]
    pr, pc, pd = _offdiag(L_ph)
    # units: energy density, time
    lam = (np.pi**2 * match.T_b / 6) * match.T_b / match.C_e0          # kinetic energy per 2T energy unit
    G_kin = _coupling_kaplan(g, p, match.T_b) * match.T_b             # per theta, per Kaplan tau_0
    G_2t = lam * match.C_e0 / match.tau_eph                           # per theta, per TDGL tau_0
    s = G_2t / G_kin
    contact = np.zeros(len(wire), bool) if contact is None else np.asarray(contact, bool)
    return KineticMesh(g, p, jnp.asarray(areas), jnp.asarray(idx), jnp.asarray(contact[idx]), jnp.asarray(c_ph),
                       jnp.asarray(er), jnp.asarray(ec), jnp.asarray(ed), jnp.asarray(pr), jnp.asarray(pc),
                       jnp.asarray(pd), match.kappa_e / match.C_e0, match.kappa_ph / (match.C_e0 * match.ratio_ph_e),
                       match.tau_esc, float(s), float(lam), eps0)


def _coupling_kaplan(g, p, T_b, dT=1e-3):
    """Electron-phonon G = -(dU_qp/dt)/(T_e - T_ph) at T_b, Kaplan units (per T_c, per tau_0)."""
    s = Z.equilibrium(g, T_b + dT, T_ph=T_b)
    df = Z.rhs(g, p, jnp.concatenate([s.f, s.n]))[:g.E.shape[0]]
    w = Z._dos(g, Z.gap_of(g, p, s.f)) * g.dE
    return float(-jnp.sum(w * g.E * df) / dT)


class SpatialState(NamedTuple):
    f: jnp.ndarray      # (Nw, N_E)
    n: jnp.ndarray      # (N, K)
    t: float
    theta_s: object = None   # (Nz, N) substrate temperature (3D, tdgl.thermal.substrate), or None (2D)
    theta_c: object = None   # (Nz_c, N) cover temperature (a stack above the film), or None


class KineticSubstrate(NamedTuple):
    """The 3D substrate under a kinetic film (reuses tdgl.thermal.substrate unchanged).
    The film phonons relax towards n_B(Omega, T_top) of the substrate's top layer at the rate
    g_top / (c_ph,i C_ph0) of the 2T substrate coupling (the same tau_esc ~ C_ph0 / h_K), and the energy
    they release is the substrate's top-layer heat input. Substrate units: the film's (energy c T_b xi^2 d)."""
    prism: object               # tdgl.thermal.substrate.Prism
    params: object              # tdgl.thermal.substrate.SubstrateParams
    C_ph0: float                # 2T film phonon heat capacity at the bath (units c)
    track: object = None        # optional tdgl.thermal.substrate.TrackSegments: the particle's deposit in the layers
    cloud: tuple = (0.6, 0.1, 0.2, 10.0)   # (s0, v, mfp, tau_th) of the track's heat release (track_power)
    nl: object = None           # optional kinetic.stack_nl.NLStack: temperature-dependent c(T), kappa(T) (needed
                                # for track deposits in sub-kelvin glass); params then only carries the geometry


def _stack_g_top(st: KineticSubstrate, th):
    from tdgl.thermal.substrate import _vertical_g
    if st.nl is not None:
        from . import stack_nl as SNL
        return SNL.g_top(st.nl, th)
    return _vertical_g(st.prism, st.params)[2]


def _stack_step(st: KineticSubstrate, th, dt, power):
    from tdgl.thermal.substrate import substrate_step
    if st.nl is not None:
        from . import stack_nl as SNL
        return SNL.step(st.nl, th, dt, power)
    return substrate_step(th, dt, st.prism, st.params, power=power, tol=1e-13, maxiter=5000)


def stack_energy(st: KineticSubstrate, th):
    """Excess energy of a stack (film units)."""
    from tdgl.thermal.substrate import excess_energy
    if st.nl is not None:
        from . import stack_nl as SNL
        return SNL.energy(st.nl, th)
    return excess_energy(th, st.prism, st.params)


def with_substrate(m: "KineticMesh", s: "SpatialState", sub: KineticSubstrate,
                   cover: KineticSubstrate = None) -> "SpatialState":
    """Attach a substrate (and optionally a cover above the film) at the bath temperature (theta = 1)."""
    N = m.areas.shape[0]
    s = s._replace(theta_s=jnp.ones((sub.prism.dz.shape[0], N)))
    if cover is not None:
        s = s._replace(theta_c=jnp.ones((cover.prism.dz.shape[0], N)))
    return s


def substrate_energy(m: "KineticMesh", s: "SpatialState", sub: KineticSubstrate):
    """Substrate excess energy in kinetic units (x xi^2), comparable with `energies`."""
    return m.energy_unit * stack_energy(sub, s.theta_s)


def _escape_to_substrate(m: "KineticMesh", n, theta_s, dt, sub: KineticSubstrate, t=None):
    """Film phonons -> substrate top: exact exponential relaxation per site towards n_B(T_top), then a
    backward-Euler substrate step with the released energy as its top-layer input. Returns (n, theta_s,
    released energy per site in substrate units)."""
    g = m.g
    g_top = _stack_g_top(sub, theta_s)
    T_top = m.p.T_b * theta_s[0]
    nB = Z.bose(g.Om[None, :], T_top[:, None])
    rate = g_top / (m.c_ph * sub.C_ph0)                                   # per model time, per site
    n_new = nB + (n - nB) * jnp.exp(-dt * rate)[:, None]
    wp = g.beta * g.Om**2 * g.dE
    released = m.areas * m.c_ph * jnp.sum(wp * g.Om * (n - n_new), axis=1) / m.energy_unit
    power = jnp.zeros_like(theta_s).at[0].set(released / dt)
    if t is not None and sub.track is not None:
        power = power + _track_power(sub, t, dt)
    theta_s = _stack_step(sub, theta_s, dt, power)
    return n_new, theta_s, released


def _track_power(sub: KineticSubstrate, t, dt):
    from tdgl.thermal.substrate import track_power
    s0, v, mfp, tau_th = sub.cloud
    return track_power(sub.track, sub.prism, t, dt, s0=s0, v=v, mfp=mfp, tau_th=tau_th)


def _escape_two_sided(m: "KineticMesh", n, theta_s, theta_c, t, dt, sub: KineticSubstrate,
                      cover: KineticSubstrate):
    """Film phonons relaxing towards two reservoirs at once (substrate below, cover above), each at its own
    rate r_k = g_top,k / (c_ph C_ph0) and top-layer temperature: exact for the linear relaxation,
      n(t) = n_eq + (n - n_eq) e^(-R t),  R = r_s + r_c,  n_eq = (r_s n_B(T_s) + r_c n_B(T_c)) / R,
    and the energy each reservoir receives is the exact integral r_k (n - n_B,k) over the step, so the two
    shares add up to the film's loss exactly. Each stack then takes a backward-Euler step with its share (and
    its track power, if any) as input. Returns (n, theta_s, theta_c)."""
    g = m.g
    wp = g.beta * g.Om**2 * g.dE
    rates, nBs = [], []
    for st, th in ((sub, theta_s), (cover, theta_c)):
        rates.append(_stack_g_top(st, th) / (m.c_ph * st.C_ph0))
        nBs.append(Z.bose(g.Om[None, :], (m.p.T_b * th[0])[:, None]))
    R = rates[0] + rates[1]
    n_eq = (rates[0][:, None] * nBs[0] + rates[1][:, None] * nBs[1]) / R[:, None]
    e = jnp.exp(-dt * R)[:, None]
    n_new = n_eq + (n - n_eq) * e
    avg = (n - n_eq) * (1.0 - e) / R[:, None]                 # integral of (n - n_eq) over the step
    out = []
    for k, (st, th) in enumerate(((sub, theta_s), (cover, theta_c))):
        flux = rates[k][:, None] * (avg + (n_eq - nBs[k]) * dt)
        released = m.areas * m.c_ph * jnp.sum(wp * g.Om * flux, axis=1) / m.energy_unit
        power = jnp.zeros_like(th).at[0].set(released / dt)
        if st.track is not None:
            power = power + _track_power(st, t, dt)
        out.append(_stack_step(st, th, dt, power))
    return n_new, out[0], out[1]


def equilibrium(m: KineticMesh) -> SpatialState:
    s = Z.equilibrium(m.g, m.p.T_b)
    return SpatialState(jnp.tile(s.f, (m.wire_idx.shape[0], 1)), jnp.tile(s.n, (m.areas.shape[0], 1)), 0.0)


def gaps(m: KineticMesh, f):
    return jax.vmap(lambda x: Z.gap_of(m.g, m.p, x))(f)


def epsilon_sites(m: KineticMesh, f, eps_oxide=1.0):
    """eps_eff on every site (the TDGL input): kinetic on the wire, eps_oxide elsewhere."""
    e_w = jax.vmap(lambda x: Z.epsilon_effective(m.g, x, m.p.T_b, m.eps0))(f)
    return jnp.full(m.areas.shape[0], eps_oxide).at[m.wire_idx].set(e_w)


def energies(m: KineticMesh, s: SpatialState, delta_w=None):
    """Area-integrated quasiparticle and phonon energies (kinetic units x xi^2)."""
    delta_w = gaps(m, s.f) if delta_w is None else delta_w
    rho = jax.vmap(lambda d: Z._dos(m.g, d))(delta_w)
    a_w = m.areas[m.wire_idx]
    U_qp = jnp.sum(a_w * jnp.sum(rho * m.g.dE * m.g.E * s.f, axis=1))
    wp = m.g.beta * m.g.Om**2 * m.g.dE
    U_ph = jnp.sum(m.areas * m.c_ph * jnp.sum(wp * m.g.Om * s.n, axis=1))
    return U_qp, U_ph


# ── loads ───────────────────────────────────────────────────────────────────

def inject_energy(m: KineticMesh, s: SpatialState, q, spectrum="athermal", E0=8.0, width=1.0,
                  delta_w=None):
    """Add energy density q (N,) (kinetic units, per area) as an electron-channel deposit: on wire sites
    into the quasiparticles ('athermal': Gaussian at E0; 'thermal': raise f to the Fermi function holding
    the extra energy, the 2T assumption), on oxide sites into the phonons (thermal spectrum at the local
    phonon energy). Returns the new state."""
    g = m.g
    delta_w = gaps(m, s.f) if delta_w is None else delta_w
    q = jnp.asarray(q)
    qw = q[m.wire_idx]
    if spectrum == "athermal":
        def add(f, d, e):
            w = Z._dos(g, d) * g.dE
            shape = jnp.exp(-0.5 * ((g.E - E0) / width) ** 2) * (w > 0)
            dN = shape / jnp.sum(shape * g.E) * e
            return jnp.minimum(f + dN / jnp.maximum(w, 1e-30), 1.0)
        f = jax.vmap(add)(s.f, delta_w, qw)
    else:
        f = jax.vmap(lambda f, d, e: _thermal_raise(g, f, d, e))(s.f, delta_w, qw)
    # phonons on non-wire sites: thermal raise of the phonon gas
    wp = g.beta * g.Om**2 * g.dE
    oxide = jnp.ones(m.areas.shape[0], bool).at[m.wire_idx].set(False)
    qo = jnp.where(oxide, q, 0.0) / m.c_ph
    n = jax.vmap(lambda n, e: _thermal_raise_ph(g, n, e, wp))(s.n, qo)
    return s._replace(f=f, n=n)


def _thermal_raise(g, f, delta, e, iters=50):
    """f -> Fermi(T*) with sum w E (f* - f) = e (bisection on T*); unchanged where e = 0."""
    w = Z._dos(g, delta) * g.dE
    U = jnp.sum(w * g.E * f)

    def body(_, b):
        lo, hi = b
        mid = 0.5 * (lo + hi)
        Um = jnp.sum(w * g.E * Z.fermi(g.E, mid))
        return jnp.where(Um < U + e, mid, lo), jnp.where(Um < U + e, hi, mid)
    lo, hi = jax.lax.fori_loop(0, iters, body, (0.01, 30.0))
    return jnp.where(e > 0, Z.fermi(g.E, 0.5 * (lo + hi)), f)


def _thermal_raise_ph(g, n, e, wp, iters=50):
    U = jnp.sum(wp * g.Om * n)

    def body(_, b):
        lo, hi = b
        mid = 0.5 * (lo + hi)
        Um = jnp.sum(wp * g.Om * Z.bose(g.Om, mid))
        return jnp.where(Um < U + e, mid, lo), jnp.where(Um < U + e, hi, mid)
    lo, hi = jax.lax.fori_loop(0, iters, body, (0.01, 30.0))
    return jnp.where(e > 0, Z.bose(g.Om, 0.5 * (lo + hi)), n)


def joule_heat(m: KineticMesh, f, delta_w, P_w, dt, n_sub_max=64):
    """Joule heating of the quasiparticles: number-conserving diffusion of f in energy,
    rho df/dt = d/dE (a df/dE) (normal-metal field heating), with particle-hole mirror f(-E) = 1 - f(E)
    at E = 0 and no flux into empty (sub-gap) bins; `a` per site so that the energy rate is exactly
    P_w (kinetic units per area per model time). Explicit with sub-steps."""
    g = m.g
    dE = g.dE

    def one(f, d, P):
        rho = Z._dos(g, d)
        has = rho > 1e-12
        open_face = has[1:] & has[:-1]

        def fluxes(f):                     # F_{i+1/2} / a, i = -1 .. N-1 (top: zero flux)
            inner = jnp.where(open_face, -(f[1:] - f[:-1]) / dE, 0.0)
            bottom = jnp.where(has[0], -(f[0] - (1 - f[0])) / dE, 0.0)
            return jnp.concatenate([bottom[None], inner, jnp.zeros(1)])

        def rate(f):                       # d f / dt per unit a
            F = fluxes(f)
            return jnp.where(has, -(F[1:] - F[:-1]) / (jnp.maximum(rho, 1e-12) * dE), 0.0)
        r0 = rate(f)
        per_a = jnp.sum(rho * dE * g.E * r0)                       # energy rate per unit a
        a = jnp.where(per_a > 1e-14, P / jnp.maximum(per_a, 1e-14), 0.0)
        n_sub = jnp.clip(jnp.ceil(4 * a * dt / (dE**2 * jnp.min(jnp.where(has, rho, 1e9)))), 1, n_sub_max)

        def body(k, f):
            return jnp.where(k < n_sub, f + (dt / n_sub) * a * rate(f), f)
        f1 = jax.lax.fori_loop(0, n_sub_max, body, f)
        # exact energy: rescale the change to hit P dt (the explicit sub-steps drift by O(dt))
        dU = jnp.sum(rho * dE * g.E * (f1 - f))
        return jnp.clip(f + (f1 - f) * jnp.where(jnp.abs(dU) > 1e-14, P * dt / dU, 0.0), 0.0, 1.0)
    return jax.vmap(one)(f, delta_w, P_w)


# ── collisions, diffusion, escape ───────────────────────────────────────────

def collision_strategy():
    """How the per-site collision step is spread: 'gpu' (batches of KINETIC_GPU_BATCH sites), 'pmap' (several CPU host
    devices, from runtime_options --threads), or 'serial' (batches of 64 sites, one device)."""
    if jax.default_backend() == "gpu":
        return "gpu"
    return "pmap" if jax.local_device_count() > 1 else "serial"


def _collision_step(m: KineticMesh):
    step = Z._step_factory(m.g, m.p)
    N = m.g.E.shape[0]
    how = collision_strategy()
    ndev = jax.local_device_count()

    def run_serial(f, n_w, dt_kaplan):
        x = jnp.concatenate([f, n_w], axis=1)
        x = jax.lax.map(lambda xi: step(xi, dt_kaplan), x, batch_size=64)
        return x[:, :N], x[:, N:]

    # GPU: sites in batches (each site carries a dense (N_E + N_Om)^2 Jacobian, ~0.4 MB for 75 + 149 bins, so
    # all of a wide strip's ~2e4 wire sites at once would need ~8 GB). KINETIC_GPU_BATCH sets the batch size.
    import os
    gpu_batch = int(os.environ.get("KINETIC_GPU_BATCH", "2048"))

    def run_gpu(f, n_w, dt_kaplan):
        x = jnp.concatenate([f, n_w], axis=1)
        x = jax.lax.map(lambda xi: step(xi, dt_kaplan), x, batch_size=min(gpu_batch, x.shape[0]))
        return x[:, :N], x[:, N:]

    par = jax.pmap(lambda xs, dt: jax.lax.map(lambda xi: step(xi, dt), xs, batch_size=32), in_axes=(0, None))

    def run_pmap(f, n_w, dt_kaplan):
        x = jnp.concatenate([f, n_w], axis=1)
        nw = x.shape[0]
        per = -(-nw // ndev)
        pad = per * ndev - nw
        xp = jnp.concatenate([x, jnp.repeat(x[-1:], pad, axis=0)]) if pad else x   # pad with a real site
        # through the host: pmap rejects inputs already committed to another sharding (small: N_w x 191 floats)
        y = par(np.asarray(xp).reshape(ndev, per, -1), dt_kaplan)
        y = jnp.asarray(np.asarray(y).reshape(ndev * per, -1)[:nw])
        return y[:, :N], y[:, N:]
    return {"serial": run_serial, "gpu": run_gpu, "pmap": run_pmap}[how]


def _spmv(rows, cols, data, v, n):
    return jax.ops.segment_sum(data * v[cols], rows, num_segments=n)


def diffuse_qp(m: KineticMesh, f, delta_w, dt, tol=1e-13):
    """Implicit quasiparticle diffusion per energy bin on the wire subgraph:
    a_i rho_i (f' - f)/dt = D_e sum_j a_i L_ij o_ij (f'_j - f'_i), o_ij = 1 if E above both gaps."""
    g = m.g
    nw = m.wire_idx.shape[0]
    a = m.areas[m.wire_idx]
    rho = jax.vmap(lambda d: Z._dos(g, d))(delta_w)             # (Nw, N_E)
    r, c, L = m.ew_rows, m.ew_cols, m.ew_data

    def per_bin(fb, rb, Eb):
        has = rb > 1e-12
        o = (has[r] & has[c]).astype(fb.dtype)
        w = a[r] * L * o * m.D_e                                 # symmetric conductances
        cap = a * jnp.maximum(rb, 1e-12) / dt

        def A(v):
            return cap * v - (_spmv(r, c, w, v, nw) - jax.ops.segment_sum(w, r, num_segments=nw) * v)
        diag = cap + jax.ops.segment_sum(w, r, num_segments=nw)
        x, _ = cg(A, cap * fb, x0=fb, tol=tol, M=lambda v: v / diag)
        return jnp.where(has, x, fb)
    # batch over axis 0 (cg's device_put rejects mixed batch axes for b and x0)
    return jax.vmap(per_bin)(f.T, rho.T, g.E).T


def diffuse_ph(m: KineticMesh, n, dt, tol=1e-13):
    """Implicit phonon diffusion per frequency bin: a_i c_i (n' - n)/dt = D_ph sum_j a_i L_ij (n'_j - n'_i)."""
    N = m.areas.shape[0]
    r, c = m.ep_rows, m.ep_cols
    w = m.areas[r] * m.ep_data * m.D_ph
    cap = m.areas * m.c_ph / dt
    diag = cap + jax.ops.segment_sum(w, r, num_segments=N)

    def A(v):
        return cap * v - (_spmv(r, c, w, v, N) - jax.ops.segment_sum(w, r, num_segments=N) * v)

    def per_bin(nb):
        x, _ = cg(A, cap * nb, x0=nb, tol=tol, M=lambda v: v / diag)
        return x
    return jax.vmap(per_bin)(n.T).T


def make_stepper(m: KineticMesh, collisions=True, diffusion=True, escape=True, contacts=True,
                 substrate: KineticSubstrate = None, tau_ee0=None, ee_power=1.0, cover: KineticSubstrate = None):
    """Returns step(state, dt, q_load (N,) or None, P_joule_w (Nw,) or None, spectrum kwargs) -> state.
    substrate: a KineticSubstrate (3D): escape goes into it instead of to the fixed bath; the state must
    carry theta_s (`with_substrate`). Its optional track deposits along the particle path (track_power).
    cover: a second KineticSubstrate above the film (needs substrate): the phonons escape into both at
    once (_escape_two_sided, exact split); the state carries theta_c (`with_substrate(..., cover=)`).
    tau_ee0: electron-electron scattering time at E = k_B T_c, in model (TDGL tau_0) time; None = off.
    tau_ee(E) = tau_ee0 (k_B T_c / E)^ee_power (zerod.ee_relax), applied before the collisions."""
    coll = _collision_step(m)
    if collision_strategy() != "pmap":                 # pmap compiles itself; the others are jitted whole
        coll = jax.jit(coll)
    nb = Z.bose(m.g.Om, m.p.T_b)
    fb = Z.fermi(m.g.E, m.p.T_b)
    j_gaps = jax.jit(lambda f: gaps(m, f))
    j_joule = jax.jit(lambda f, d, P, dt: joule_heat(m, f, d, P, dt))
    j_dqp = jax.jit(lambda f, d, dt: diffuse_qp(m, f, d, dt))
    j_dph = jax.jit(lambda n, dt: diffuse_ph(m, n, dt))
    j_sub = None if substrate is None else jax.jit(
        lambda n, th, t, dt: _escape_to_substrate(m, n, th, dt, substrate, t))
    j_two = None if cover is None else jax.jit(
        lambda n, ths, thc, t, dt: _escape_two_sided(m, n, ths, thc, t, dt, substrate, cover))
    j_ee = None if tau_ee0 is None else jax.jit(
        lambda f, d, dt: jax.vmap(lambda ff, dd: Z.ee_relax(m.g, ff, dd, dt, tau_ee0, ee_power))(f, d))
    j_inject = {}

    def inject(f, n, q, d, spectrum, E0, width):
        key = (spectrum, float(E0), float(width))
        if key not in j_inject:
            j_inject[key] = jax.jit(lambda f, n, q, d: inject_energy(m, SpatialState(f, n, 0.0), q, spectrum,
                                                                       E0, width, d)[:2])
        return j_inject[key](f, n, q, d)

    def step(s: SpatialState, dt, q=None, P_w=None, spectrum="athermal", E0=8.0, width=1.0):
        f, n = s.f, s.n
        d = j_gaps(f)
        if q is not None:
            f, n = inject(f, n, jnp.asarray(q), d, spectrum, E0, width)
            d = j_gaps(f)
        if P_w is not None:
            f = j_joule(f, d, jnp.asarray(P_w), dt)
        if j_ee is not None:
            f = j_ee(f, d, dt)
        if collisions:
            fw, nw = coll(f, n[m.wire_idx], dt * m.time_scale)
            f, n = fw, n.at[m.wire_idx].set(nw)
            d = j_gaps(f)
        if diffusion:
            f = j_dqp(f, d, dt)
            n = j_dph(n, dt)
        theta_s, theta_c = s.theta_s, s.theta_c
        if escape and cover is not None:
            n, theta_s, theta_c = j_two(n, theta_s, theta_c, s.t, dt)
        elif escape and substrate is not None:
            n, theta_s, _ = j_sub(n, theta_s, s.t, dt)
        elif escape and np.isfinite(m.tau_esc):
            n = nb + (n - nb) * jnp.exp(-dt / m.tau_esc)
        if contacts:
            f = jnp.where(m.contact_w[:, None], fb[None, :], f)
        return SpatialState(f, n, s.t + dt, theta_s, theta_c)
    return step
