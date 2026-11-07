"""
zerod.py — 0D kinetic model (KINETIC_ROADMAP.md, phase K1)
==========================================================
A uniform superconducting film described by

  f(E)      quasiparticle occupation, E >= Delta (both branches, one f)
  n(Omega)  phonon occupation
  Delta     BCS gap, self-consistent with f

Units: energies in k_B T_c, time in Kaplan's tau_0 (the electron-phonon time
of the material, Kaplan et al. 1976), densities in N_0 (k_B T_c)^... so that a
normal-metal electron gas at temperature T holds U_e = pi^2 T^2 / 12.

Collision integrals (Chang & Scalapino 1977; Kaplan et al. 1976), with
alpha^2 F(Omega) ~ Omega^2 and C_-/+ = 1 -/+ Delta^2 / (E E'):

  scattering     E + Omega <-> E'      (E' = E + Omega)
  recombination  E + E' <-> Omega       (2 qp <-> 1 phonon, Omega >= 2 Delta)

Each process has ONE rate W (per unit volume), shared by every particle it
involves, so the phonon equation is not an independent model:

  w_e(i)  df_i/dt  = - sum (W leaving state i) + sum (W entering i)
  w_ph(k) dn_k/dt  = (phonons created) - (absorbed) - w_ph(k) (n_k - n_B) / tau_esc

with state weights w_e(i) = rho_i dE (BCS density of states, bin-averaged) and
w_ph(k) = beta Omega_k^2 dE (Debye). beta is fixed by the ratio C_ph / C_e at
T_ref, the same parameter as the 2T model's `ratio_ph_e`.

Grids: E_i = (i + 1/2) dE, Omega_k = k dE. Then E_j - E_i and E_i + E_j are
exactly phonon-grid energies, so energy conservation and detailed balance hold
exactly in the discrete equations (tests).

Gap (BCS, cutoff-free form): Delta = Delta_0 exp(-2 I),
I = int f(E) / sqrt(E^2 - Delta^2) dE, Delta_0 = pi e^-gamma k_B T_c = 1.764.

Time stepping: linearly implicit (Rosenbrock-Euler) steps with the full
Jacobian (jax.jacfwd): stiff collision rates (up to ~E_max^3 / tau_0) are
stable at any step; the gap is updated inside the right-hand side with an
implicit-function derivative.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

EULER_GAMMA = 0.5772156649015329
DELTA0 = float(np.pi * np.exp(-EULER_GAMMA))     # BCS gap at T = 0, in k_B T_c


@dataclass(frozen=True)
class KineticParams:
    dE: float = 0.1             # energy bin (k_B T_c); resolve the gap edge: dE << Delta
    E_max: float = 15.0         # quasiparticle grid top (k_B T_c); phonons reach 2 E_max. Must exceed the
                                # injected energies and ~5x the hottest electron temperature (truncated tail)
    T_b: float = 0.5            # bath temperature (T_c)
    ratio_ph_e: float = 4.0     # C_ph / C_e (normal state) at T_ref: sets the phonon density of states
    T_ref: float = 0.5
    tau_esc: float = float("inf")   # phonon escape to the bath (tau_0); inf = closed film
    self_consistent_gap: bool = True
    eph_power: float = 2.0      # alpha^2 F ~ Omega^n: 2 = Debye (Kaplan); n = p - 1 for tau_eph ~ T^-p (materials.py)


class Grid(NamedTuple):
    E: jnp.ndarray          # (N,) quasiparticle bin centres
    Om: jnp.ndarray         # (K,) phonon energies k dE, k = 1..K
    beta: float             # phonon density-of-states weight
    s_i: jnp.ndarray        # scattering: i < j, phonon index k = j - i - 1 (0-based)
    s_j: jnp.ndarray
    s_k: jnp.ndarray
    r_i: jnp.ndarray        # recombination: ordered (i, j), phonon index k = i + j (0-based, Omega = (i+j+1) dE)
    r_j: jnp.ndarray
    r_k: jnp.ndarray
    dE: float
    eph_power: float = 2.0  # alpha^2 F ~ Omega^eph_power (2: Debye)


class KineticState(NamedTuple):
    f: jnp.ndarray
    n: jnp.ndarray
    t: float


def make_grid(p: KineticParams) -> Grid:
    N = int(round(p.E_max / p.dE))
    E = (np.arange(N) + 0.5) * p.dE
    K = 2 * N - 1
    Om = np.arange(1, K + 1) * p.dE
    i, j = np.triu_indices(N, k=1)
    ri, rj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    ri, rj = ri.ravel(), rj.ravel()
    # beta from C_ph / C_e at T_ref: C_e = pi^2 T / 6, C_ph = 4 beta pi^4 T^3 / 15
    beta = p.ratio_ph_e * (np.pi**2 * p.T_ref / 6) / (4 * np.pi**4 * p.T_ref**3 / 15)
    return Grid(jnp.asarray(E), jnp.asarray(Om), float(beta), jnp.asarray(i), jnp.asarray(j),
                jnp.asarray(j - i - 1), jnp.asarray(ri), jnp.asarray(rj), jnp.asarray(ri + rj), float(p.dE),
                float(p.eph_power))


# ── density of states and the gap ───────────────────────────────────────────

def _dos(g: Grid, delta):
    """Bin-averaged BCS density of states rho = E / sqrt(E^2 - Delta^2) (0 below the gap)."""
    lo, hi = g.E - g.dE / 2, g.E + g.dE / 2

    def s(x):                                    # sqrt(x^2 - Delta^2) above the gap, 0 below; NaN-safe gradient
        a = x * x - delta * delta
        return jnp.where(a > 0, jnp.sqrt(jnp.where(a > 0, a, 1.0)), 0.0)
    return (s(hi) - s(lo)) / g.dE


def _inv_sqrt_avg(g: Grid, delta):
    """Bin average of 1 / sqrt(E^2 - Delta^2) above the gap (acosh is its primitive)."""
    lo, hi = g.E - g.dE / 2, g.E + g.dE / 2
    d = jnp.maximum(delta, 1e-12)

    def a(x):                                    # acosh(x / Delta) above the gap, 0 below; NaN-safe gradient
        r = x / d
        return jnp.where(r > 1, jnp.arccosh(jnp.where(r > 1, r, 2.0)), 0.0)
    return (a(hi) - a(lo)) / g.dE


def _gap_residual(g: Grid, f, delta):
    """h(Delta) = ln(Delta / Delta_0) + 2 int f / sqrt(E^2 - Delta^2) dE; the gap is its root."""
    return jnp.log(delta / DELTA0) + 2.0 * jnp.sum(f * _inv_sqrt_avg(g, delta)) * g.dE


def _linearized_pairing(g: Grid, f):
    """L[f] = int (1 - 2 f - tanh(E / 2)) / E dE: > 0 iff a gap exists; = ln(T_c / T) in equilibrium."""
    return jnp.sum((1.0 - 2.0 * f - jnp.tanh(g.E / 2.0)) / g.E) * g.dE


def gap_from_f(g: Grid, f):
    """Self-consistent BCS gap for the distribution f (0 if L[f] <= 0). Bisection on ln Delta for
    robustness, then one Newton step so that the derivative is the implicit-function one."""
    lo0, hi0 = jnp.log(1e-6), jnp.log(DELTA0)
    fs = jax.lax.stop_gradient(f)

    def body(_, b):
        lo, hi = b
        mid = 0.5 * (lo + hi)
        up = _gap_residual(g, fs, jnp.exp(mid)) < 0          # residual < 0: root above
        return jnp.where(up, mid, lo), jnp.where(up, hi, mid)
    lo, hi = jax.lax.fori_loop(0, 60, body, (lo0, hi0))
    d0 = jnp.exp(0.5 * (lo + hi))
    h, dh = jax.value_and_grad(lambda d: _gap_residual(g, f, d))(d0)
    delta = d0 - h / dh
    return jnp.where(_linearized_pairing(g, fs) > 0, jnp.maximum(delta, 0.0), 0.0)


def bcs_gap(T, n_quad=4000, E_cut=60.0):
    """Reference equilibrium BCS gap Delta(T) (k_B T_c) from the continuous gap equation (numpy, for tests)."""
    if T >= 1.0:
        return 0.0
    from scipy.optimize import brentq
    from scipy.special import expit

    def h(d):
        # int_d^inf f(E)/sqrt(E^2 - d^2) dE with E = d cosh u
        u = np.linspace(0.0, np.arccosh(E_cut / d), n_quad)
        integrand = expit(-d * np.cosh(u) / T)
        return np.log(d / DELTA0) + 2.0 * np.trapezoid(integrand, u)
    return brentq(h, 1e-8, DELTA0)


# ── equilibrium, sources ────────────────────────────────────────────────────

def fermi(E, T):
    return 1.0 / (jnp.exp(E / T) + 1.0)


def bose(Om, T):
    return 1.0 / jnp.expm1(Om / T)


def equilibrium(g: Grid, T, T_ph=None) -> KineticState:
    """Thermal state: f Fermi at T, n Bose at T_ph (default T)."""
    T_ph = T if T_ph is None else T_ph
    return KineticState(fermi(g.E, T), bose(g.Om, T_ph), 0.0)


def inject(g: Grid, s: KineticState, energy, E0, width, channel="electrons", p: KineticParams = None):
    """Add an energy density `energy` (units N_0 (k_B T_c)^2) as a Gaussian spectrum centred at E0
    (k_B T_c) into the quasiparticles ("electrons") or the phonons. Instantaneous, at s.t."""
    if channel == "electrons":
        delta = gap_from_f(g, s.f)
        w = _dos(g, delta) * g.dE
        shape = jnp.exp(-0.5 * ((g.E - E0) / width) ** 2) * (w > 0)
        dN = shape / jnp.sum(shape * g.E) * energy                 # particles per bin
        f = s.f + dN / jnp.maximum(w, 1e-30)
        assert float(jnp.max(f)) <= 1.0, "injection overfills the quasiparticle states: spread it or lower it"
        return s._replace(f=f)
    w = g.beta * g.Om**2 * g.dE
    shape = jnp.exp(-0.5 * ((g.Om - E0) / width) ** 2)
    dN = shape / jnp.sum(shape * g.Om) * energy
    return s._replace(n=s.n + dN / w)


# ── collision integrals ─────────────────────────────────────────────────────

def _rates(g: Grid, f, n, delta):
    """Net process rates W (per unit volume, units N_0 k_B T_c / tau_0): scattering W_s (i -> j upward,
    absorbing phonon k) and recombination W_r (ordered pair i, j -> phonon k)."""
    rho = _dos(g, delta)
    d2 = delta * delta
    E = g.E
    # scattering
    i, j, k = g.s_i, g.s_j, g.s_k
    Om = g.Om[k]
    cm = jnp.maximum(1.0 - d2 / (E[i] * E[j]), 0.0)
    a2F = Om**g.eph_power                                          # alpha^2 F (Debye: Omega^2)
    Ws = g.dE**2 * a2F * rho[i] * rho[j] * cm * (f[i] * (1 - f[j]) * n[k] - (1 - f[i]) * f[j] * (n[k] + 1))
    # recombination / pair breaking
    i, j, k = g.r_i, g.r_j, g.r_k
    Om = g.Om[k]
    cp = 1.0 + d2 / (E[i] * E[j])
    Wr = g.dE**2 * Om**g.eph_power * rho[i] * rho[j] * cp * (f[i] * f[j] * (n[k] + 1) - (1 - f[i]) * (1 - f[j]) * n[k])
    return Ws, Wr, rho


def gap_of(g: Grid, p: KineticParams, f):
    """The gap the run uses: self-consistent with f, or frozen at the bath value."""
    return gap_from_f(g, f) if p.self_consistent_gap else gap_from_f(g, fermi(g.E, p.T_b))


def rhs(g: Grid, p: KineticParams, x):
    """d(f, n)/dt for the stacked state x = [f, n]."""
    N = g.E.shape[0]
    f, n = x[:N], x[N:]
    Ws, Wr, rho = _rates(g, f, n, gap_of(g, p, f))
    K = g.Om.shape[0]
    seg = jax.ops.segment_sum
    # electrons: number change per bin
    dNe = -seg(Ws, g.s_i, N) + seg(Ws, g.s_j, N) - seg(Wr, g.r_i, N)
    we = rho * g.dE
    df = jnp.where(we > 1e-14, dNe / jnp.maximum(we, 1e-14), 0.0)
    # phonons: absorbed in scattering, created by recombination (each event counted twice in the ordered sum)
    dNp = -seg(Ws, g.s_k, K) + 0.5 * seg(Wr, g.r_k, K)
    wp = g.beta * g.Om**2 * g.dE
    dn = dNp / wp
    if np.isfinite(p.tau_esc):
        dn = dn - (n - bose(g.Om, p.T_b)) / p.tau_esc
    return jnp.concatenate([df, dn])


def recombination_rate(g: Grid, s: KineticState, i):
    """1 / tau_r of a quasiparticle in bin i (out-rate by recombination only), units 1/tau_0."""
    delta = gap_from_f(g, s.f)
    rho = _dos(g, delta)
    E = g.E
    k = i + jnp.arange(E.shape[0])                 # partner j, phonon index i + j
    Om = g.Om[k]
    cp = 1.0 + delta**2 / (E[i] * E)
    return jnp.sum(g.dE * Om**g.eph_power * rho * cp * s.f * (s.n[k] + 1))


# ── electron-electron scattering (relaxation-time form) ─────────────────────

def ee_relax(g: Grid, f, delta, dt, tau_ee0, p=1.0, iters=60):
    """Electron-electron scattering in relaxation-time form, applied exactly over dt:

        f <- f* + (f - f*) exp(-dt / tau_ee(E)),   tau_ee(E) = tau_ee0 (k_B T_c / E)^p,

    with f* = f_FD(T*) and T* chosen (bisection) so that the quasiparticle energy sum_i w_i E_i f_i is
    unchanged: energy is conserved exactly; the quasiparticle number is not (hot electrons break pairs,
    the cascade's multiplication). tau_ee0 and dt in the same time unit. Equilibrium (f = f_FD(T)) is a
    fixed point (T* = T). p = 1: the energy dependence of a disordered film."""
    w = _dos(g, delta) * g.dE
    keep = jnp.exp(-dt / (tau_ee0 * (1.0 / g.E) ** p))          # (k_B T_c / E)^p with E in k_B T_c
    target = jnp.sum(w * g.E * f * (1.0 - keep))

    def body(_, b):
        lo, hi = b
        mid = 0.5 * (lo + hi)
        U = jnp.sum(w * g.E * fermi(g.E, mid) * (1.0 - keep))
        return jnp.where(U < target, mid, lo), jnp.where(U < target, hi, mid)
    lo, hi = jax.lax.fori_loop(0, iters, body, (1e-3, 50.0))
    f_star = fermi(g.E, 0.5 * (lo + hi))
    return jnp.where(w > 0, f_star + (f - f_star) * keep, f)


# ── time stepping ───────────────────────────────────────────────────────────

def _step_factory(g: Grid, p: KineticParams):
    F = lambda x: rhs(g, p, x)
    J = jax.jacfwd(F)
    N = g.E.shape[0]

    @jax.jit
    def step(x, dt):
        A = jnp.eye(x.shape[0]) - dt * J(x)
        x = x + dt * jnp.linalg.solve(A, F(x))
        return jnp.concatenate([jnp.clip(x[:N], 0.0, 1.0), jnp.maximum(x[N:], 0.0)])
    return step


def evolve(g: Grid, p: KineticParams, s: KineticState, t_end, dt0=1e-3, dt_max=1.0, growth=1.05,
           n_out=200):
    """Integrate to t_end with steps growing geometrically from dt0 (fast collisions first) up to dt_max.
    Returns the final state and a record of (t, f, n) at ~n_out log-spaced times."""
    step = _step_factory(g, p)
    x = jnp.concatenate([s.f, s.n])
    t, dt = float(s.t), float(dt0)
    out_t = np.unique(np.geomspace(max(dt0, 1e-6), t_end, n_out))
    rec_t, rec_f, rec_n = [t], [np.asarray(s.f)], [np.asarray(s.n)]
    nxt = 0
    while t < t_end - 1e-12:
        h = min(dt, t_end - t)
        x = step(x, h)
        t += h
        dt = min(dt * growth, dt_max)
        while nxt < len(out_t) and t >= out_t[nxt] - 1e-12:
            rec_t.append(t)
            rec_f.append(np.asarray(x[:g.E.shape[0]]))
            rec_n.append(np.asarray(x[g.E.shape[0]:]))
            nxt += 1
    N = g.E.shape[0]
    return KineticState(x[:N], x[N:], t), dict(t=np.array(rec_t), f=np.array(rec_f), n=np.array(rec_n))


# ── what TDGL needs, and diagnostics ────────────────────────────────────────

def epsilon_effective(g: Grid, f, T_b, eps0=None):
    """epsilon for the TDGL equation from the distribution f, normalised like the existing model:
    with a gap, eps0 (Delta[f] / Delta_eq(T_b))^2 (the BCS option of tdgl.thermal.hightemp);
    gapless, exp(L[f]) - 1 (= T_c / T - 1, the default GL form, for a thermal f).
    Continuous at the gap closing (both -> 0).
    eps0: the TDGL value at the bath; default T_c / T_b - 1. For T_b < T_c / 2 (e.g. WSi at its operating
    temperature) that exceeds TDGL's bound epsilon <= 1; pass eps0 = 1 to keep TDGL in range, the kinetic gap
    then carrying the low-temperature physics (TDGL sees the relative suppression (Delta / Delta_b)^2)."""
    eps0 = 1.0 / T_b - 1.0 if eps0 is None else eps0
    delta = gap_from_f(g, f)
    delta_b = gap_from_f(g, fermi(g.E, T_b))
    gapless = jnp.exp(_linearized_pairing(g, f)) - 1.0
    return jnp.where(delta > 0, eps0 * (delta / delta_b) ** 2, jnp.minimum(gapless, 0.0))


def theta_effective(g: Grid, f, T_b, eps0=None):
    """The theta = T / T_b that gives the same epsilon in the existing TDGL thermal interface
    (eps = (1 + eps0) / theta - 1, i.e. tdgl's default GL form): theta = (1 + eps0) / (1 + eps)."""
    eps0 = 1.0 / T_b - 1.0 if eps0 is None else eps0
    return (1.0 + eps0) / (1.0 + epsilon_effective(g, f, T_b, eps0))


def diagnostics(g: Grid, f, n, delta=None):
    """Gap, quasiparticle number, energies (quasiparticles above the condensate; phonons).
    delta: the gap to use (default: self-consistent with f)."""
    delta = gap_from_f(g, f) if delta is None else delta
    we = _dos(g, delta) * g.dE
    wp = g.beta * g.Om**2 * g.dE
    return dict(delta=delta, N_qp=jnp.sum(we * f), U_qp=jnp.sum(we * g.E * f), N_ph=jnp.sum(wp * n),
                U_ph=jnp.sum(wp * g.Om * n))
