"""Spatial kinetic model (KINETIC_ROADMAP K3): checks against hand calculations on rectangular grids."""

import numpy as np
import jax.numpy as jnp
import pytest

import kinetic as K
from kinetic import spatial as S
from kinetic import zerod as Z

COARSE = dict(dE=0.5, E_max=10.0)


def chain(nx=81, h=0.5, D=1.0, D_ph=1.0, frozen=True, wire=None, **kw):
    sites, areas, L = S.rect_mesh(nx, kw.pop("ny", 1), h)
    N = len(areas)
    wire = np.ones(N, bool) if wire is None else wire
    match = S.TwoTempMatch(kappa_e=D * 0.2, kappa_ph=D_ph * 0.2 * 4.0, tau_esc=kw.pop("tau_esc", np.inf))
    m = S.build_mesh(areas, wire, L, L, np.ones(N), match=match, self_consistent_gap=not frozen, **COARSE)
    return sites, m


def excess_variance(x, y):
    w = np.asarray(y)
    return float(np.sum(w * x**2) / np.sum(w) - (np.sum(w * x) / np.sum(w)) ** 2)


def test_qp_diffusion_variance_exact():
    """Backward Euler on a chain: the variance of a packet grows by exactly 2 (D / rho_E) dt per step
    (until it reaches the ends). Checked far above the gap (rho ~ 1) and in the first bin above it
    (rho > 1: quasiparticles at the gap edge are slow)."""
    sites, m = chain()
    step = S.make_stepper(m, collisions=False, escape=False, contacts=False)
    s0 = S.equilibrium(m)
    d = float(Z.gap_of(m.g, m.p, s0.f[0]))
    rho = np.asarray(Z._dos(m.g, d))
    b_hi = int(np.argmin(np.abs(np.asarray(m.g.E) - 6.0)))
    b_lo = int(np.argmax(rho > 0))
    f = s0.f.at[40, b_hi].add(1e-3).at[40, b_lo].add(1e-3)
    s = S.SpatialState(f, s0.n, 0.0)
    dt, n = 0.05, 40
    for _ in range(n):
        s = step(s, dt)
    x = sites[:, 0]
    for b in (b_hi, b_lo):
        var = excess_variance(x, s.f[:, b] - s0.f[:, b])
        assert abs(var / (2 * 1.0 * dt * n / rho[b]) - 1) < 1e-6, (b, var, rho[b])
    assert rho[b_lo] > 1.5             # the gap edge is genuinely slower


def test_phonon_diffusion_and_escape_exact():
    """Phonon packet: variance 2 D_ph t / c_ph exactly; uniform excess decays as exp(-t / tau_esc)."""
    sites, m = chain(D_ph=0.5, tau_esc=10.0)
    step = S.make_stepper(m, collisions=False, contacts=False)
    s0 = S.equilibrium(m)
    n = s0.n.at[40, 10].add(1e-3)
    s = S.SpatialState(s0.f, n, 0.0)
    for _ in range(40):
        s = step(s, 0.05)
    excess = np.asarray(s.n[:, 10] - s0.n[:, 10])
    assert abs(excess_variance(sites[:, 0], excess) / (2 * 0.5 * 2.0) - 1) < 1e-6
    assert abs(excess.sum() / 1e-3 - np.exp(-2.0 / 10.0)) < 1e-10


def test_uniform_state_equals_0d_model():
    """A uniform deposit on a grid evolves exactly like the 0D model (diffusion is a no-op)."""
    sites, m = chain(nx=5, frozen=False)
    step = S.make_stepper(m, escape=False, contacts=False)
    s = S.equilibrium(m)
    q = np.full(5, 0.05)
    s = step(s, 0.0, q=q, E0=6.0, width=0.8)     # inject only (dt = 0 elsewhere)
    s0 = Z.inject(m.g, Z.equilibrium(m.g, m.p.T_b), 0.05, 6.0, 0.8)
    assert float(jnp.max(jnp.abs(s.f[2] - s0.f))) < 1e-12
    st0 = Z._step_factory(m.g, m.p)
    x = jnp.concatenate([s0.f, s0.n])
    for _ in range(10):
        s = step(s, 0.2)
        x = st0(x, 0.2 * m.time_scale)
    N = m.g.E.shape[0]
    assert float(jnp.max(jnp.abs(s.f[2] - x[:N]))) < 1e-8
    assert float(jnp.max(jnp.abs(s.n[2] - x[N:]))) < 1e-8


def test_energy_budget_exact():
    """Closed film, frozen gap: quasiparticle + phonon energy = before + deposit, to round-off, with
    collisions and diffusion on and a deposit that straddles the wire edge (its oxide part goes to the
    oxide phonons)."""
    nx, ny = 15, 5
    wire = np.zeros(nx * ny, bool)
    wire[np.arange(nx) * ny + 2] = True            # the middle row is the wire
    sites, m = chain(nx=nx, ny=ny, wire=wire)
    step = S.make_stepper(m, escape=False, contacts=False)
    s = S.equilibrium(m)
    U0 = sum(S.energies(m, s))
    r2 = np.sum((sites - sites[7 * ny + 2]) ** 2, axis=1)
    q = 0.05 * np.exp(-r2 / 0.5)
    s = step(s, 0.1, q=q, E0=6.0, width=0.8)
    for _ in range(20):
        s = step(s, 0.1)
    U1 = sum(S.energies(m, s))
    dep = float(np.sum(np.asarray(m.areas) * q))
    assert abs(float(U1 - U0) / dep - 1) < 1e-9


def test_joule_power_exact():
    """Joule heating adds exactly P dt per step (no collisions), and the closed total stays exact with
    collisions on."""
    sites, m = chain(nx=3)
    for coll in (False, True):
        step = S.make_stepper(m, collisions=coll, diffusion=False, escape=False, contacts=False)
        s = S.equilibrium(m)
        U0 = sum(S.energies(m, s))
        P = jnp.array([0.02, 0.05, 0.1])
        for _ in range(10):
            s = step(s, 0.1, P_w=P)
        dU = float(sum(S.energies(m, s)) - U0)
        assert abs(dU / float(jnp.sum(m.areas * P) * 1.0) - 1) < 1e-9


def test_time_scale_reproduces_2t_coupling():
    """The time scale is calibrated so that thermal electrons slightly above thermal phonons lose energy at
    the 2T rate G0 (theta_e - theta_ph), G0 = C_e0 / tau_eph, converted to kinetic units."""
    sites, m = chain(nx=1)
    match = S.TwoTempMatch()
    dT = 1e-3
    s0 = Z.equilibrium(m.g, m.p.T_b + dT, T_ph=m.p.T_b)
    s = S.SpatialState(s0.f[None], s0.n[None], 0.0)
    step = S.make_stepper(m, diffusion=False, escape=False, contacts=False)
    dt = 1e-3
    U0 = S.energies(m, s)[0]
    U1 = S.energies(m, step(s, dt))[0]
    rate = -float(U1 - U0) / dt / float(m.areas[0])
    expect = m.energy_unit * match.C_e0 / match.tau_eph * (dT / m.p.T_b)
    assert abs(rate / expect - 1) < 2e-2, (rate, expect)


def test_splitting_converges_first_order():
    """Lie splitting of collisions and diffusion: halving dt halves the error (iterative estimate)."""
    sites, m = chain(nx=21, frozen=False)
    step = S.make_stepper(m, escape=False, contacts=False)
    s0 = S.equilibrium(m)
    q = np.zeros(21)
    q[10] = 0.2
    s0 = step(s0, 0.0, q=q, E0=6.0, width=0.8)

    def run(dt):
        s = s0
        for _ in range(int(round(2.0 / dt))):
            s = step(s, dt)
        return np.asarray(s.f)
    fs = [run(dt) for dt in (0.4, 0.2, 0.1, 0.05)]
    e = [np.max(np.abs(f - fs[-1])) for f in fs[:-1]]
    r1, r2 = e[0] / e[1], e[1] / e[2]
    # against the finest run the last ratio is biased upward (Richardson); first order: ratios ~ 2-3
    assert 1.6 < r1 < 3.5 and 1.6 < r2 < 3.5, e
