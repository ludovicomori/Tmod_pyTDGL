"""Tests of the 0D kinetic model (KINETIC_ROADMAP K1). Coarse grids keep them fast."""

import numpy as np
import pytest

import kinetic as K

COARSE = dict(dE=0.2, E_max=10.0)


@pytest.fixture(scope="module")
def grid_fine():
    return K.make_grid(K.KineticParams(dE=0.1, E_max=12.0))


def test_gap_matches_bcs(grid_fine):
    """Self-consistent gap of a thermal f equals the continuous BCS gap."""
    for T in (0.2, 0.5, 0.8):
        d = float(K.gap_from_f(grid_fine, K.equilibrium(grid_fine, T).f))
        assert abs(d / K.bcs_gap(T) - 1) < 0.01, (T, d)
    assert float(K.gap_from_f(grid_fine, K.equilibrium(grid_fine, 1.2).f)) == 0.0
    assert abs(K.DELTA0 - 1.764) < 1e-3


def test_detailed_balance(grid_fine):
    """Thermal electrons and phonons at the same T: every process balances exactly; different T: not."""
    import jax.numpy as jnp
    p = K.KineticParams(dE=0.1, E_max=12.0)
    for T in (0.3, 0.5, 1.2):
        s = K.equilibrium(grid_fine, T)
        assert float(jnp.max(jnp.abs(K.rhs(grid_fine, p, jnp.concatenate([s.f, s.n]))))) < 1e-12
    s = K.equilibrium(grid_fine, 0.6, T_ph=0.5)
    assert float(jnp.max(jnp.abs(K.rhs(grid_fine, p, jnp.concatenate([s.f, s.n]))))) > 1e-4


def test_energy_conserved_frozen_gap():
    """Closed film, gap frozen: quasiparticle + phonon energy is conserved to round-off (the linearly
    implicit step preserves linear invariants)."""
    p = K.KineticParams(**COARSE, self_consistent_gap=False)
    g = K.make_grid(p)
    s = K.inject(g, K.equilibrium(g, 0.5), 0.05, 5.0, 0.8)
    d = K.gap_of(g, p, s.f)
    a = K.diagnostics(g, s.f, s.n, d)
    s2, _ = K.evolve(g, p, s, 20.0, n_out=5)
    b = K.diagnostics(g, s2.f, s2.n, d)
    assert abs(float(b["U_qp"] + b["U_ph"]) - float(a["U_qp"] + a["U_ph"])) < 1e-10


def test_relaxes_to_bath():
    """With phonon escape the film returns to the bath distribution and gap."""
    p = K.KineticParams(**COARSE, tau_esc=1.0)
    g = K.make_grid(p)
    s = K.inject(g, K.equilibrium(g, 0.5), 0.05, 5.0, 0.8)
    s2, _ = K.evolve(g, p, s, 400.0, dt_max=5.0, n_out=5)
    eq = K.equilibrium(g, 0.5)
    assert float(np.max(np.abs(np.asarray(s2.f - eq.f)))) < 1e-4
    assert abs(float(K.gap_from_f(g, s2.f)) / float(K.gap_from_f(g, eq.f)) - 1) < 1e-4


def test_recombination_rate_kaplan(grid_fine):
    """Low-T recombination rate of a quasiparticle at the gap edge against Kaplan et al. (1976),
    1/tau_r = sqrt(pi) (2 Delta)^(5/2) sqrt(T) exp(-Delta/T) / tau_0: the activation is exact, the
    prefactor within the neglected O(k_B T / Delta) terms."""
    ratios = []
    for T in (0.15, 0.2, 0.25):
        s = K.equilibrium(grid_fine, T)
        d = float(K.gap_from_f(grid_fine, s.f))
        i = int(np.argmax(np.asarray(grid_fine.E) > d))
        kap = np.sqrt(np.pi) * (2 * d) ** 2.5 * np.sqrt(T) * np.exp(-d / T)
        ratios.append(float(K.recombination_rate(grid_fine, s, i)) / kap)
    assert all(0.9 < r < 1.2 for r in ratios), ratios
    assert max(ratios) / min(ratios) < 1.05, ratios       # the exp(-Delta/T) dependence is reproduced


def test_epsilon_effective_matches_existing_model(grid_fine):
    """Thermal f: gapless branch = the default GL eps (1 + eps0)/theta - 1; gapped branch = the BCS option
    of tdgl.thermal.hightemp (approximate gap formula, a few %); theta_effective inverts the GL form."""
    from tdgl.thermal.hightemp import epsilon_of_theta
    T_b = 0.5
    eps0 = 1 / T_b - 1
    for T in (1.2, 2.0, 3.0):
        f = K.equilibrium(grid_fine, T).f
        assert abs(float(K.epsilon_effective(grid_fine, f, T_b)) - ((1 + eps0) / (T / T_b) - 1)) < 1e-2
        # 1 %: at T = 3 the thermal tail is cut by E_max = 12 (f = 0.02 there); E_max must be >> T_e
        assert abs(float(K.theta_effective(grid_fine, f, T_b)) / (T / T_b) - 1) < 1e-2
    for T in (0.3, 0.5, 0.8):
        f = K.equilibrium(grid_fine, T).f
        ref = float(epsilon_of_theta(eps0, T / T_b, 1.0))
        assert abs(float(K.epsilon_effective(grid_fine, f, T_b)) - ref) < 0.03 * max(ref, 0.1), (T, ref)


def test_normal_state_power_law():
    """Hand calculation: for alpha^2 F ~ Omega^2 the electron-phonon power of a normal metal is
    P = Sigma (T_e^5 - T_ph^5) with Sigma = Gamma(5) zeta(5) / 2 = 12 zeta(5) in these units (the 1/2: one
    occupation f per |E|, consistent with C_e = pi^2 T / 6)."""
    import jax.numpy as jnp
    from scipy.special import zeta
    from kinetic import zerod as Z
    p = K.KineticParams(dE=0.1, E_max=40.0)
    g = K.make_grid(p)
    for Te, Tph in ((1.2, 1.1), (2.0, 1.1), (3.0, 1.5)):
        s = K.equilibrium(g, Te, T_ph=Tph)
        df = K.rhs(g, p, jnp.concatenate([s.f, s.n]))[:g.E.shape[0]]
        P = -float(jnp.sum(Z._dos(g, 0.0) * g.dE * g.E * df))
        assert abs(P / (Te**5 - Tph**5) / (12 * zeta(5)) - 1) < 2e-3, (Te, Tph, P)


def test_electron_electron_relaxation():
    """Relaxation-time e-e term (tunable tau_ee0, power p): conserves the quasiparticle energy exactly, leaves
    equilibrium unchanged, does nothing for tau -> inf, gives the energy-matched Fermi function (the thermal
    deposit) for tau -> 0, and multiplies quasiparticles from a hot bunch."""
    import jax.numpy as jnp
    from kinetic import spatial as SP
    from kinetic import zerod as Z
    p = K.KineticParams(dE=0.1, E_max=15.0)
    g = K.make_grid(p)
    eq = K.equilibrium(g, 0.5)
    d = float(K.gap_from_f(g, eq.f))
    hot = K.inject(g, eq, 0.3, 8.0, 1.0)
    w = Z._dos(g, d) * g.dE
    U = lambda f: float(jnp.sum(w * g.E * f))
    N = lambda f: float(jnp.sum(w * f))
    for tau, pw in ((1.0, 1.0), (0.1, 2.0)):
        f1 = K.ee_relax(g, hot.f, d, 0.05, tau, pw)
        assert abs(U(f1) / U(hot.f) - 1) < 1e-12
    assert float(jnp.max(jnp.abs(K.ee_relax(g, eq.f, d, 1.0, 0.1) - eq.f))) < 1e-12
    assert float(jnp.max(jnp.abs(K.ee_relax(g, hot.f, d, 1e-3, 1e12) - hot.f))) < 1e-12
    f_fast = K.ee_relax(g, hot.f, d, 1.0, 1e-9)
    f_thermal = SP._thermal_raise(g, eq.f, d, U(hot.f) - U(eq.f))
    assert float(jnp.max(jnp.abs(jnp.where(w > 0, f_fast - f_thermal, 0.0)))) < 1e-9   # bins with states
    assert N(f_fast) > 1.5 * N(hot.f)                       # the hot bunch multiplies into more quasiparticles


def test_subgap_phonons_do_not_break_pairs():
    """The same energy as phonons below 2 Delta creates almost no quasiparticles; above 2 Delta it does
    (the load spectrum matters, unlike in the 2T model)."""
    p = K.KineticParams(**COARSE)
    g = K.make_grid(p)
    eq = K.equilibrium(g, 0.3)
    two_d = 2 * float(K.gap_from_f(g, eq.f))
    N0 = float(K.diagnostics(g, eq.f, eq.n)["N_qp"])
    out = []
    for Om in (0.6 * two_d, 1.6 * two_d):
        s = K.inject(g, eq, 0.02, Om, 0.2, channel="phonons")
        s2, _ = K.evolve(g, p, s, 2.0, n_out=3)
        out.append(float(K.diagnostics(g, s2.f, s2.n)["N_qp"]) - N0)
    assert out[1] > 10 * max(out[0], 1e-12), out


def test_phonon_trapping_slows_recovery():
    """Rothwarf-Taylor: with slow phonon escape the 2 Delta phonons re-break pairs, so the excess
    quasiparticles live longer."""
    excess = []
    for tau in (0.5, 50.0):
        p = K.KineticParams(**COARSE, T_b=0.3, tau_esc=tau)
        g = K.make_grid(p)
        eq = K.equilibrium(g, 0.3)
        N0 = float(K.diagnostics(g, eq.f, eq.n)["N_qp"])
        s2, _ = K.evolve(g, p, K.inject(g, eq, 0.02, 4.0, 0.5), 20.0, n_out=3)
        excess.append(float(K.diagnostics(g, s2.f, s2.n)["N_qp"]) - N0)
    assert excess[1] > 2 * excess[0], excess
