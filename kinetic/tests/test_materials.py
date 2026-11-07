"""Material sets, the tunable electron-phonon law, and the TDGL relaxation against its own ODE."""

import numpy as np
import jax.numpy as jnp
import pytest

import kinetic as K
from kinetic import materials as M
from kinetic import spatial as S
from kinetic import zerod as Z


def test_nbn_preset_reproduces_the_matched_defaults():
    """The NbN-like material, built from physical properties, gives exactly the TwoTempMatch defaults the
    kinetic runs use, and the same time scale and energy unit."""
    a, b = M.NBN_LIKE.two_temp_match(), S.TwoTempMatch()
    for k in ("T_b", "C_e0", "ratio_ph_e", "tau_eph", "kappa_e", "kappa_ph", "tau_esc"):
        assert abs(getattr(a, k) / getattr(b, k) - 1) < 1e-12, k
    assert M.NBN_LIKE.eph_power == 2.0 and M.NBN_LIKE.eps0_natural == 1.0
    assert abs(M.NBN_LIKE.energy_unit_eV - 0.0936) < 1e-3          # the paper's E' = 1 <-> 0.094 eV
    sites, areas, L = S.rect_mesh(3)
    m1 = S.build_mesh(areas, np.ones(3, bool), L, L, np.ones(3), **M.NBN_LIKE.mesh_kwargs())
    m2 = S.build_mesh(areas, np.ones(3, bool), L, L, np.ones(3))
    assert abs(m1.time_scale / m2.time_scale - 1) < 1e-12 and m1.eps0 is None


def test_dirty_limit_reproduces_a_published_table():
    """The dirty-limit relations against Zhang et al. (arXiv:1607.07854) Table I, 5 nm W0.75Si0.25, 10 um strip:
    R_s 410 Ohm, T_c 3.86 K, D 0.71 cm^2/s -> Delta 0.59 meV, lambda(0) 763 nm (the same formulas: < 1%) and
    xi(0) 7.1 nm (theirs from the B_c2 fit, ours from D: < 5%)."""
    f = M.KineticMaterial.dirty_limit(name="Z17", T_c=3.86, T_b=1.93, d_nm=5.0, rho_uOhm_cm=410 * 5e-9 * 1e8,
                                      D_cm2_s=0.71, r_c=1.0, tau_eph_ps=100.0, tau_eph_at_K=3.86, D_ph=0.0)
    assert abs(f.sigma - 1 / (410 * 5e-9)) / f.sigma < 1e-12
    assert abs(f.delta0_meV / 0.59 - 1) < 0.01
    assert abs(f.lambda_nm / 763 - 1) < 0.01
    assert abs(f.xi_nm / 7.1 - 1) < 0.05


def test_wsi_measured_set():
    """The WSi preset against its sources (Sidorova et al. arXiv:1607.07321; Zhang et al. PRB 97, 174502): the
    T^-3 law and C_e/C_ph ~ T^-2 carry the 2.65 K fits (tau_eph 290-400 ps, C_e/C_ph 0.86-1.1) onto the T_c values;
    tau_0 = hbar / (pi Delta_0) in the dirty limit; gamma_S from N_0; TDGL's epsilon capped at 1 below T_c / 2."""
    w = M.WSI
    assert 290 <= w.tau_eph_at(2.65) <= 400
    assert 0.86 <= w.c_e(2.65) / w.c_ph(2.65) <= 1.1
    assert 140 <= w.tau_eph_at(3.4) <= 190
    hbar, kB = 1.054571817e-34, 1.380649e-23
    assert abs(w.tau0_ps * 1e-12 / (hbar / (np.pi * 1.764 * kB * 3.4)) - 1) < 1e-12
    assert abs(w.xi_nm - 7.15) < 0.01 and abs(w.lambda_nm - 807) < 1
    assert abs(w.gamma_S - np.pi**2 / 3 * kB**2 * 5.3e28 / 1.602176634e-19) < 1e-9
    # Wiedemann-Franz: the electron conductivity c_e D equals L_0 sigma T (Einstein relation, N_0 from rho, D)
    f = M.KineticMaterial.dirty_limit(name="x", T_c=3.4, T_b=0.8, d_nm=3.4, rho_uOhm_cm=202.0, D_cm2_s=0.58,
                                      r_c=1.7, tau_eph_ps=165.0, tau_eph_at_K=3.4, D_ph=0.0)
    assert abs(f.k_film(0.8) / (np.pi**2 / 3 * (kB / 1.602176634e-19) ** 2 * f.sigma * 0.8) - 1) < 1e-12
    assert w.eps0_natural > 1 and w.eps0_tdgl == 1.0 and w.mesh_kwargs()["eps0"] == 1.0
    sites, areas, L = S.rect_mesh(2)
    m = S.build_mesh(areas, np.ones(2, bool), L, L, np.ones(2), dE=0.5, E_max=10.0, **w.mesh_kwargs())
    eq = Z.equilibrium(m.g, m.p.T_b)
    assert abs(float(S.epsilon_sites(m, jnp.tile(eq.f, (2, 1)))[0]) - 1.0) < 1e-12   # eps = eps0_tdgl at the bath


def test_detector_class_reproduces_nbn_like():
    """Built the same way, the NbN-like film gives the paper's nbn_like groups (kappa' 0.0201 from k = 0.1, here
    k = c_e D_e + c_ph D_ph = 0.0995; tau_esc' 398; eta 2.87; energy scale 1), and the detector kappa' equals the
    kinetic match's kappa_e + kappa_ph at T_c / 2 exactly (one thermal model)."""
    c = M.NBN_LIKE.detector_class(oxide=False)
    assert abs(c["kappa"] / 0.0201 - 1) < 0.01
    assert abs(c["tau_esc"] / 398 - 1) < 0.01
    assert abs(c["eta"] / 2.87 - 1) < 0.01
    assert abs(c["energy_scale"] - 1) < 1e-12
    for mat in (M.NBN_LIKE, M.WSI):
        tt = mat.at(T_b=0.5 * mat.T_c).two_temp_match()
        assert abs(mat.detector_class(oxide=False)["kappa"] / (tt.kappa_e + tt.kappa_ph) - 1) < 1e-12


def test_measured_class_in_the_detector_studies():
    """examples/detector/common.py registers the measured WSi as MATERIALS["wsi"]: the same groups as
    detector_class, its own SiO2 map (glass clamped at 1.5 K for T_c / 2 = 1.7 K), the old classes untouched."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "detector"))
    import common
    c, ref = common.MATERIALS["wsi"], M.WSI.detector_class()
    for k in ("gamma", "u", "kappa", "tau_esc", "eta", "energy_scale"):
        assert c[k] == ref[k], k
    assert c["oxide"].k_void == ref["k_void"] and c["oxide"].c_void == ref["c_void"] and ref["oxide_T"] == 1.5
    assert "oxide" not in common.MATERIALS["nbn_like"] and common.SIO2.k_void == 0.3


def test_sio2_glass_and_oxide_ratios():
    """Hand values for the glass: Debye B from T_D, the linear term 2.2 J/(m^3 K^2) (10 erg/(g K^2) x 2.2 g/cm^3),
    kappa(1 K) = k_B^3 / (6 pi hbar^2) * 3 / (C v) ~ 0.030 W/(m K); ratios at the WSi bath."""
    g = M.SIO2_GLASS
    assert abs(g.c(1.0) - (2.2 + g.B_debye)) < 1e-12 and 4.5 < g.B_debye < 5.5
    assert abs(g.kappa(1.0) - 0.0302) < 5e-4 and abs(g.kappa(0.5) / g.kappa(1.0) - 0.25) < 1e-12
    r = M.WSI.oxide_ratios()
    assert abs(r["c_void"] - g.c(0.8) / M.WSI.c_film(0.8)) < 1e-15
    # the bulk mean free path (~um) is far longer than the 3.4 nm strip: the strip conducts in the Casimir
    # limit kappa = c v d / 3 (to 0.2 %), far below the bulk value, and far below the film's electrons
    assert g.mfp(0.8) > 1e-6
    casimir = g.c(0.8) * g.v * 3.4e-9 / 3
    assert abs(g.kappa_layer(0.8, 3.4) / casimir - 1) < 2e-3 and g.kappa_layer(0.8, 3.4) < 1e-2 * g.kappa(0.8)
    assert r["k_void"] < 0.01
    # the thick substrate (bulk glass): its h_K gives back the escape time exactly
    s = M.WSI.substrate_ratios()
    g_top = 1.0 / (1.0 / s["h_K"](0.5) + 0.5 / (2 * s["kappa"]))
    assert abs(s["C_ph0"] / g_top / s["tau_esc"] - 1) < 1e-12
    with pytest.raises(ValueError):
        M.NBN_LIKE.oxide_ratios()           # 6 K: outside the glass model


@pytest.mark.parametrize("n", [1.0, 0.6])
def test_power_law_for_any_eph_exponent(n):
    """Hand calculation: with alpha^2 F ~ Omega^n the normal-state power is
    P = Gamma(n+3) zeta(n+3) / 2 (T_e^(n+3) - T_ph^(n+3)) (n = 2: 12 zeta(5))."""
    from scipy.special import gamma, zeta
    p = K.KineticParams(dE=0.1, E_max=40.0, eph_power=n)
    g = K.make_grid(p)
    hand = 0.5 * gamma(n + 3) * zeta(n + 3)
    for Te, Tph in ((1.2, 1.1), (2.0, 1.1), (3.0, 1.5)):
        s = K.equilibrium(g, Te, T_ph=Tph)
        df = K.rhs(g, p, jnp.concatenate([s.f, s.n]))[:g.E.shape[0]]
        P = -float(jnp.sum(Z._dos(g, 0.0) * g.dE * g.E * df))
        assert abs(P / (Te ** (n + 3) - Tph ** (n + 3)) / hand - 1) < 3e-3, (n, Te, P)


def test_detailed_balance_and_energy_for_any_exponent():
    """Any alpha^2 F(Omega) keeps detailed balance and exact energy conservation (frozen gap)."""
    p = K.KineticParams(dE=0.2, E_max=10.0, eph_power=1.0, self_consistent_gap=False)
    g = K.make_grid(p)
    for T in (0.3, 0.6, 1.3):
        s = K.equilibrium(g, T)
        assert float(jnp.max(jnp.abs(K.rhs(g, p, jnp.concatenate([s.f, s.n]))))) < 1e-12
    s = K.inject(g, K.equilibrium(g, 0.5), 0.05, 5.0, 0.8)
    d = K.gap_of(g, p, s.f)
    a = K.diagnostics(g, s.f, s.n, d)
    s2, _ = K.evolve(g, p, s, 20.0, n_out=5)
    b = K.diagnostics(g, s2.f, s2.n, d)
    assert abs(float(b["U_qp"] + b["U_ph"]) - float(a["U_qp"] + a["U_ph"])) < 1e-10


@pytest.mark.parametrize("gam", [0.0, 10.0])
def test_tdgl_relaxation_matches_its_ode(gam):
    """Two models of the same thing: a uniform, terminal-free film relaxing from |psi| = 1 to epsilon = 0.4 in TDGL,
    against the ODE d rho/dt = 2 rho (eps - rho) / (u sqrt(1 + gamma^2 rho)) (paper Eq. psi-relax). This checks the
    relaxation rate the kinetic coupling inherits, and what gamma -> 0 does to it."""
    from scipy.integrate import solve_ivp
    from kinetic.tests.test_coupled import square_film
    from tdgl.solver.jax_solver import run_tdgl_scan_from_ops
    solver = square_film(gamma=gam)
    ops = solver._jax_ops
    N = ops.areas.shape[0]
    eps, u, dt, n = 0.4, float(solver.u), 0.002, 500
    psi, mu = jnp.ones(N, dtype=complex), jnp.zeros(N)
    ts, rhos = [0.0], [1.0]
    for k in range(1, 9):
        psi, mu, _ = run_tdgl_scan_from_ops(psi, mu, jnp.full(N, eps), jnp.asarray(solver.mu_boundary), ops,
                                            gam, u, dt, n)
        ts.append(k * n * dt)
        rhos.append(float(jnp.mean(jnp.abs(psi) ** 2)))
    ode = solve_ivp(lambda t, r: 2 * r * (eps - r) / (u * np.sqrt(1 + gam**2 * r)), (0, ts[-1]), [1.0],
                    t_eval=ts, rtol=1e-10, atol=1e-12)
    err = np.max(np.abs(np.array(rhos) - ode.y[0]))
    assert err < 5e-3, (gam, err, rhos, ode.y[0])
