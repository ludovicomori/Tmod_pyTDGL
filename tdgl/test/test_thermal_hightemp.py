"""
test_thermal_hightemp.py — high-temperature options (tdgl/thermal/hightemp.py)
==============================================================================
  1. epsilon(theta): GL default unchanged; BCS-consistent branch equals
     epsilon_0 at the bath, vanishes at T_c, is continuous with the GL
     normal side, is monotonic, stays above GL below T_c; finite gradients.
  2. edge-scaled Laplacian: w = 1 reproduces L exactly; row sums and the
     area-weighted symmetry are kept for any w.
  3. kappa_e(theta_e) in the 2T solver: exponent 0 is bit-identical to the
     default; energy is conserved exactly with q = 1 (constant heat
     capacities, no escape); a hot spot spreads faster with q = 1
     (Wiedemann-Franz).
  4. the TDGL scan with eps_bcs = 0 is bit-identical to the default; with
     eps_bcs = 1 a sub-T_c heated wire keeps a larger |psi| than with GL.
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from tdgl.solver.jax_solver import JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan, run_tdgl_scan_from_ops
from tdgl.thermal.hightemp import edge_scaled_laplacian, epsilon_of_theta, gap_ratio
from tdgl.thermal.model import GaussianHotspot, laplacian_diagonal
from tdgl.thermal.twotemp import TwoTempParameters, run_twotemp, twotemp_coupling, twotemp_energy
from tdgl.test.test_topopt_physics import DT, make_solver, make_square, make_strip

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


def test_epsilon_of_theta_branches():
    th = jnp.linspace(0.6, 6.0, 541)
    gl = epsilon_of_theta(1.0, th, 0.0)
    assert np.array_equal(np.asarray(gl), np.asarray(2.0 / th - 1.0))
    bcs = np.asarray(epsilon_of_theta(1.0, th, 1.0))
    th_np = np.asarray(th)
    k1 = int(np.argmin(np.abs(th_np - 1.0)))
    print(f"\n  eps at bath: GL {float(gl[k1]):.4f}, BCS {bcs[k1]:.4f}; at theta = 1.8: GL "
          f"{float(epsilon_of_theta(1.0, 1.8, 0.0)):.3f}, BCS {float(epsilon_of_theta(1.0, 1.8, 1.0)):.3f}")
    assert abs(bcs[k1] - 1.0) < 1e-12                                  # bath: epsilon_0
    assert abs(float(epsilon_of_theta(1.0, 2.0, 1.0))) < 1e-12        # T_c: 0
    above = th_np >= 2.0
    assert np.allclose(bcs[above], np.asarray(gl)[above])             # normal side = GL
    below = (th_np > 1.0) & (th_np < 2.0)
    assert np.all(bcs[below] >= np.asarray(gl)[below] - 1e-12)        # stronger SC below T_c
    assert np.all(np.diff(bcs) <= 1e-12)                              # monotonic
    # finite gradients everywhere, also for the GL weight (no 0 * inf)
    g0 = jax.vmap(jax.grad(lambda t: epsilon_of_theta(1.0, t, 0.0)))(th)
    g1 = jax.vmap(jax.grad(lambda t: epsilon_of_theta(1.0, t, 1.0)))(th)
    assert np.all(np.isfinite(np.asarray(g0))) and np.all(np.isfinite(np.asarray(g1)))
    assert abs(float(gap_ratio(0.0 + 1e-6)) - 1.0) < 1e-12 and float(gap_ratio(1.0)) == 0.0


def _ops():
    dev = make_square(0.5, size=10.0)
    sol = make_solver(JaxTDGLSolverScan, dev, 10, biased=False)
    return dev, sol._jax_ops


def test_edge_scaled_laplacian_properties():
    dev, ops = _ops()
    L = ops.mu_laplacian_bcoo
    Ld = laplacian_diagonal(L)
    n = ops.areas.shape[0]
    L1, Ld1 = edge_scaled_laplacian(L, Ld, jnp.ones(n))
    assert np.array_equal(np.asarray(L1.data), np.asarray(L.data)) and np.array_equal(np.asarray(Ld1), np.asarray(Ld))
    w = jnp.asarray(np.random.default_rng(0).uniform(0.5, 3.0, n))
    Lw, Ldw = edge_scaled_laplacian(L, Ld, w)
    ones = jnp.ones(n)
    rs0, rsw = np.asarray(L @ ones), np.asarray(Lw @ ones)
    M = np.asarray(Lw.todense())
    A = np.asarray(ops.areas)[:, None] * M
    print(f"\n  row sums kept {np.abs(rsw - rs0).max():.1e}; asymmetry of D L_w {np.abs(A - A.T).max():.1e}; "
          f"diag consistent {np.abs(np.diag(M) - np.asarray(Ldw)).max():.1e}")
    assert np.abs(rsw - rs0).max() < 1e-10
    assert np.abs(A - A.T).max() < 1e-10 * np.abs(A).max()
    assert np.abs(np.diag(M) - np.asarray(Ldw)).max() < 1e-10 * np.abs(np.diag(M)).max()


def test_wiedemann_franz_conserves_energy_and_spreads_faster():
    dev, ops = _ops()
    sites = np.asarray(dev.mesh.sites)
    hit = GaussianHotspot(center=(0.0, 0.0), radius=0.8, energy=6.0, t0=0.05, duration=0.01)
    # constant heat capacities: the lagged backward-Euler step conserves energy exactly only then
    # (with C(theta) it is first-order accurate), so the conservation check isolates the new conductivity
    base = dict(C_e0=0.2, C_ph0=0.8, kappa_e=0.5, kappa_ph=0.01, G0=0.01)
    out = {}
    for q in (0.0, 1.0):
        p = TwoTempParameters(**base, kappa_e_exponent=q)
        th_e, th_ph, hist = run_twotemp(jnp.ones(len(sites)), jnp.ones(len(sites)), ops, p, 0.01, 60, sites=sites,
                                        sources_e=[hit])
        e_end = float(twotemp_energy(th_e, th_ph, ops.areas, p))
        e_in = float(jnp.sum(hist["injected"]))
        r2 = np.sum(sites**2, axis=1)
        ex = np.asarray(th_e) - 1.0
        out[q] = (e_end, e_in, float(np.sum(r2 * ex * np.asarray(ops.areas)) / np.sum(ex * np.asarray(ops.areas))))
    # default (q = 0) through the explicit parameter vs the default parameters: identical
    p_def = TwoTempParameters(**base)
    a = run_twotemp(jnp.ones(len(sites)), jnp.ones(len(sites)), ops, p_def, 0.01, 60, sites=sites, sources_e=[hit])
    b = run_twotemp(jnp.ones(len(sites)), jnp.ones(len(sites)), ops, p_def._replace(kappa_e_exponent=0.0), 0.01, 60,
                    sites=sites, sources_e=[hit])
    assert np.array_equal(np.asarray(a[0]), np.asarray(b[0]))
    print(f"\n  energy closure q=0 {abs(out[0][0] - out[0][1]) / out[0][1]:.1e}, q=1 "
          f"{abs(out[1][0] - out[1][1]) / out[1][1]:.1e}; electron <r^2> q=0 {out[0][2]:.3f}, q=1 {out[1][2]:.3f}")
    for q in (0.0, 1.0):
        assert abs(out[q][0] - out[q][1]) < 1e-8 * out[q][1]
    assert out[1][2] > 1.05 * out[0][2]


def test_gap_reduced_electron_heat_capacity():
    """C_e below T_c (two-fluid, BCS jump): the capacity law, its enthalpy, and a uniform deposit in the
    2T solver reaching the enthalpy-inverted temperature (first order in dt), across T_c."""
    from scipy.optimize import brentq

    from tdgl.thermal.hightemp import electron_enthalpy, electron_heat_capacity
    C0, n, tc = 0.2, 1.0, 2.0
    th = np.linspace(1.0, 3.0, 401)
    c = np.asarray(electron_heat_capacity(C0, n, jnp.asarray(th), 1.0, tc))
    c_n = C0 * th**n
    k = np.searchsorted(th, tc) - 1
    print(f"\n  C_es/C_en: bath {c[0] / c_n[0]:.3f}, just below T_c {c[k] / c_n[k]:.3f}; above T_c "
          f"{c[-1] / c_n[-1]:.3f}")
    assert abs(c[0] / c_n[0] - 2.43 * tc ** (n - 3)) < 1e-12 and abs(c[k] / c_n[k] - 2.43) < 0.02
    assert np.allclose(c[th >= tc], c_n[th >= tc])
    assert np.array_equal(np.asarray(electron_heat_capacity(C0, n, jnp.asarray(th), 0.0, tc)), c_n)
    # enthalpy = integral of the capacity
    H = np.asarray(electron_enthalpy(C0, n, jnp.asarray(th), 1.0, tc))
    H_num = np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(th))])
    assert np.abs(H - H_num).max() < 2e-3 * H.max()
    e_tc_n = C0 * (tc**2 - 1) / 2
    e_tc_s = float(electron_enthalpy(C0, n, tc, 1.0, tc))
    print(f"  energy to reach T_c: normal {e_tc_n:.3f}, gap-reduced {e_tc_s:.3f} (+{e_tc_s / e_tc_n - 1:.0%})")
    assert e_tc_s > 1.4 * e_tc_n
    # uniform deposit in the 2T solver (no exchange, no conduction effect): theta_e from H_e(theta) = e
    dev, ops = _ops()
    N = len(np.asarray(dev.mesh.sites))
    p = TwoTempParameters(C_e0=C0, C_ph0=0.8, kappa_e=0.1, kappa_ph=0.0, G0=0.0, n_e=n, n_ph=3.0, ce_gap=1.0,
                          theta_c=tc)
    e = 0.7                                             # enough to cross T_c
    target = brentq(lambda t: float(electron_enthalpy(C0, n, t, 1.0, tc)) - e, 1.0, 5.0)
    errs = []
    for steps in (50, 100):
        dt = 1.0 / steps
        load = jnp.full((steps, N), e / (steps * dt))
        th_e, _, _ = run_twotemp(jnp.ones(N), jnp.ones(N), ops, p, dt, steps, load_e=load)
        errs.append(abs(float(jnp.mean(th_e)) - target))
    print(f"  uniform deposit e = {e}: theta_e target {target:.4f}; errors {errs[0]:.2e} (dt), {errs[1]:.2e} (dt/2), "
          f"ratio {errs[0] / errs[1]:.2f}")
    # converges at least at first order; the jump of C_e at T_c makes the ratio depend on which step crosses
    # it (measured 2.9), so only a lower bound is asserted
    assert errs[1] < 0.02 * (target - 1) and errs[0] / errs[1] > 1.5


def test_temperature_dependent_normal_conductivity():
    """sigma(theta) = theta^(-s) in the mu Poisson operator: a fully normal strip (psi = 0) at a uniform
    theta_e = 2 has twice the resistance with s = 1; s = 0 is identical to the default; at theta = 1 any s
    changes nothing."""
    from tdgl.circuit import probe_weights
    from tdgl.test.test_topopt_physics import LENGTH
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, 20)
    ops = solver._jax_ops
    n = ops.areas.shape[0]
    sites = np.asarray(device.mesh.sites)
    areas = np.asarray(ops.areas)
    pa = probe_weights(sites, areas, np.abs(sites[:, 1] - 3.0) < 0.5)
    pb = probe_weights(sites, areas, np.abs(sites[:, 1] + 3.0) < 0.5)
    p = TwoTempParameters(C_e0=1e3, C_ph0=1e3, kappa_e=0.0, kappa_ph=0.0, G0=0.0)    # theta held (huge C)
    psi0 = jnp.zeros(n, dtype=complex)

    def volt(theta, s):
        th = twotemp_coupling(ops, p, 20, DT, theta_e0=jnp.full(n, theta), theta_ph0=jnp.full(n, theta),
                              sites=sites, sigma_exponent=s)
        out = run_tdgl_scan_from_ops(psi0, jnp.zeros(n), jnp.full(n, -5.0), jnp.asarray(solver.mu_boundary), ops,
                                     solver.gamma, solver.u, DT, 20, thermal=th)
        return float(pa @ out[1] - pb @ out[1]), out
    v_def, o_def = volt(2.0, None)
    v_0, o_0 = volt(2.0, 0.0)
    v_1, _ = volt(2.0, 1.0)
    v_b, o_b = volt(1.0, 1.0)
    v_bd, o_bd = volt(1.0, None)
    print(f"\n  normal strip, theta = 2: V default {v_def:.5f}, s = 0 {v_0:.5f}, s = 1 {v_1:.5f} "
          f"(ratio {v_1 / v_def:.4f}); theta = 1, s = 1 vs default: {v_b:.6f} vs {v_bd:.6f}")
    assert np.allclose(np.asarray(o_0[1]), np.asarray(o_def[1]), rtol=0, atol=1e-12)
    assert abs(v_1 / v_def - 2.0) < 1e-3
    # at the bath, sigma = 1: only the tiny Joule warming of theta (C = 1e3) separates the runs (~1e-6)
    assert abs(v_b / v_bd - 1.0) < 1e-5


def test_cells_above_validity_turn_normal():
    """normal_above = theta_v: a band at theta_e = 5 > 4 is normal (psi = 0) right away, while plain TDGL is
    still relaxing there; a threshold above the band's temperature changes nothing; None is the default."""
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, 200)
    ops = solver._jax_ops
    n = ops.areas.shape[0]
    sites = np.asarray(device.mesh.sites)
    band = np.abs(sites[:, 1]) < 1.0
    th0 = jnp.where(jnp.asarray(band), 5.0, 1.0)
    p = TwoTempParameters(C_e0=1e3, C_ph0=1e3, kappa_e=0.0, kappa_ph=0.0, G0=0.0)    # temperatures held

    def run(thr):
        th = twotemp_coupling(ops, p, 200, DT, theta_e0=th0, theta_ph0=th0, sites=sites, normal_above=thr)
        return run_tdgl_scan_from_ops(jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), jnp.ones(n),
                                      jnp.asarray(solver.mu_boundary), ops, solver.gamma, solver.u, DT, 200, thermal=th)
    off, on, high = run(None), run(4.0), run(6.0)
    psi_off, psi_on = np.abs(np.asarray(off[0])), np.abs(np.asarray(on[0]))
    print(f"\n  hot band (theta_e = 5), t = {200 * DT:g}: <|psi|> in band, TDGL only {psi_off[band].mean():.3f}, "
          f"normal_above = 4: {psi_on[band].max():.1e}; outside the band {psi_off[~band].mean():.3f} / "
          f"{psi_on[~band].mean():.3f}")
    assert psi_on[band].max() == 0.0
    assert psi_off[band].mean() > 0.1                       # plain TDGL: still relaxing after 0.1 tau_0
    assert np.array_equal(np.asarray(high[0]), np.asarray(off[0]))


def test_scan_with_bcs_epsilon():
    device = make_strip()
    n_steps = 2000                     # 1 tau_0: long enough for |psi| to respond to the different epsilon
    solver = make_solver(JaxTDGLSolverScan, device, n_steps)
    ops = solver._jax_ops
    n = ops.areas.shape[0]
    sites = np.asarray(device.mesh.sites)
    # a uniform, sub-T_c electron temperature theta_e = 1.6 (T = 0.8 T_c), held by a matched load
    p = TwoTempParameters(C_e0=0.2, C_ph0=0.8, kappa_e=0.018, kappa_ph=0.002, G0=0.0, n_e=1.0, n_ph=3.0)
    psi0, mu0 = jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init)
    res = {}
    for w in (0.0, 1.0):
        th = twotemp_coupling(ops, p, n_steps, DT, theta_e0=jnp.full(n, 1.6), theta_ph0=jnp.ones(n), sites=sites,
                              eps_bcs=w)
        out = run_tdgl_scan_from_ops(psi0, mu0, jnp.ones(n), jnp.asarray(solver.mu_boundary), ops, solver.gamma,
                                     solver.u, DT, n_steps, thermal=th)
        res[w] = out
    ref = run_tdgl_scan_from_ops(psi0, mu0, jnp.ones(n), jnp.asarray(solver.mu_boundary), ops, solver.gamma,
                                 solver.u, DT, n_steps,
                                 thermal=twotemp_coupling(ops, p, n_steps, DT, theta_e0=jnp.full(n, 1.6),
                                                          theta_ph0=jnp.ones(n), sites=sites))
    assert np.array_equal(np.asarray(res[0.0][0]), np.asarray(ref[0]))          # eps_bcs = 0: unchanged
    s0 = np.abs(np.asarray(psi0)) ** 2
    m0, m1 = float(jnp.mean(jnp.abs(res[0.0][0]) ** 2)), float(jnp.mean(jnp.abs(res[1.0][0]) ** 2))
    print(f"\n  theta_e = 1.6, t = {n_steps * DT:g}: <|psi|^2> start {s0.mean():.4f}, GL {m0:.4f}, BCS {m1:.4f} "
          f"(eps GL {float(epsilon_of_theta(1.0, 1.6, 0.0)):.3f}, BCS {float(epsilon_of_theta(1.0, 1.6, 1.0)):.3f})")
    # direction only: |psi| relaxes on u gamma ~ 58 tau_0 (gamma = 10) and the drop after 1 tau_0 is mostly
    # the bias switch-on transient, common to both; the BCS film keeps more superfluid density
    assert m1 > m0
