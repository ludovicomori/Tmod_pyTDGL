"""Vodolazov's modified TDGL (kinetic/vodolazov.py): the pyTDGL limit, the equilibrium gap at all T, the
Usadel-current conservation of the correction term."""

import numpy as np
import jax.numpy as jnp
import pytest

from kinetic import vodolazov as V
from kinetic import zerod as Z

tdgl = pytest.importorskip("tdgl")


def biased_strip(current_uA=None):
    """The test strip of tdgl/test/test_topopt_physics.py, at its 5 uA bias or another one."""
    from tdgl.solver.jax_solver import JaxTDGLSolverScan
    from tdgl.test.test_topopt_physics import make_solver, make_strip
    device = make_strip()
    if current_uA is None:
        return device, make_solver(JaxTDGLSolverScan, device, 400)
    return device, make_solver(JaxTDGLSolverScan, device, 400, biased=False,
                               terminal_currents=dict(source=current_uA, drain=-current_uA))


def test_gl_limit_is_pytdgl():
    """With the GL coefficients (zeta = b = 1, a = eps) and the GL current, the step is pyTDGL's at gamma = 0
    (same operators, same Poisson backend): the correction term then vanishes identically, since
    Im(psi* lap psi) = div J_GL on pyTDGL's operators (checked to 1e-13)."""
    from tdgl.solver.jax_solver import run_tdgl_scan_from_ops
    from tdgl.test.test_topopt_physics import DT
    _, solver = biased_strip()
    ops = solver._jax_ops
    N = ops.areas.shape[0]
    psi, mu, mub = jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), jnp.asarray(solver.mu_boundary)
    eps = 0.8
    ref = run_tdgl_scan_from_ops(psi, mu, jnp.full(N, eps), mub, ops, 0.0, float(solver.u), DT, 600,
                                 poisson_backend="cg")
    VO = V.VodolazovOps(ops)
    out = V.run(VO, psi, mu, jnp.full(N, 1.0 - eps), mub, float(solver.u), DT, 600, gl_limit=True,
                usadel=False, correction=True)
    assert float(jnp.max(jnp.abs(out[0] - ref[0]))) < 1e-9
    assert float(jnp.max(jnp.abs(out[1] - ref[1]))) < 1e-8


@pytest.mark.parametrize("t", [0.1, 0.235, 0.5, 0.8])
def test_uniform_equilibrium_follows_the_gap_law(t):
    """A terminal-free film relaxes to |psi| = tanh(1.74 sqrt(1/t - 1)) / 1.74, i.e. |Delta| = Delta_0 tanh(...)
    (his Eq. 28) at any T, including WSi's 0.235 T_c where pyTDGL is capped; and that gap agrees with the BCS
    gap (kinetic.zerod.bcs_gap) within the 2 % he states."""
    from kinetic.tests.test_coupled import square_film
    solver = square_film()
    ops = solver._jax_ops
    N = ops.areas.shape[0]
    VO = V.VodolazovOps(ops)
    psi = jnp.ones(N, dtype=complex)
    mu = jnp.zeros(N)
    mub = jnp.asarray(solver.mu_boundary)
    for _ in range(60):                                   # relax to convergence (slower as t -> 1)
        prev = psi
        psi, mu, _ = V.run(VO, psi, mu, jnp.full(N, t), mub, float(solver.u), 0.02, 500)
        if float(jnp.max(jnp.abs(psi - prev))) < 1e-10:
            break
    eq = float(V.equilibrium_abs_psi(t))
    assert float(jnp.max(jnp.abs(jnp.abs(psi) - eq))) < 1e-6
    bcs = float(Z.bcs_gap(t)) / float(Z.bcs_gap(1e-3))
    assert abs(1.74 * 1.76 * eq / 1.764 / bcs - 1) < 0.02 or abs(np.tanh(1.74 * np.sqrt(1 / t - 1)) / bcs - 1) < 0.02


def test_phase_equation_source_is_the_usadel_divergence():
    """The defining property of the correction term: for any psi and any T_e field, the source of the phase
    equation, Im(psi* RHS) = u |psi|^2 (d theta/dt + mu), is div J_Us exactly (so a stationary state conserves the
    Usadel current); without the term it is zeta div J_GL. (A dynamic check needs a terminal-free geometry with a
    circulating current, e.g. a ring: on the terminal-fed test strip even plain pyTDGL keeps |div J_GL| ~ 25 % of
    |J| in the interior after 20 tau_0, so it is no steady-state reference.)"""
    _, solver = biased_strip()
    ops = solver._jax_ops
    N = ops.areas.shape[0]
    rng = np.random.default_rng(3)
    psi = (0.4 + 0.1 * rng.random(N)) * np.exp(1j * rng.standard_normal(N))
    for term in solver.terminal_info:                 # psi = 0 on the normal terminals, as in every run
        psi[np.asarray(term.site_indices)] = 0.0
    psi = jnp.asarray(psi)
    t = jnp.asarray(0.3 + 0.5 * rng.random(N))
    VO = V.VodolazovOps(ops)
    zeta, a, b = V.coefficients(t)
    L = VO.psi_lap @ psi
    base = zeta * L + (a - b * jnp.abs(psi) ** 2) * psi
    src = VO.div @ VO.j_usadel(psi, t) - zeta * (psi.conjugate() * L).imag
    rhs = base + 1j * src * psi / jnp.maximum(jnp.abs(psi) ** 2, 1e-4)
    d_us = VO.div @ VO.j_usadel(psi, t)
    assert float(jnp.max(jnp.abs((psi.conjugate() * rhs).imag - d_us))) < 1e-10 * float(jnp.max(jnp.abs(d_us)))
    d_gl = VO.div @ VO.j_gl(psi)
    assert float(jnp.max(jnp.abs((psi.conjugate() * base).imag - zeta * d_gl))) < 1e-10 * float(jnp.max(jnp.abs(d_gl)))
    assert float(jnp.max(jnp.abs(d_us - d_gl))) > 0.1 * float(jnp.max(jnp.abs(d_gl)))   # the two do differ here


def test_reproduction_checks():
    """From examples/kinetic/reproduce_vodolazov.py: our collision integrals give Kaplan's normal-state relaxation
    rate 7 zeta(3) T^3 / tau_0 at E -> 0 (the unit link to Vodolazov's paper), and his condensation-energy
    interpolation (Eq. 27) agrees with Eq. 26 evaluated with our BCS gap within 3.5 % (he states 2 %; 3.0 % here)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "kinetic"))
    import reproduce_vodolazov as RV
    rate, hand = RV.kaplan_rate_check(T=1.5, dE=0.05, E_max=30.0)
    assert abs(rate / hand - 1) < 2e-3
    ts = np.linspace(0.05, 0.98, 20)
    ex = np.array([RV.Es_exact(t) for t in ts])
    assert np.max(np.abs(RV.Es_interp(ts) - ex)) / ex.max() < 0.035
    assert abs(ex.max() - 0.5) < 0.02                       # his "E_s max ~ 1/2 at T_c / 2"


def test_depairing_current():
    """The modified model's depairing current tends to GL's (2 / 3 sqrt 3)(1 - t)^(3/2) at T_c (ratio > 0.99 at
    t = 0.99), follows the Bardeen-type (1 - t^2)^(3/2) shape within 5 % below T_c / 2, and at T_c / 2 is about a
    quarter of pyTDGL's at eps = 1 (the bias rescaling of the coupled runs)."""
    gl = lambda t: 2 / (3 * np.sqrt(3)) * (1 - t) ** 1.5
    assert abs(V.depairing_current(0.99) / gl(0.99) - 1) < 0.01
    j0 = V.depairing_current(0.02)
    for t in (0.235, 0.5):
        assert abs(V.depairing_current(t) / j0 / (1 - t**2) ** 1.5 - 1) < 0.05
    assert 0.2 < V.depairing_ratio(0.5) < 0.3


def test_t_from_gap_inverts_the_gap_law():
    """t_from_gap(r, t_b) gives the temperature whose interpolated gap is r x the bath's."""
    for t_b in (0.235, 0.5):
        for r in (1.0, 0.7, 0.3, 0.0):
            t = float(V.t_from_gap(r, t_b))
            g = float(V.equilibrium_abs_psi(t)) / float(V.equilibrium_abs_psi(t_b))
            assert abs(g - r) < 1e-9 or (r == 0.0 and abs(t - 1.0) < 1e-12)
