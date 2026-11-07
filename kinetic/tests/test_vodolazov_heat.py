"""Vodolazov's two-temperature model (kinetic/vodolazov_heat.py) and the coupled options (run_coupled tdgl=)."""

import numpy as np
import jax.numpy as jnp
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from kinetic import spatial as S
from kinetic import vodolazov_heat as VH

COARSE = dict(dE=0.5, E_max=10.0)


def film(nx=9, ny=3, h=0.5, tau_esc=np.inf):
    sites, areas, L = S.rect_mesh(nx, ny, h)
    N = len(areas)
    m = S.build_mesh(areas, np.ones(N, bool), L, L, np.ones(N), match=S.TwoTempMatch(tau_esc=tau_esc), **COARSE)
    return sites, m


def test_condensation_energy_and_ks_hand_values():
    """E_s(T, Delta_BCS(T)) by the 48-point quadrature equals the direct integration of his Eq. 26
    (examples/kinetic/reproduce_vodolazov.Es_exact) to 1e-5; k_s / k_n against scipy's quad, and its limits."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "kinetic"))
    import reproduce_vodolazov as RV
    from kinetic import zerod as Z
    for t in (0.2, 0.5, 0.8):
        d = float(Z.bcs_gap(t))
        assert abs(float(VH.condensation_energy(jnp.asarray(t), jnp.asarray(d))) - RV.Es_exact(t)) < 1e-5
    for T, d in ((0.5, 1.764), (1.0, 0.8), (0.3, 1.2)):
        I = quad(lambda e: e**2 * np.exp(e / T) / (np.exp(e / T) + 1) ** 2, 0, d)[0]
        hand = 1 - 6 / (np.pi**2 * T**3) * I
        assert abs(float(VH.ks_factor(jnp.asarray(T), jnp.asarray(d))) - hand) < 1e-9
    assert float(VH.ks_factor(jnp.asarray(0.7), jnp.asarray(0.0))) == 1.0      # no gap: normal conduction
    assert abs(float(VH.ks_factor(jnp.asarray(50.0), jnp.asarray(1.0))) - 1) < 1e-4


def test_closed_film_conserves_energy_and_reaches_the_common_temperature():
    """No escape, no contacts, a deposit in the electrons: u_e + u_ph is conserved, and the film relaxes to the
    common T with u_e(T, d) + u_ph(T) = total (hand root), at a fixed gap."""
    sites, m = film()
    N = m.areas.shape[0]
    step = VH.make_stepper(m, contacts=False, escape=False)
    d = jnp.full(N, 0.6)
    s = VH.equilibrium(m, d)
    tot = lambda s: sum(VH.energies(m, s))
    E0 = tot(s)
    q = jnp.full(N, 2.0)
    s = step(s, 0.1, q=q, delta_w=d)
    dep = float(jnp.sum(m.areas * q))
    for _ in range(60):
        s = step(s, 2.0, delta_w=d)
    assert abs((tot(s) - E0) / dep - 1) < 1e-10
    u = float(s.u_e[0] + s.u_ph[0])
    Tc = brentq(lambda T: float(VH.electron_energy(jnp.asarray([T]), jnp.asarray([0.6]))[0])
                + m.g.beta * np.pi**4 * T**4 / 15 - u, 0.2, 20)
    assert float(jnp.max(jnp.abs(s.Te - Tc))) < 1e-6 and float(jnp.max(jnp.abs(s.Tph - Tc))) < 1e-6


def test_latent_heat_of_the_condensate():
    """At fixed electron energy, a drop of the gap from d1 to d2 lowers T_e to the root of
    pi^2 T^2 / 12 - E_s(T, d2) = u_e (the condensation energy released into... absorbed from the electrons)."""
    sites, m = film()
    N = m.areas.shape[0]
    step = VH.make_stepper(m, contacts=False, escape=False)
    s = VH.equilibrium(m, jnp.full(N, 1.2))._replace(Te=jnp.full(N, 0.7))
    s = s._replace(u_e=VH.electron_energy(s.Te, jnp.full(N, 1.2)), delta=jnp.full(N, 1.2))
    s = s._replace(Tph=s.Te, u_ph=m.c_ph * m.g.beta * np.pi**4 * s.Te**4 / 15)
    u = float(s.u_e[0])
    s2 = step(s, 1e-9, delta_w=jnp.full(N, 0.4))
    hand = brentq(lambda T: float(VH.electron_energy(jnp.asarray([T]), jnp.asarray([0.4]))[0]) - u, 0.05, 5)
    assert abs(float(s2.Te[0]) - hand) < 1e-7 and hand < 0.7


@pytest.mark.parametrize("heat", ["v2t", "kinetic"])
def test_coupled_modified_tdgl_at_the_bath(heat):
    """With no deposit and no Joule heating the bath is a fixed point: the coupled run with the modified TDGL
    (driven by the 2T electrons, or by the kinetic gap through t_from_gap) equals the plain modified-TDGL run at
    t = T_b (to 1e-10). It must start at the equilibrium |psi|: away from it the gap changes, and with the 2T model
    the condensation energy it releases or absorbs moves T_e (the latent heat, tested above)."""
    from kinetic import coupled as CP
    from kinetic import vodolazov as V
    from kinetic.tests.test_coupled import square_film
    solver = square_film()
    ops = solver._jax_ops
    N = ops.areas.shape[0]
    L = ops.mu_laplacian_bcoo
    km = S.build_mesh(np.asarray(ops.areas), np.ones(N, bool), L, L, np.ones(N), **COARSE)
    psi0 = jnp.full(N, float(V.equilibrium_abs_psi(km.p.T_b)), dtype=complex)
    mu0, mub = jnp.asarray(solver.mu_init), jnp.asarray(solver.mu_boundary)
    if heat == "v2t":
        step = VH.make_stepper(km)
        st = VH.equilibrium(km, VH.gap_from_psi(jnp.abs(psi0)))
    else:
        step = S.make_stepper(km)
        st = S.equilibrium(km)
    psi_c = CP.run_coupled(psi0, mu0, mub, ops, km, st, gamma=0.0, u=float(solver.u), dt=0.01, seg_steps=50,
                           n_seg=4, stepper=step, tdgl="modified")[0]
    VO = V.VodolazovOps(ops)
    ref = V.run(VO, psi0, mu0, jnp.full(N, km.p.T_b), mub, float(solver.u), 0.01, 200)[0]
    assert float(jnp.max(jnp.abs(psi_c - ref))) < 1e-10
