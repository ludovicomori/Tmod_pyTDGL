"""The nonlinear stack (kinetic/stack_nl.py): linear limit, exact energy, and a hand value."""

import numpy as np
import jax.numpy as jnp
from scipy.optimize import brentq

from kinetic import materials as M
from kinetic import stack as ST
from kinetic import stack_nl as SNL
from kinetic.tests.test_spatial3d import film_and_substrate


def nl_glass(pr, mat, h_K=1e-3):
    """An all-SiO2 (bulk glass) stack on the test prism."""
    nz = pr.dz.shape[0]
    a1, a3, ikb, vl3 = ST.layer_coefficients("SiO2", 1e6)
    s = dict(a1=np.full(nz, a1), a3=np.full(nz, a3), inv_kb2=np.full(nz, ikb), vl3=np.full(nz, vl3))
    return SNL.from_stack(mat, s, pr, h_K)


def test_linear_limit():
    """A small deposit: the nonlinear step equals the linear solver with C, kappa at T_b, up to the nonlinear
    correction, which is of the order of the excursion itself (here ~1e-5: relative difference < 1e-4)."""
    from tdgl.thermal.substrate import SubstrateParams, substrate_step
    _, _, sub = film_and_substrate()
    pr, mat = sub.prism, M.WSI
    st = nl_glass(pr, mat)
    nz, n = pr.dz.shape[0], pr.areas.shape[0]
    T = mat.T_b
    C = M.SIO2_GLASS.c(T) / mat.c_film(T)
    kap = M.SIO2_GLASS.kappa(T) * st.kscale
    sp = SubstrateParams(C=jnp.full(nz, C), kappa=jnp.full(nz, kap), delta=st.delta, h_K=st.h_K)
    P = jnp.zeros((nz, n)).at[1, n // 2].set(2e-5)
    th = jnp.ones((nz, n))
    a, b = th, th
    for _ in range(5):
        a = SNL.step(st, a, 0.1, P)
        b = substrate_step(b, 0.1, pr, sp, power=P, tol=1e-13, maxiter=5000)
    exc = float(jnp.max(b - 1))
    assert 1e-6 < exc < 1e-4
    assert float(jnp.max(jnp.abs(a - b))) < 10 * exc * exc + 1e-12 and float(jnp.max(jnp.abs(a - b))) < 1e-4 * exc


def test_energy_conservation_large_deposit():
    """A deposit heating a cell far above T_b: stored energy + what left through the cold plate = input (1e-8)."""
    _, _, sub = film_and_substrate()
    pr, mat = sub.prism, M.WSI
    st = nl_glass(pr, mat)
    nz, n = pr.dz.shape[0], pr.areas.shape[0]
    E_in = 50.0
    th = jnp.ones((nz, n))
    dt, out = 0.1, 0.0
    P = jnp.zeros((nz, n)).at[1, n // 2].set(E_in / dt)
    th = SNL.step(st, th, dt, P)
    assert float(jnp.max(th)) > 3.0                                   # well into the nonlinear regime
    out += dt * float(jnp.sum(SNL.bottom_power(st, th)))
    for _ in range(50):
        th = SNL.step(st, th, dt, jnp.zeros((nz, n)))
        out += dt * float(jnp.sum(SNL.bottom_power(st, th)))
    assert abs((float(SNL.energy(st, th)) + out) / E_in - 1) < 1e-8


def test_hand_value_isolated_cell():
    """An insulated cell (conductivities ~0): the energy E heats it to the T that solves
    E(T) - E(T_b) = E c_f T_b delta / (dz a)  (c = a1 T + a3 T^3), not to the constant-c value."""
    _, _, sub = film_and_substrate()
    pr, mat = sub.prism, M.WSI
    st = nl_glass(pr, mat)._replace(inv_kb2=jnp.full(pr.dz.shape[0], 1e30), vl3=jnp.full(pr.dz.shape[0], np.inf),
                                    h_K=1e-30)
    nz, n = pr.dz.shape[0], pr.areas.shape[0]
    k, i, E_in, dt = 2, n // 2, 1.0, 0.1
    P = jnp.zeros((nz, n)).at[k, i].set(E_in / dt)
    th = SNL.step(st, jnp.ones((nz, n)), dt, P)
    vol = float(pr.dz[k] / st.delta * pr.areas[i])
    a1, a3 = float(st.a1[k]), float(st.a3[k])
    E = lambda T: a1 * T**2 / 2 + a3 * T**4 / 4
    target = E(st.T_b) + E_in * st.c_f * st.T_b / vol
    T_hand = brentq(lambda T: E(T) - target, st.T_b, 1e4)
    assert abs(float(th[k, i]) * st.T_b / T_hand - 1) < 1e-8
    T_lin = st.T_b + E_in * st.c_f * st.T_b / vol / (a1 * st.T_b + a3 * st.T_b**3)
    assert T_lin > 10 * T_hand                                        # the constant-c answer is far off
