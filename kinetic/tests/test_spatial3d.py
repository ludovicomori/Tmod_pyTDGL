"""Kinetic film on the 3D substrate (tdgl.thermal.substrate reused): energy budget and the bath limit."""

import numpy as np
import jax.numpy as jnp

from kinetic import spatial as S

COARSE = dict(dE=0.5, E_max=10.0)


def film_and_substrate(nx=15, ny=3, h=0.5, C=0.1, kappa=0.02, h_K=0.002, nz=6, tau_esc_2d=np.inf):
    from tdgl.thermal.substrate import Prism, SubstrateParams, graded_layers
    sites, areas, L = S.rect_mesh(nx, ny, h)
    N = len(areas)
    match = S.TwoTempMatch(tau_esc=tau_esc_2d)
    m = S.build_mesh(areas, np.ones(N, bool), L, L, np.ones(N), match=match, self_consistent_gap=False, **COARSE)
    r, c = np.asarray(L.indices[:, 0]), np.asarray(L.indices[:, 1])
    k = r < c
    edges = np.stack([r[k], c[k]], 1)
    dz = graded_layers(20.0, 0.5, 1.5)[:nz]
    pr = Prism(jnp.asarray(sites), jnp.asarray(areas), jnp.asarray(edges, dtype=jnp.int32),
               jnp.ones(len(edges)), jnp.asarray(dz))
    sp = SubstrateParams(C=jnp.full(len(dz), C), kappa=jnp.full(len(dz), kappa), delta=1.0, h_K=h_K)
    return sites, m, S.KineticSubstrate(pr, sp, match.C_e0 * match.ratio_ph_e)


def test_energy_budget_with_substrate():
    """Film (quasiparticles + phonons) + substrate + what left through the cold plate = initial + deposit
    (gap frozen; the film-substrate exchange is computed once and given to both sides). At the production
    segment (0.1 tau_0) this holds to ~1e-10; the collision step is conservative in exact arithmetic, but its
    linear solve (I - dt J) loses ~5e-8 per step at dt = 0.5 on a strongly non-equilibrium f (conditioning),
    which is why the step is kept at the coupling segment."""
    from tdgl.thermal.substrate import bottom_power
    sites, m, sub = film_and_substrate()
    step = S.make_stepper(m, contacts=False, substrate=sub)
    s = S.with_substrate(m, S.equilibrium(m), sub)
    total = lambda s: float(sum(S.energies(m, s)) + S.substrate_energy(m, s, sub))
    E0 = total(s)
    q = 0.3 * np.exp(-np.sum((sites - sites[len(sites) // 2]) ** 2, 1) / 0.5)
    dt = 0.1
    s = step(s, dt, q=q, E0=6.0, width=0.8)
    out = float(m.energy_unit * jnp.sum(bottom_power(s.theta_s, sub.prism, sub.params))) * dt
    for _ in range(150):
        s = step(s, dt)
        out += float(m.energy_unit * jnp.sum(bottom_power(s.theta_s, sub.prism, sub.params))) * dt
    dep = float(np.sum(np.asarray(m.areas) * q))
    assert float(jnp.max(s.theta_s[0])) > 1.0                       # the substrate did heat up
    assert abs((total(s) + out - E0) / dep - 1) < 1e-8


def test_massive_substrate_is_the_2d_bath():
    """Limit: a substrate with a huge heat capacity and conductivity stays at T_b, so the 3D film must reproduce
    the 2D film whose phonons escape with tau_esc = C_ph0 / g_top."""
    from tdgl.thermal.substrate import _vertical_g
    sites, m3, sub = film_and_substrate(C=1e8, kappa=1e8)
    _, _, g_top = _vertical_g(sub.prism, sub.params)
    _, m2, _ = film_and_substrate(tau_esc_2d=float(sub.C_ph0 / g_top))
    q = 0.3 * np.exp(-np.sum((sites - sites[len(sites) // 2]) ** 2, 1) / 0.5)
    st3 = S.make_stepper(m3, contacts=False, substrate=sub)
    st2 = S.make_stepper(m2, contacts=False)
    s3 = st3(S.with_substrate(m3, S.equilibrium(m3), sub), 0.5, q=q, E0=6.0, width=0.8)
    s2 = st2(S.equilibrium(m2), 0.5, q=q, E0=6.0, width=0.8)
    for _ in range(20):
        s3, s2 = st3(s3, 0.5), st2(s2, 0.5)
    assert float(jnp.max(jnp.abs(s3.n - s2.n))) < 1e-6 * float(jnp.max(s2.n))
    assert float(jnp.max(jnp.abs(s3.f - s2.f))) < 1e-8
