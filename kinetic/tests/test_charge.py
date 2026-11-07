"""Charge mode (kinetic/charge.py): hand calculations for the charge-imbalance equation and the phase term."""

import numpy as np
import jax.numpy as jnp

from kinetic import charge as Q
from kinetic import spatial as S


def chain(nx=121, h=0.5):
    sites, areas, L = S.rect_mesh(nx, 1, h)
    m = S.build_mesh(areas, np.ones(nx, bool), L, L, np.ones(nx), dE=0.5, E_max=10.0)
    return sites, m


def test_steady_decay_length():
    """A charge-imbalance source at the end of a chain decays by exactly q per site in the steady state,
    q + 1/q = 2 + h^2 / (D tau_Q) (the discrete exp(-x / Lambda_Q), Lambda_Q = sqrt(D tau_Q))."""
    h, tau = 0.5, 40.0
    sites, m = chain(h=h)
    cm = Q.ChargeMode(tau_Q0=tau)
    nw = m.wire_idx.shape[0]
    src = jnp.zeros(nw).at[0].set(1.0)
    phi = jnp.zeros(nw)
    for _ in range(600):                                   # 600 x 2 = 30 tau_Q: steady
        phi = Q.charge_step(m, phi, src, 2.0, cm)
    q = Q.decay_factor(m.D_e, tau, h)
    # sites 1..12: Phi stays >= 1e-4 of the source value (further out the CG tolerance, relative to the
    # source-dominated right-hand side, limits the relative accuracy of the tiny values)
    ratios = np.asarray(phi[2:13] / phi[1:12])
    assert np.max(np.abs(ratios / q - 1)) < 1e-8, (ratios[:3], q)
    lam = np.sqrt(m.D_e * tau)
    assert abs(-h / np.log(q) / lam - 1) < 0.01            # the continuum Lambda_Q for h << Lambda_Q


def test_uniform_source_steady_value():
    """Uniform conversion: the steady charge imbalance is Phi = tau_Q D' S exactly (and -> 0 as tau_Q -> 0)."""
    sites, m = chain(nx=11)
    for tau in (3.0, 1e-3):
        cm = Q.ChargeMode(tau_Q0=tau)
        src = jnp.full(11, 0.2)
        phi = jnp.zeros(11)
        for _ in range(200):
            phi = Q.charge_step(m, phi, src, max(tau, 1e-3) * 2.0, cm)
        assert float(jnp.max(jnp.abs(phi - tau * m.D_e * 0.2))) < 1e-9 * max(1.0, tau)


def _biased_strip():
    from tdgl.solver.jax_solver import JaxTDGLSolverScan
    from tdgl.test.test_topopt_physics import make_solver, make_strip
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, 400)
    ops = solver._jax_ops
    areas = np.asarray(ops.areas)
    L = ops.mu_laplacian_bcoo
    km = S.build_mesh(areas, np.ones(len(areas), bool), L, L, np.ones(len(areas)), dE=0.5, E_max=10.0)
    return device, solver, ops, km


def test_coupled_charge_mode_limits():
    """On the current-biased strip (kinetic film at the bath):
    (1) tau_Q -> 0 reproduces the coupled run without the charge mode (plain TDGL);
    (2) with tau_Q = 5 tau_0 the conversion happens where the normal current of the terminals becomes
        supercurrent: Phi is large at the two ends with opposite signs, and ~0 in the middle of the strip,
        where the supercurrent is uniform (div J_s = 0)."""
    from kinetic import coupled as CP
    from tdgl.test.test_topopt_physics import DT
    device, solver, ops, km = _biased_strip()
    psi0, mu0, mub = jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), jnp.asarray(solver.mu_boundary)
    kw = dict(gamma=float(solver.gamma), u=float(solver.u), dt=DT, seg_steps=100, n_seg=10)
    ref = CP.run_coupled(psi0, mu0, mub, ops, km, S.equilibrium(km), **kw)
    lim = CP.run_coupled(psi0, mu0, mub, ops, km, S.equilibrium(km), charge=Q.ChargeMode(tau_Q0=1e-9), **kw)
    assert float(jnp.max(jnp.abs(lim[0] - ref[0]))) < 1e-8
    out = CP.run_coupled(psi0, mu0, mub, ops, km, S.equilibrium(km), charge=Q.ChargeMode(tau_Q0=5.0), **kw)
    phi = np.asarray(out[-1])
    y = np.asarray(device.mesh.sites)[np.asarray(km.wire_idx), 1]
    top, bot, mid = phi[y > y.max() - 1.5], phi[y < y.min() + 1.5], phi[np.abs(y) < 1.0]
    assert np.sign(top.mean()) == -np.sign(bot.mean()) != 0
    assert np.abs(mid).max() < 0.1 * min(np.abs(top).max(), np.abs(bot).max()), (np.abs(mid).max(), top, bot)
    assert float(jnp.max(jnp.abs(out[0] - ref[0]))) > 1e-6          # and it does act back on psi


def test_uniform_phase_rotation_is_a_gauge():
    """A uniform Phi only rotates the global phase: |psi| and the supercurrent are unchanged."""
    from kinetic.tests.test_coupled import square_film
    solver = square_film()
    ops = solver._jax_ops
    N = ops.areas.shape[0]
    rng = np.random.default_rng(0)
    psi = jnp.asarray((0.8 + 0.1 * rng.standard_normal(N)) * np.exp(1j * 0.3 * rng.standard_normal(N)))
    psi2 = Q.phase_rotate(psi, jnp.full(N, 0.7), 0.3)
    assert float(jnp.max(jnp.abs(jnp.abs(psi2) - jnp.abs(psi)))) < 1e-14
    J1 = ops.get_supercurrent_jax(psi)
    J2 = ops.get_supercurrent_jax(psi2)
    assert float(jnp.max(jnp.abs(J1 - J2))) < 1e-12
