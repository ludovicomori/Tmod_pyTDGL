"""Kinetic model coupled to TDGL (KINETIC_ROADMAP K4): identities and a hand-calculated equilibrium."""

import tempfile

import jax.numpy as jnp
import numpy as np
import pytest

import kinetic as K
from kinetic import coupled as CP
from kinetic import spatial as S
from kinetic import zerod as Z

tdgl = pytest.importorskip("tdgl")
from tdgl.geometry import box  # noqa: E402
from tdgl.solver.jax_solver import JaxTDGLSolverScan, run_tdgl_scan_from_ops  # noqa: E402


def square_film(size=3.0, mesh=0.4, gamma=1.0):
    layer = tdgl.Layer(coherence_length=1.0, london_lambda=2.0, thickness=0.1, gamma=gamma)
    device = tdgl.Device("sq", layer=layer, film=tdgl.Polygon("film", points=box(size, size)), length_units="um")
    device.make_mesh(max_edge_length=mesh)
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        opts = tdgl.SolverOptions(solve_time=1.0, dt_init=0.01, dt_max=0.01, adaptive=False, output_file=f.name)
        solver = JaxTDGLSolverScan(device, opts)
    return solver


def kinetic_on(solver):
    ops = solver._jax_ops
    N = ops.areas.shape[0]
    L = ops.mu_laplacian_bcoo
    return S.build_mesh(np.asarray(ops.areas), np.ones(N, bool), L, L, np.ones(N), dE=0.5, E_max=10.0)


def test_bath_state_reproduces_isothermal_tdgl():
    """Kinetic film at the bath: eps = eps0 everywhere, so the coupled run equals plain TDGL (identity)."""
    solver = square_film()
    ops = solver._jax_ops
    km = kinetic_on(solver)
    psi0, mu0 = jnp.asarray(solver.psi_init) * 0.9, jnp.asarray(solver.mu_init)
    mub = jnp.asarray(solver.mu_boundary)
    psi_c, _, _, _ = CP.run_coupled(psi0, mu0, mub, ops, km, S.equilibrium(km), gamma=float(solver.gamma),
                                    u=float(solver.u), dt=0.01, seg_steps=50, n_seg=4)
    out = run_tdgl_scan_from_ops(psi0, mu0, jnp.ones(ops.areas.shape[0]), mub, ops, float(solver.gamma),
                                 float(solver.u), 0.01, 200)
    assert float(jnp.max(jnp.abs(psi_c - out[0]))) < 1e-10


def test_circuit_is_carried_across_segments():
    """Two-way readout: with the kinetic film at the bath (eps = eps0 everywhere), the segmented coupled run with a
    circuit must equal one uninterrupted scan with the same circuit (s carried from segment to segment)."""
    from tdgl.circuit import CircuitCoupling, probe_weights
    from tdgl.test.test_topopt_physics import DT, LENGTH, make_solver, make_strip
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, 400)
    ops = solver._jax_ops
    sites, areas = np.asarray(device.mesh.sites), np.asarray(ops.areas)
    N = len(areas)
    pa = probe_weights(sites, areas, np.abs(sites[:, 1] - (LENGTH / 2 - 2.5)) < 0.5)
    pb = probe_weights(sites, areas, np.abs(sites[:, 1] + (LENGTH / 2 - 2.5)) < 0.5)
    circ = CircuitCoupling(L=2.0, R=0.5, probe_a=pa, probe_b=pb)
    L = ops.mu_laplacian_bcoo
    km = S.build_mesh(areas, np.ones(N, bool), L, L, np.ones(N), dE=0.5, E_max=10.0)
    psi0, mu0, mub = jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), jnp.asarray(solver.mu_boundary)
    psi_c, mu_c, _, _, s_c = CP.run_coupled(psi0, mu0, mub, ops, km, S.equilibrium(km), gamma=float(solver.gamma),
                                            u=float(solver.u), dt=DT, seg_steps=100, n_seg=4, circuit=circ)
    psi_r, mu_r, _, s_r, _ = run_tdgl_scan_from_ops(psi0, mu0, jnp.ones(N), mub, ops, float(solver.gamma),
                                                    float(solver.u), DT, 400, circuit=circ)
    assert abs(s_c - float(s_r[-1])) < 1e-10
    assert float(jnp.max(jnp.abs(psi_c - psi_r))) < 1e-9
    assert s_c < 1.0                                 # the switch-on transient does divert some current


def test_uniform_hot_film_relaxes_to_hand_value():
    """Hand calculation: a film held at a thermal f(T = 0.8 T_c) (phonons too, so it stays there) gives
    eps_eff = eps0 (Delta(0.8 T_c) / Delta(0.5 T_c))^2 with the BCS gaps, and terminal-free TDGL relaxes to
    the uniform |psi|^2 = eps_eff."""
    solver = square_film()
    ops = solver._jax_ops
    N = ops.areas.shape[0]
    L = ops.mu_laplacian_bcoo
    # dE = 0.1 resolves the gap edge (dE = 0.5 is 5 % off in Delta(0.8)/Delta(0.5)); the state is uniform and
    # in equilibrium, so collisions and diffusion are exactly zero and are skipped
    km = S.build_mesh(np.asarray(ops.areas), np.ones(N, bool), L, L, np.ones(N), dE=0.1, E_max=12.0)
    s = Z.equilibrium(km.g, 0.8)
    state = S.SpatialState(jnp.tile(s.f, (N, 1)), jnp.tile(s.n, (N, 1)), 0.0)
    step = S.make_stepper(km, collisions=False, diffusion=False, escape=False)
    psi, _, state, _ = CP.run_coupled(jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init),
                                      jnp.asarray(solver.mu_boundary), ops, km, state, gamma=1.0,
                                      u=float(solver.u), dt=0.02, seg_steps=500, n_seg=8, stepper=step)
    eps = float(S.epsilon_sites(km, state.f)[0])
    hand = 1.0 * (K.bcs_gap(0.8) / K.bcs_gap(0.5)) ** 2
    got = float(jnp.mean(jnp.abs(psi) ** 2))
    assert abs(got / eps - 1) < 1e-4, (got, eps)          # TDGL equilibrium |psi|^2 = eps, uniform
    assert abs(eps / hand - 1) < 1e-2, (eps, hand)        # the kinetic eps = the BCS hand value
    assert float(jnp.std(jnp.abs(psi) ** 2)) < 1e-6
