"""
test_topopt_material.py — vacuum void model + volume / current-crowding objectives
===================================================================================
Uses the current-biased strip from test_topopt_physics.py.

  1. Vacuum weighting is the identity at x=1, and keeps the mu Laplacian
     Neumann (zero row sums) and area-symmetric (D @ L symmetric, so CG
     still applies); CG still converges on the weighted system.
  2. Physics: a notch designed as x=0 on the full strip, with the vacuum
     model, reproduces the ORIGINAL NumPy solver on a strip with the notch
     actually cut out of the mesh — the normal-metal model doesn't.
  3. Objectives: volume fraction/constraint and current crowding, with
     AD-vs-FD through filter -> projection -> vacuum model -> scan (both
     Poisson backends).

Run:
    pytest tdgl/test/test_topopt_material.py -v -s
"""

import numpy as np
import pytest
import scipy.sparse as sp

import jax
import jax.numpy as jnp

import tdgl
from tdgl.geometry import box
from tdgl.solver.jax_solver import (
    JAX_AVAILABLE,
    KLUJAX_AVAILABLE,
    JaxTDGLSolverScan,
    _mu_poisson_solve_cg,
    mu_poisson_relative_residual,
    run_tdgl_scan_from_ops,
)
from tdgl.solver.solver import TDGLSolver
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check
from tdgl.test.test_topopt_physics import (
    DT,
    LENGTH,
    WIDTH,
    make_solver,
    make_strip,
    run_dispatch_loop,
)
from tdgl.topopt import (
    VacuumModel,
    current_crowding,
    density_to_material,
    edge_currents,
    simp_interpolate_epsilon,
    volume_constraint,
    volume_fraction,
    weighted_operator_data,
)

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]

EPSILON_MIN = -5.0
NOTCH_X0 = 0.5          # notch occupies x > NOTCH_X0, |y| < NOTCH_HALF_LEN
NOTCH_HALF_LEN = 3.0
TERMINAL_KEEPOUT = 1.5  # exclude edges this close to the terminals from crowding


def in_notch(sites):
    return (sites[:, 0] > NOTCH_X0) & (np.abs(sites[:, 1]) < NOTCH_HALF_LEN)


def make_notched_strip() -> tdgl.Device:
    layer = tdgl.Layer(coherence_length=1.0, london_lambda=2.0, thickness=0.1)
    notch = box(2.0, 2 * NOTCH_HALF_LEN, center=(NOTCH_X0 + 1.0, 0))
    film = tdgl.Polygon("film", points=box(WIDTH, LENGTH)).difference(notch).resample(401)
    source = tdgl.Polygon("source", points=box(WIDTH, 1e-2, center=(0, LENGTH / 2)))
    drain = source.scale(yfact=-1).set_name("drain")
    device = tdgl.Device(
        "notched", layer=layer, film=film, terminals=[source, drain], length_units="um"
    )
    device.make_mesh(max_edge_length=0.5, smooth=100)
    return device


def crowding_mask(jax_ops, sites):
    y_mid = 0.5 * (sites[np.asarray(jax_ops.edges0), 1] + sites[np.asarray(jax_ops.edges1), 1])
    return jnp.asarray((np.abs(y_mid) < LENGTH / 2 - TERMINAL_KEEPOUT).astype(float))


def cross_section_currents(j, jax_ops, sites):
    """Current through the cut y=0: (total, part carried by edges with
    midpoint at x > NOTCH_X0 + 0.25, i.e. inside the notch)."""
    e0, e1 = np.asarray(jax_ops.edges0), np.asarray(jax_ops.edges1)
    y0, y1 = sites[e0, 1], sites[e1, 1]
    crosses = y0 * y1 < 0
    flux = np.asarray(j) * np.asarray(jax_ops.dual_edge_lengths) * np.sign(y1 - y0)
    x_mid = 0.5 * (sites[e0, 0] + sites[e1, 0])
    return flux[crosses].sum(), flux[crosses & (x_mid > NOTCH_X0 + 0.25)].sum()


# ── 1. operator weighting: structure ─────────────────────────────────────────

def test_unit_density_leaves_operators_unchanged():
    ops = make_solver(JaxTDGLSolverScan, make_strip(), 10)._jax_ops
    x = jnp.ones(ops.areas.shape[0])
    for name, a, b in zip(ops.operator_data()._fields, weighted_operator_data(ops, x),
                          ops.operator_data()):
        diff = float(jnp.abs(a - b).max())
        print(f"  {name}: max diff at x=1 = {diff:.1e}")
        assert diff < 1e-12, name
    print("PASS")


def test_weighted_mu_laplacian_is_neumann_and_area_symmetric():
    ops = make_solver(JaxTDGLSolverScan, make_strip(), 10)._jax_ops
    n = ops.areas.shape[0]
    x = jnp.asarray(np.random.default_rng(3).uniform(0, 1, n))
    Ax = np.asarray(weighted_operator_data(ops, x).mu_lap_Ax)
    L = sp.coo_matrix((Ax, (np.asarray(ops._mu_lap_Ai), np.asarray(ops._mu_lap_Aj))),
                      shape=(n, n)).toarray()
    DL = np.asarray(ops.areas)[:, None] * L
    scale = np.abs(L).max()
    row_sum = np.abs(L.sum(axis=1)).max() / scale
    asym = np.abs(DL - DL.T).max() / np.abs(DL).max()
    print(f"\n  weighted mu Laplacian: max |row sum| {row_sum:.1e}, D@L asymmetry {asym:.1e}")
    assert row_sum < 1e-12 and asym < 1e-12
    print("PASS")


def test_cg_converges_on_vacuum_weighted_system():
    """The vacuum weighting worsens conditioning by ~1/weight_min. Without the
    Jacobi preconditioner the default maxiter=1000 stalled at a 7e-2 residual
    on this half-void design (needed ~5000); with it, 1000 must suffice."""
    solver = make_solver(JaxTDGLSolverScan, make_strip(), 10)
    ops = solver._jax_ops
    sites = np.asarray(solver.sites)
    x = jnp.asarray(np.where(sites[:, 0] < 0, 1.0, 0.0))
    od = weighted_operator_data(ops, x, VacuumModel(weight_min=1e-3))
    from jax.experimental.sparse import BCOO
    L = BCOO((od.mu_lap_Ax, jnp.stack([ops._mu_lap_Ai, ops._mu_lap_Aj], axis=1)),
             shape=ops.mu_laplacian_bcoo.shape)
    areas = np.asarray(ops.areas)
    r = np.random.default_rng(0).standard_normal(areas.shape[0])
    rhs = jnp.asarray(r - (areas * r).sum() / areas.sum())
    residuals = {}
    for maxiter in (1000, 5000, 20000):
        mu = _mu_poisson_solve_cg(L, ops.areas, rhs, tol=1e-8, maxiter=maxiter)
        residuals[maxiter] = float(mu_poisson_relative_residual(L, mu, rhs))
        print(f"  weight_min=1e-3, maxiter={maxiter}: relative residual {residuals[maxiter]:.1e}")
    assert residuals[1000] < 1e-6
    print("PASS")


# ── 2. physics: vacuum model vs a real notched geometry ─────────────────────

N_NOTCH = 8000  # t = 4


def test_vacuum_model_matches_real_notched_geometry():
    # Reference: ORIGINAL NumPy solver, notch removed from the mesh.
    ref_device = make_notched_strip()
    psi_ref, _ = run_dispatch_loop(make_solver(TDGLSolver, ref_device, N_NOTCH), N_NOTCH)
    s_ref = np.asarray(ref_device.mesh.sites)
    near_ref = (s_ref[:, 0] > -0.5) & (s_ref[:, 0] < NOTCH_X0 - 0.1) & (np.abs(s_ref[:, 1]) < 2.0)
    psi2_ref = float((np.abs(psi_ref[near_ref]) ** 2).mean())

    # Designs on the full strip.
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, N_NOTCH)
    ops = solver._jax_ops
    sites = np.asarray(device.mesh.sites)
    near = (sites[:, 0] > -0.5) & (sites[:, 0] < NOTCH_X0 - 0.1) & (np.abs(sites[:, 1]) < 2.0)
    mask = crowding_mask(ops, sites)
    x_notch = jnp.asarray(np.where(in_notch(sites), 0.0, 1.0))
    x_full = jnp.ones(len(sites))

    cases = {
        "uniform film": (x_full, None),
        "notch, normal metal": (x_notch, None),
        "notch, vacuum": (x_notch, weighted_operator_data(ops, x_notch, VacuumModel())),
    }
    res = {}
    for label, (x, od) in cases.items():
        eps = simp_interpolate_epsilon(x, epsilon_min=EPSILON_MIN)
        psi, mu, hist = run_tdgl_scan_from_ops(
            jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), eps,
            jnp.asarray(solver.mu_boundary), ops, solver.gamma, solver.u, DT, N_NOTCH,
            operator_data=od,
        )
        assert not np.isnan(np.asarray(hist)).any(), f"{label}: invalid psi steps"
        j_s, j_n = edge_currents(psi, mu, ops, od)
        j = j_s + j_n
        total, in_void = cross_section_currents(j, ops, sites)
        res[label] = dict(
            psi2=float((np.abs(np.asarray(psi)[near]) ** 2).mean()),
            total=total, void_share=in_void / total,
            crowding=float(current_crowding(j, ops, edge_mask=mask)),
        )

    print(f"\n  reference (NumPy, notch cut from mesh): <|psi|^2> beside notch = {psi2_ref:.3f}")
    for label, r in res.items():
        print(f"  {label:20s}: <|psi|^2> beside notch {r['psi2']:.3f}, current at y=0 "
              f"{r['total']:.4f} ({100 * r['void_share']:.1f}% through notch), "
              f"crowding factor {r['crowding']:.3f}")

    metal, vac, uni = res["notch, normal metal"], res["notch, vacuum"], res["uniform film"]
    # Same total current through the cut in every case (conservation).
    for r in res.values():
        assert abs(r["total"] - uni["total"]) / abs(uni["total"]) < 0.02
    assert vac["void_share"] < 0.02, "vacuum model leaks current into the void"
    assert metal["void_share"] > 5 * vac["void_share"]
    # psi beside the notch: vacuum ~ real geometry, and closer than normal metal.
    assert abs(vac["psi2"] - psi2_ref) < 0.05
    assert abs(vac["psi2"] - psi2_ref) < abs(metal["psi2"] - psi2_ref)
    # A notch concentrates current.
    assert vac["crowding"] > uni["crowding"]
    print("PASS")


# ── 3. objectives ────────────────────────────────────────────────────────────

def test_volume_fraction_and_constraint():
    ops = make_solver(JaxTDGLSolverScan, make_strip(), 10)._jax_ops
    n = ops.areas.shape[0]
    assert float(volume_fraction(0.3 * jnp.ones(n), ops.areas)) == pytest.approx(0.3)
    assert float(volume_constraint(0.3 * jnp.ones(n), ops.areas, 0.5)) == pytest.approx(-0.4)

    def vol(x):
        m = density_to_material(x, ops, radius=1.0, beta=4.0, epsilon_min=EPSILON_MIN,
                                filter_tol=1e-12, filter_maxiter=5000)
        return volume_fraction(m.x_proj, ops.areas)

    x0 = jnp.asarray(np.random.default_rng(4).uniform(0.2, 0.8, n))
    ad, fd, _ = finite_difference_gradient_check(vol, x0, n_samples=8, h=1e-4)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  volume fraction through filter+projection: AD vs FD rel diff {rel:.1e}")
    assert rel < 1e-5
    print("PASS")


N_GRAD = 400


@pytest.mark.parametrize("poisson_backend", ["klujax", "cg"])
def test_crowding_gradient_through_vacuum_model(poisson_backend):
    device = make_strip()
    kw = dict(poisson_backend=poisson_backend)
    if poisson_backend == "cg":
        kw.update(cg_tol=1e-13, cg_maxiter=20000)
    solver = make_solver(JaxTDGLSolverScan, device, N_GRAD, **kw)
    ops = solver._jax_ops
    sites = np.asarray(device.mesh.sites)
    mask = crowding_mask(ops, sites)
    psi0, mu0 = jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init)
    mu_b = jnp.asarray(solver.mu_boundary)

    def run(x):
        m = density_to_material(x, ops, radius=1.0, beta=4.0, epsilon_min=EPSILON_MIN,
                                void_model=VacuumModel(), filter_tol=1e-12, filter_maxiter=5000)
        psi, mu, hist = run_tdgl_scan_from_ops(
            psi0, mu0, m.epsilon, mu_b, ops, solver.gamma, solver.u, DT, N_GRAD,
            poisson_backend, solver.cg_tol, solver.cg_atol, solver.cg_maxiter,
            operator_data=m.operator_data,
        )
        return psi, mu, hist, m

    def objective(x):
        psi, mu, _, m = run(x)
        j_s, j_n = edge_currents(psi, mu, ops, m.operator_data)
        return current_crowding(j_s + j_n, ops, edge_mask=mask)

    x0 = jnp.asarray(np.random.default_rng(2).uniform(0.3, 0.9, len(sites)))
    assert not np.isnan(np.asarray(run(x0)[2])).any(), "invalid psi steps"
    ad, fd, _ = finite_difference_gradient_check(objective, x0, n_samples=8, h=1e-3)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  [{poisson_backend}] crowding J(x0) = {float(objective(x0)):.4f}")
    print(f"  AD: {ad}\n  FD: {fd}\n  max abs diff / max |FD| = {rel:.2e}")
    assert rel < 1e-3, rel
    print("PASS")
