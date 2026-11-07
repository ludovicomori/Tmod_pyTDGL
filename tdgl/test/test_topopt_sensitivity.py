"""
test_topopt_sensitivity.py — do void regions keep their sensitivities?
=======================================================================
Density-based topopt only works if dJ/dx is informative in the void too:
if the gradient vanishes there, material can't grow back into it and the
optimizer freezes. TDGL makes this a real risk: epsilon enters the psi
equation as (epsilon - |psi|^2) psi, psi = 0 is a fixed point, so wherever a
void has driven psi to 0 the linear response to epsilon is ~ psi -> 0,
independent of the interpolation. This file measures dJ/dx at a RELAXED
state (t = 4, with gradient checkpointing) on the notch design from
test_topopt_material.py, region by region, for several material
definitions — and checks each definition's physics against the original
solver on a strip with the notch really cut out.

Run:
    pytest tdgl/test/test_topopt_sensitivity.py -v -s
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from tdgl.solver.jax_solver import (
    JAX_AVAILABLE,
    KLUJAX_AVAILABLE,
    JaxTDGLSolverScan,
    run_tdgl_scan_from_ops,
)
from tdgl.solver.solver import TDGLSolver
from tdgl.test.test_topopt_material import (
    NOTCH_HALF_LEN,
    NOTCH_X0,
    crowding_mask,
    cross_section_currents,
    in_notch,
    make_notched_strip,
)
from tdgl.test.test_topopt_physics import DT, LENGTH, make_solver, make_strip, run_dispatch_loop
from tdgl.topopt import (
    VacuumModel,
    current_crowding,
    density_to_material,
    edge_currents,
    superfluid_density,
    weighted_operator_data,
)

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


# ── checkpointing: exact, and actually saves memory ─────────────────────────

def test_checkpointing_is_exact_and_saves_memory():
    solver = make_solver(JaxTDGLSolverScan, make_strip(), 10)
    ops = solver._jax_ops
    mask = crowding_mask(ops, np.asarray(solver.sites))
    x0 = jnp.asarray(np.random.default_rng(5).uniform(0.3, 0.9, ops.areas.shape[0]))

    def make_objective(n_steps, k):
        def objective(x):
            m = density_to_material(x, ops, radius=1.0, beta=4.0, epsilon_min=-5.0,
                                    void_model=VacuumModel())
            psi, mu, _ = run_tdgl_scan_from_ops(
                jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), m.epsilon,
                jnp.asarray(solver.mu_boundary), ops, solver.gamma, solver.u, DT, n_steps,
                operator_data=m.operator_data, checkpoint_every=k)
            j_s, j_n = edge_currents(psi, mu, ops, m.operator_data)
            return current_crowding(j_s + j_n, ops, edge_mask=mask)
        return objective

    v0, g0 = jax.value_and_grad(make_objective(300, 0))(x0)
    for k in (20, 37):  # 37 doesn't divide 300: exercises the remainder path
        v, g = jax.value_and_grad(make_objective(300, k))(x0)
        dv, dg = abs(float(v - v0)), float(jnp.abs(g - g0).max() / jnp.abs(g0).max())
        print(f"\n  checkpoint_every={k}: |dJ| {dv:.1e}, max rel grad diff {dg:.1e}")
        # Before the klujax gauge fix this was 2e-4 (singular Neumann solve).
        assert dv < 1e-12 and dg < 1e-9

    mem = {}
    for k in (0, 45):
        compiled = jax.jit(jax.value_and_grad(make_objective(2000, k))).lower(x0).compile()
        mem[k] = compiled.memory_analysis().temp_size_in_bytes
    print(f"  grad temp memory, 2000 steps: plain {mem[0] / 1e9:.2f} GB, "
          f"checkpoint_every=45 {mem[45] / 1e9:.3f} GB ({mem[0] / mem[45]:.0f}x less)")
    assert mem[45] < mem[0] / 5
    print("PASS")


# ── sensitivity distribution at a relaxed state, per material definition ───

N_RELAX = 8000     # t = 4
CHECKPOINT = 90    # ~sqrt(N_RELAX)

MATERIALS = {
    # label: (epsilon_min, void_model, recommended for insulating voids)
    "normal metal (eps_min=-5)": (-5.0, None, False),
    "vacuum weights + eps_min=-5": (-5.0, VacuumModel(), False),
    "vacuum weights only, SIMP p=3": (None, VacuumModel(method="simp", p=3.0), True),
    "vacuum weights only, RAMP q=8": (None, VacuumModel(method="ramp", q=8.0), True),
}


@pytest.fixture(scope="module")
def notch_reference():
    device = make_notched_strip()
    psi, _ = run_dispatch_loop(make_solver(TDGLSolver, device, N_RELAX), N_RELAX)
    s = np.asarray(device.mesh.sites)
    near = (s[:, 0] > -0.5) & (s[:, 0] < NOTCH_X0 - 0.1) & (np.abs(s[:, 1]) < 2.0)
    return float((np.abs(psi[near]) ** 2).mean())


def region_masks(sites):
    x, y = sites[:, 0], sites[:, 1]
    depth = np.minimum(x - NOTCH_X0, NOTCH_HALF_LEN - np.abs(y))  # >0 inside the notch
    away_from_terminals = np.abs(y) < LENGTH / 2 - 2.0
    return {
        "deep void (>0.9 xi in)": in_notch(sites) & (depth > 0.9),
        "near void (<0.6 xi in)": in_notch(sites) & (depth <= 0.6),
        "interface (+-0.3 xi)": (np.abs(x - NOTCH_X0) < 0.3) & (np.abs(y) < NOTCH_HALF_LEN - 0.5),
        "solid (x < -1)": (x < -1.0) & away_from_terminals,
    }


@pytest.mark.parametrize("label", list(MATERIALS))
def test_void_sensitivity_at_relaxed_state(label, notch_reference):
    epsilon_min, void_model, recommended = MATERIALS[label]
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, N_RELAX)
    ops = solver._jax_ops
    sites = np.asarray(device.mesh.sites)
    mask = crowding_mask(ops, sites)
    x_notch = jnp.asarray(np.where(in_notch(sites), 0.0, 1.0))

    def run(x):
        m = density_to_material(x, ops, radius=0.5, beta=4.0, epsilon_min=epsilon_min,
                                void_model=void_model, filter_tol=1e-12, filter_maxiter=5000)
        psi, mu, hist = run_tdgl_scan_from_ops(
            jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), m.epsilon,
            jnp.asarray(solver.mu_boundary), ops, solver.gamma, solver.u, DT, N_RELAX,
            operator_data=m.operator_data, checkpoint_every=CHECKPOINT)
        return psi, mu, hist, m

    def objective(x):
        psi, mu, _, m = run(x)
        j_s, j_n = edge_currents(psi, mu, ops, m.operator_data)
        return current_crowding(j_s + j_n, ops, edge_mask=mask)

    psi, mu, hist, m = run(x_notch)
    assert not np.isnan(np.asarray(hist)).any(), "invalid psi steps"
    j_s, j_n = edge_currents(psi, mu, ops, m.operator_data)
    total, in_void = cross_section_currents(j_s + j_n, ops, sites)
    near = (sites[:, 0] > -0.5) & (sites[:, 0] < NOTCH_X0 - 0.1) & (np.abs(sites[:, 1]) < 2.0)
    psi2_near = float((np.abs(np.asarray(psi)[near]) ** 2).mean())

    g = np.abs(np.asarray(jax.grad(objective)(x_notch)))
    stats = {name: float(g[r].mean()) for name, r in region_masks(sites).items()}
    solid = stats["solid (x < -1)"]
    print(f"\n  [{label}]")
    print(f"    physics: <|psi|^2> beside notch {psi2_near:.3f} (real notch {notch_reference:.3f}), "
          f"{100 * in_void / total:.1f}% of current through notch")
    for name, v in stats.items():
        print(f"    mean |dJ/dx| {name:24s} {v:.2e}   ({v / solid:.1e} x solid)")

    assert np.all(np.isfinite(g))
    if recommended:
        # Physics: matches the real cut-out geometry...
        assert abs(psi2_near - notch_reference) < 0.02
        assert abs(in_void / total) < 0.01
        # ...and the void keeps its sensitivities (not deleted): deep void at
        # least a tenth of the solid, near-void above the solid.
        assert stats["deep void (>0.9 xi in)"] > 0.1 * solid
        assert stats["near void (<0.6 xi in)"] > solid
    print("PASS")


# ── topology change is continuous: superconductor <-> void ──────────────────

N_SWEEP = 4000  # t = 2
S_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)


@pytest.mark.parametrize("method", ["simp", "ramp"])
def test_topology_change_is_continuous(method):
    """Fade the notch from void (s=0) to superconductor (s=1) through the
    insulator material model — no filter or projection, so nothing smooths
    over a jump. Both a current objective (crowding) and a psi objective
    (density-weighted soft-min |psi|^2) must be continuous in s, with an AD
    derivative matching FD, and a non-negligible slope at the void end s=0
    (the optimizer can grow material back into a fully empty region)."""
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, N_SWEEP)
    ops = solver._jax_ops
    sites = np.asarray(device.mesh.sites)
    notch = jnp.asarray(in_notch(sites))
    edge_mask = crowding_mask(ops, sites)
    site_mask = jnp.asarray((np.abs(sites[:, 1]) < LENGTH / 2 - 0.3).astype(float))
    model = VacuumModel(method=method)

    def objectives(s):
        x_proj = jnp.where(notch, s, 1.0)
        od = weighted_operator_data(ops, x_proj, model)
        psi, mu, _ = run_tdgl_scan_from_ops(
            jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init),
            jnp.ones_like(x_proj), jnp.asarray(solver.mu_boundary), ops,
            solver.gamma, solver.u, DT, N_SWEEP, operator_data=od)
        j_s, j_n = edge_currents(psi, mu, ops, od)
        return jnp.stack([
            current_crowding(j_s + j_n, ops, edge_mask=edge_mask),
            superfluid_density(psi, ops, density=x_proj, site_mask=site_mask),
        ])

    values = np.array([np.asarray(objectives(jnp.float64(s))) for s in S_VALUES])
    names = ("crowding", "soft-min |psi|^2 (density-weighted)")
    print(f"\n  [{method}] J(s), s = notch density: 0 = void ... 1 = superconductor")
    for k, name in enumerate(names):
        print(f"    {name:36s} " + "  ".join(f"{v:.4f}" for v in values[:, k]))

    h = 1e-3
    for s in (0.0, 0.5):
        ad = np.asarray(jax.jacfwd(objectives)(jnp.float64(s)))
        fd = (np.asarray(objectives(jnp.float64(s + h)))
              - np.asarray(objectives(jnp.float64(s - h)))) / (2 * h)
        for k, name in enumerate(names):
            span = abs(values[-1, k] - values[0, k])
            print(f"    dJ/ds at s={s}: {name:36s} AD {ad[k]:+.4e}  FD {fd[k]:+.4e}  "
                  f"(|slope| / |J(1)-J(0)| = {abs(ad[k]) / span:.2f})")
            # Tiny slopes (the psi objective at s=0, ~1e-5) sit at the FD noise floor.
            assert abs(ad[k] - fd[k]) <= 5e-3 * abs(fd[k]) + 1e-9, (s, name)
            if s == 0.0 and k == 0:
                # Current-based objective: a restoring gradient out of a fully
                # void region. The density-weighted psi objective has ~none
                # (0.00 SIMP / 0.01 RAMP): with the (correct) cubic density
                # weight it only sees the void through the nearby solid's psi,
                # which is already ~0.99. The earlier "1.14" was the artifact
                # of a linear weight on decoupled void sites.
                assert abs(ad[k]) > 0.01 * span, f"{name}: vanishing slope at the void end"
    assert np.all(np.isfinite(values))
    print("PASS")
