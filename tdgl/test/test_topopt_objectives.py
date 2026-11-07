"""
test_topopt_objectives.py — optional aggregations (mean / p-norm / KS)
=======================================================================
  1. `aggregate` limits: p-mean and KS bracket min..max, approach max (soft
     max) / min (soft min) as |p|, |rho| grow, p=1 is the mean.
  2. AD vs FD through the full pipeline (insulator-void material, biased
     strip) for current crowding with KS aggregation and for the soft-min
     superfluid density.

Run:
    pytest tdgl/test/test_topopt_objectives.py -v -s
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
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check
from tdgl.test.test_topopt_material import crowding_mask
from tdgl.test.test_topopt_physics import DT, LENGTH, make_solver, make_strip
from tdgl.topopt import (
    TopOptProblem,
    VacuumModel,
    aggregate,
    current_crowding,
    density_to_material,
    edge_currents,
    normal_dissipation,
    superfluid_density,
    supervelocity_peak,
    terminal_voltage,
    volume_constraint,
)
from tdgl.topopt.material import edge_weights

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


def test_aggregate_limits():
    rng = np.random.default_rng(0)
    v = jnp.asarray(rng.uniform(0.1, 2.0, 500))
    w = jnp.asarray(rng.uniform(0.5, 1.5, 500))
    vmin, vmax = float(v.min()), float(v.max())
    mean = float(aggregate(v, w, method="mean"))
    assert float(aggregate(v, w, method="pnorm", p=1.0)) == pytest.approx(mean)

    prev = mean
    for p in (2.0, 8.0, 32.0, 128.0):  # soft max, increasing toward max
        a = float(aggregate(v, w, method="pnorm", p=p))
        assert prev <= a <= vmax
        prev = a
    assert (vmax - prev) / vmax < 0.05

    prev = mean
    for p in (-2.0, -8.0, -32.0, -128.0):  # soft min, decreasing toward min
        a = float(aggregate(v, w, method="pnorm", p=p))
        assert vmin <= a <= prev
        prev = a
    assert (prev - vmin) / vmin < 0.1

    ks_max = float(aggregate(v, w, method="ks", ks_rho=50.0))
    ks_min = float(aggregate(v, w, method="ks", ks_rho=-50.0))
    print(f"\n  mean {mean:.3f}, min {vmin:.3f}, max {vmax:.3f}; "
          f"KS(+50) {ks_max:.3f}, KS(-50) {ks_min:.3f}, p-mean(-128) {prev:.3f}")
    assert mean <= ks_max <= vmax and vmin <= ks_min <= mean
    with pytest.raises(ValueError):
        aggregate(v, w, method="median")
    print("PASS")


def test_aggregate_ignores_masked_zeros_at_any_p():
    """Masked (zero-weight) entries with value 0 — e.g. pinned psi = 0
    terminal sites — must not produce inf/NaN, in value or gradient, even at
    strongly negative p (previously 0 * (1e-12)**p = 0 * inf = NaN for p <~ -26)."""
    rng = np.random.default_rng(1)
    v = jnp.asarray(np.concatenate([rng.uniform(0.3, 1.0, 50), np.zeros(10)]))
    w = jnp.asarray(np.concatenate([np.ones(50), np.zeros(10)]))
    vmin = float(v[:50].min())
    for p in (-8.0, -64.0, -128.0):
        a = float(aggregate(v, w, method="pnorm", p=p))
        g = np.asarray(jax.grad(lambda v: aggregate(v, w, method="pnorm", p=p))(v))
        assert np.isfinite(a) and np.all(np.isfinite(g)), p
        assert vmin <= a <= float(v[:50].max())
        assert np.all(g[50:] == 0.0)
    assert (a - vmin) / vmin < 0.05  # p = -128 is close to the true min
    print("PASS")


N_GRAD = 400


@pytest.mark.parametrize("which", ["crowding, KS", "superfluid density, soft min"])
def test_aggregated_objective_gradient(which):
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, N_GRAD)
    ops = solver._jax_ops
    sites = np.asarray(device.mesh.sites)
    edge_mask = crowding_mask(ops, sites)
    # Keep the near-terminal region, where psi is genuinely suppressed (a soft
    # min over |psi|^2 ~ 1 everywhere has a tiny, FD-noise-level gradient);
    # drop only the terminal sites themselves (pinned psi = 0, no gradient).
    site_mask = jnp.asarray((np.abs(sites[:, 1]) < LENGTH / 2 - 0.3).astype(float))
    psi0, mu0 = jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init)
    mu_b = jnp.asarray(solver.mu_boundary)

    # Crowding: insulator voids (weights only). Superfluid density: epsilon
    # also interpolated, so |psi|^2 actually varies with x within t=0.2 (with
    # epsilon = 1 everywhere it is still ~1, and the soft min's gradient,
    # ~5e-8, sits in FD noise). Both use RAMP, so its code paths get an FD
    # check too.
    if which.startswith("crowding"):
        material = dict(void_model=VacuumModel())
    else:
        material = dict(epsilon_min=-1.0, epsilon_method="ramp",
                        void_model=VacuumModel(method="ramp"))

    def objective(x):
        m = density_to_material(x, ops, radius=1.0, beta=4.0, **material,
                                filter_tol=1e-12, filter_maxiter=5000)
        psi, mu, _ = run_tdgl_scan_from_ops(
            psi0, mu0, m.epsilon, mu_b, ops, solver.gamma, solver.u, DT, N_GRAD,
            operator_data=m.operator_data)
        if which.startswith("crowding"):
            j_s, j_n = edge_currents(psi, mu, ops, m.operator_data)
            return current_crowding(j_s + j_n, ops, aggregation="ks", edge_mask=edge_mask)
        return superfluid_density(psi, ops, site_mask=site_mask)

    x0 = jnp.asarray(np.random.default_rng(6).uniform(0.3, 0.9, len(sites)))
    ad, fd, _ = finite_difference_gradient_check(objective, x0, n_samples=8, h=1e-3)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  [{which}] J(x0) = {float(objective(x0)):.4f}, max |dJ/dx| sampled "
          f"{np.abs(fd).max():.1e}, AD vs FD rel diff {rel:.1e}")
    assert rel < 1e-3, rel
    print("PASS")


# ── physical responses: supervelocity, terminal voltage, dissipation ────────

N_PHYS = 2000  # t = 1


def _physics(solver, x):
    ops = solver._jax_ops
    model = VacuumModel()
    m = density_to_material(jnp.asarray(x), ops, radius=0.5, beta=8.0, void_model=model,
                            filter_tol=1e-12, filter_maxiter=5000)
    psi, mu, hist = run_tdgl_scan_from_ops(
        jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), m.epsilon,
        jnp.asarray(solver.mu_boundary), ops, solver.gamma, solver.u, DT, N_PHYS,
        operator_data=m.operator_data, checkpoint_every=45)
    return m, psi, mu, hist, model


def test_cut_and_grey_designs_are_detected():
    """A band of void cut across the strip forces the current through void
    (normal current): the terminal voltage and dissipation must jump. A
    uniformly grey (weak) strip must raise the peak supervelocity. The
    normalized crowding factor is blind to both."""
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, N_PHYS)
    ops = solver._jax_ops
    sites = np.asarray(device.mesh.sites)
    src = jnp.asarray(np.asarray(solver.terminal_info[0].site_indices))
    drn = jnp.asarray(np.asarray(solver.terminal_info[1].site_indices))
    edge_mask = crowding_mask(ops, sites)
    designs = {
        "solid": np.ones(len(sites)),
        "cut (void band)": np.where(np.abs(sites[:, 1]) < 0.5, 0.0, 1.0),
        "grey (x=0.6)": np.where(np.abs(sites[:, 1]) < LENGTH / 2 - 1.5, 0.6, 1.0),
    }
    res = {}
    for label, x in designs.items():
        m, psi, mu, hist, model = _physics(solver, x)
        assert not np.isnan(np.asarray(hist)).any()
        j_s, j_n = edge_currents(psi, mu, ops, m.operator_data)
        res[label] = dict(
            V=float(terminal_voltage(mu, src, drn)),
            P=float(normal_dissipation(mu, ops, edge_weights(m.x_proj, ops.edges0, ops.edges1, model))),
            vs=float(supervelocity_peak(psi, ops, m.x_proj, edge_mask=edge_mask)),
            cc=float(current_crowding(j_s + j_n, ops, edge_mask=edge_mask)),
        )
        r = res[label]
        print(f"\n  {label:16s}: V {r['V']:+.3e}  P {r['P']:.3e}  peak v_s {r['vs']:.4f}  crowding {r['cc']:.3f}")
    s, c, g = res["solid"], res["cut (void band)"], res["grey (x=0.6)"]
    assert abs(c["V"]) > 10 * abs(s["V"]), "a cut must raise the terminal voltage"
    assert c["P"] > 10 * s["P"], "a cut must raise the dissipation"
    assert g["vs"] > 1.2 * s["vs"], "a weak (grey) conductor must raise the peak supervelocity"
    print("PASS")


@pytest.mark.parametrize("which", ["supervelocity", "voltage"])
def test_physical_response_gradients(which):
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, N_PHYS)
    ops = solver._jax_ops
    sites = np.asarray(device.mesh.sites)
    src = jnp.asarray(np.asarray(solver.terminal_info[0].site_indices))
    drn = jnp.asarray(np.asarray(solver.terminal_info[1].site_indices))
    edge_mask = crowding_mask(ops, sites)

    def objective(x):
        m, psi, mu, _, _ = _physics(solver, x)
        if which == "supervelocity":
            return supervelocity_peak(psi, ops, m.x_proj, edge_mask=edge_mask)
        return terminal_voltage(mu, src, drn)

    x0 = jnp.asarray(np.random.default_rng(8).uniform(0.5, 1.0, len(sites)))
    ad, fd, _ = finite_difference_gradient_check(objective, x0, n_samples=6, h=1e-3)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  [{which}] J = {float(objective(x0)):.4e}, AD vs FD rel diff {rel:.1e}")
    assert rel < 1e-3, rel
    print("PASS")


def test_responses_jacobian_matches_separate_gradients():
    """TopOptProblem.responses (one simulation, jax.jacrev) must give the same
    gradients as differentiating each function separately."""
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, 400)
    ops = solver._jax_ops
    src = jnp.asarray(np.asarray(solver.terminal_info[0].site_indices))
    drn = jnp.asarray(np.asarray(solver.terminal_info[1].site_indices))

    def sim(x, beta):
        m = density_to_material(x, ops, radius=0.5, beta=beta, void_model=VacuumModel())
        psi, mu, _ = run_tdgl_scan_from_ops(
            jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), m.epsilon,
            jnp.asarray(solver.mu_boundary), ops, solver.gamma, solver.u, DT, 400,
            operator_data=m.operator_data)
        return m, psi, mu

    def responses(x, beta):
        m, psi, mu = sim(x, beta)
        return jnp.stack([supervelocity_peak(psi, ops, m.x_proj),
                          terminal_voltage(mu, src, drn),
                          volume_constraint(m.x_proj, ops.areas, 0.9)])

    x0 = jnp.asarray(np.random.default_rng(9).uniform(0.5, 1.0, ops.areas.shape[0]))
    J = np.asarray(jax.jacrev(responses)(x0, 4.0))
    for k in range(3):
        g = np.asarray(jax.grad(lambda x: responses(x, 4.0)[k])(x0))
        diff = np.abs(J[k] - g).max() / np.abs(g).max()
        print(f"\n  response {k}: jacrev vs grad rel diff {diff:.1e}")
        assert diff < 1e-8  # floating-point summation order only (~1e-10 observed)
    # The optimizer accepts the responses form.
    TopOptProblem(responses=responses, n_constraints=2, n=ops.areas.shape[0])
    print("PASS")
