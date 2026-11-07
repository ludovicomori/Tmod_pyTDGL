"""
test_topopt_physics.py — topopt pipeline audit on a current-biased device
==========================================================================
The other JAX tests use a terminal-free film with psi=1, mu=0, epsilon=1 —
an exact fixed point, so nothing evolves and mu (the Poisson solve) is
identically zero. This file checks each topopt stage on a state that
actually evolves: a strip with source/drain terminals and a bias current.

  1. Bias current reaches the scan path; scan == JAX loop == NumPy solver,
     and CG == klujax, with nonzero mu.
  2. Density filter: area-weighted mass conservation, [0, 1] bounds.
  3. Density filter: step response vs the analytic 1D Helmholtz Green's
     function, on two mesh resolutions (length scale + mesh independence).
  4. SIMP x=0 regions actually suppress superconductivity (|psi|^2 -> 0);
     prints the proximity profile and how much current the "void" carries.
  5. AD vs FD for a current-crowding objective through the whole pipeline
     (filter -> projection -> SIMP -> biased scan -> currents), plus where
     the sensitivity lives (void / interface / solid).

Run:
    pytest tdgl/test/test_topopt_physics.py -v -s
"""

import tempfile

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import tdgl
from tdgl.geometry import box
from tdgl.solver.jax_solver import (
    JAX_AVAILABLE,
    KLUJAX_AVAILABLE,
    JaxTDGLSolver,
    JaxTDGLSolverScan,
    run_tdgl_scan_from_ops,
)
from tdgl.solver.runner import RunningState
from tdgl.solver.solver import TDGLSolver
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check
from tdgl.topopt.density import density_pipeline, density_to_epsilon, filter_density

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]

WIDTH = 4.0
LENGTH = 12.0
MESH_EDGE = 0.5
CURRENT = 5.0  # uA, source -> drain
# Largest fixed dt the NumPy solver accepts on this biased strip is between
# 5e-4 (stable, results identical to 1e-4) and 1e-3 (fails at t~0.08) —
# 100x below the dt=0.05 the terminal-free tests get away with.
DT = 5e-4


def make_strip(mesh_edge: float = MESH_EDGE) -> tdgl.Device:
    layer = tdgl.Layer(coherence_length=1.0, london_lambda=2.0, thickness=0.1)
    film = tdgl.Polygon("film", points=box(WIDTH, LENGTH)).resample(401)
    source = tdgl.Polygon("source", points=box(WIDTH, 1e-2, center=(0, LENGTH / 2)))
    drain = source.scale(yfact=-1).set_name("drain")
    device = tdgl.Device(
        "strip", layer=layer, film=film, terminals=[source, drain], length_units="um"
    )
    device.make_mesh(max_edge_length=mesh_edge, smooth=100)
    return device


def make_square(mesh_edge: float, size: float = 12.0) -> tdgl.Device:
    boundary_points = max(101, int(6 * size / mesh_edge))
    layer = tdgl.Layer(coherence_length=1.0, london_lambda=2.0, thickness=0.1)
    film = tdgl.Polygon("film", points=box(size, size, points=boundary_points))
    device = tdgl.Device("square", layer=layer, film=film, length_units="um")
    device.make_mesh(max_edge_length=mesh_edge)
    return device


def make_solver(cls, device, n_steps, *, biased=True, **kwargs):
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        options = tdgl.SolverOptions(
            solve_time=n_steps * DT,
            dt_init=DT,
            dt_max=DT,
            adaptive=False,
            save_every=n_steps + 1,
            output_file=f.name,
            current_units="uA",
        )
        if biased:
            kwargs["terminal_currents"] = dict(source=CURRENT, drain=-CURRENT)
        return cls(device, options, **kwargs)


def run_dispatch_loop(solver, n_steps):
    psi = solver.psi_init.copy()
    mu = solver.mu_init.copy()
    sc = np.zeros(solver.num_edges)
    nc = np.zeros(solver.num_edges)
    ai = np.zeros((solver.num_edges, 2))
    dt = DT
    rs = RunningState({"dt": 1}, n_steps)
    for step in range(n_steps):
        r = solver.update(
            {"step": step, "time": step * dt}, rs, dt,
            psi=psi, mu=mu, supercurrent=sc,
            normal_current=nc, induced_vector_potential=ai,
        )
        dt, psi, mu, sc, nc, ai = (
            r.dt, r.psi, r.mu, r.supercurrent, r.normal_current, r.A_induced
        )
    return np.asarray(psi), np.asarray(mu)


def edge_current(jax_ops, psi, mu):
    """Total (super + normal) current density on each edge, dA/dt = 0."""
    return jax_ops.get_supercurrent_jax(psi) - jax_ops.mu_gradient_bcoo @ mu


def centered(mu):
    mu = np.asarray(mu)
    return mu - mu.mean()


# ── 1. bias current reaches the scan; all backends agree on an evolving state ──

N_LOOP = 400


def test_bias_current_reaches_scan_and_matches_loops():
    device = make_strip()
    np_solver = make_solver(TDGLSolver, device, N_LOOP)
    jl_solver = make_solver(JaxTDGLSolver, device, N_LOOP)
    sc_solver = make_solver(JaxTDGLSolverScan, device, N_LOOP)
    cg_solver = make_solver(
        JaxTDGLSolverScan, device, N_LOOP,
        poisson_backend="cg", cg_tol=1e-12, cg_maxiter=5000,
    )
    print(f"\nstrip mesh: {len(device.mesh.sites)} sites, {N_LOOP} steps, dt={DT}")

    assert np.abs(np.asarray(sc_solver.mu_boundary)).max() > 0, (
        "JaxTDGLSolverScan.mu_boundary is all zero: the bias current never "
        "reaches the scan path"
    )

    psi_np, mu_np = run_dispatch_loop(np_solver, N_LOOP)
    psi_jl, mu_jl = run_dispatch_loop(jl_solver, N_LOOP)
    psi_sc, mu_sc, _ = sc_solver.solve_scan(N_LOOP, dt=DT)
    psi_cg, mu_cg, _ = cg_solver.solve_scan(N_LOOP, dt=DT)

    mu_range = float(np.ptp(mu_np))
    print(f"mu range (NumPy reference): {mu_range:.3e}   min|psi|: {np.abs(psi_np).min():.3f}")
    assert mu_range > 1e-3, "mu is ~0: the test state is not exercising the Poisson solve"

    for name, psi, mu in [("jax loop", psi_jl, mu_jl), ("scan/klujax", psi_sc, mu_sc),
                          ("scan/cg", psi_cg, mu_cg)]:
        d_psi = float(np.abs(np.abs(np.asarray(psi)) - np.abs(psi_np)).max())
        d_mu = float(np.abs(centered(mu) - centered(mu_np)).max())
        print(f"  {name:12s} vs NumPy: |psi| {d_psi:.2e}   mu (centered) {d_mu:.2e}")
        assert d_psi < 1e-6, f"{name}: |psi| diff {d_psi:.2e}"
        assert d_mu < 1e-6 * max(1.0, mu_range), f"{name}: mu diff {d_mu:.2e}"
    print("PASS")


# ── 2. filter: mass conservation and bounds ─────────────────────────────────

def test_filter_conserves_mass_and_stays_in_bounds():
    solver = make_solver(JaxTDGLSolverScan, make_strip(), 10)
    ops = solver._jax_ops
    areas = np.asarray(ops.areas)
    n = areas.shape[0]
    rng = np.random.default_rng(1)
    designs = {
        "uniform random": rng.uniform(0, 1, n),
        "binary random": (rng.uniform(0, 1, n) > 0.5).astype(float),
    }
    for label, x in designs.items():
        for radius in (0.5, 1.0, 3.0):
            xf = np.asarray(filter_density(jnp.asarray(x), ops, radius, tol=1e-12, maxiter=5000))
            mass_err = abs((areas * xf).sum() - (areas * x).sum()) / (areas * x).sum()
            print(f"  {label:15s} r={radius}: mass rel err {mass_err:.1e}  "
                  f"range [{xf.min():.4f}, {xf.max():.4f}]")
            assert mass_err < 1e-8
            assert xf.min() >= -1e-9 and xf.max() <= 1 + 1e-9
    print("PASS")


# ── 3. filter: analytic step response, two meshes ───────────────────────────

FILTER_R = 1.5


def test_filter_step_response_matches_1d_greens_function():
    """For a step x = H(s) in s = x-coordinate, the 1D Helmholtz filter
    (1 - r^2 d^2/ds^2) gives 1 - exp(-s/r)/2 for s>0, exp(s/r)/2 for s<0.
    The film is translation-invariant in y (Neumann walls), so the 2D filter
    must reproduce it. Error should shrink with mesh refinement — that's the
    mesh-independence property the filter exists for."""
    errors = {}
    for mesh_edge in (0.6, 0.3):
        device = make_square(mesh_edge)
        solver = make_solver(JaxTDGLSolverScan, device, 10, biased=False)
        s = np.asarray(device.mesh.sites)[:, 0]
        x = (s > 0).astype(float)
        xf = np.asarray(filter_density(jnp.asarray(x), solver._jax_ops, FILTER_R,
                                       tol=1e-12, maxiter=5000))
        exact = np.where(s > 0, 1 - 0.5 * np.exp(-s / FILTER_R), 0.5 * np.exp(s / FILTER_R))
        mask = np.abs(s) < 3 * FILTER_R
        errors[mesh_edge] = float(np.abs(xf - exact)[mask].max())
        print(f"  h={mesh_edge}: {len(s)} sites, max |filtered - analytic| = {errors[mesh_edge]:.3f}")
    assert errors[0.3] < 0.08, errors
    assert errors[0.3] < errors[0.6], f"no convergence under refinement: {errors}"
    print("PASS")


# ── 4. SIMP void actually suppresses superconductivity ──────────────────────

N_RELAX = 16000  # t = 8


@pytest.mark.parametrize("epsilon_min", [-1.0, -5.0])
def test_void_region_suppresses_superconductivity(epsilon_min):
    """x=0 -> epsilon_min must kill superconductivity away from the
    interface. Asserted for epsilon_min=-5; -1 (the lower end of the range
    docs/background.rst quotes) is printed for comparison — its proximity
    decay length xi/sqrt(|eps|) = 1 xi is comparable to the 2 xi void width."""
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, N_RELAX)
    ops = solver._jax_ops
    sites = np.asarray(device.mesh.sites)
    x = (sites[:, 0] < 0).astype(float)  # left half superconductor, right half "void"
    eps = density_pipeline(jnp.asarray(x), ops, radius=0.5, beta=8.0,
                           epsilon_min=epsilon_min, p=3.0).epsilon

    psi, mu, hist = run_tdgl_scan_from_ops(
        jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), eps,
        jnp.asarray(solver.mu_boundary), ops, solver.gamma, solver.u, DT, N_RELAX,
    )
    assert not np.isnan(np.asarray(hist)).any(), "invalid psi steps: dt too large"
    psi2 = np.abs(np.asarray(psi)) ** 2
    interior = np.abs(sites[:, 1]) < LENGTH / 2 - 2  # away from terminals
    deep_sc = interior & (sites[:, 0] < -1.0)
    deep_n = interior & (sites[:, 0] > 1.0)
    print(f"\n  epsilon_min={epsilon_min}, t={N_RELAX * DT:.0f}: "
          f"<|psi|^2> deep SC {psi2[deep_sc].mean():.3f}, deep void {psi2[deep_n].mean():.4f}, "
          f"mean|psi| change over last 10% of steps "
          f"{abs(float(hist[-1] - hist[int(0.9 * N_RELAX)])):.1e}")
    bins = np.arange(-WIDTH / 2, WIDTH / 2 + 1e-9, 0.5)
    prof = [psi2[interior & (sites[:, 0] >= a) & (sites[:, 0] < b)].mean()
            for a, b in zip(bins[:-1], bins[1:])]
    print("  |psi|^2 profile across width: " + " ".join(f"{v:.2f}" for v in prof))

    j = np.abs(np.asarray(edge_current(ops, psi, mu)))
    ec = np.asarray(device.mesh.edge_mesh.centers)
    e_int = np.abs(ec[:, 1]) < LENGTH / 2 - 2
    j_sc = j[e_int & (ec[:, 0] < -1.0)].mean()
    j_n = j[e_int & (ec[:, 0] > 1.0)].mean()
    print(f"  mean |J| on edges: SC half {j_sc:.3e}, void half {j_n:.3e} "
          f"(void/SC = {j_n / j_sc:.2f})")

    assert psi2[deep_sc].mean() > 0.3, "x=1 region lost superconductivity"
    if epsilon_min <= -5.0:
        # Measured 0.067 at t=8 and still decaying: psi_init=1 everywhere, so
        # the void has to relax from the superconducting state (rate ~|eps|/u).
        assert psi2[deep_n].mean() < 0.1, "x=0 region is still superconducting"
    print("PASS")


# ── 5. AD vs FD for a current-crowding objective, and where sensitivity lives ─

N_GRAD = 400  # t = 0.2 at DT; reverse-mode memory grows linearly with this (no checkpointing yet)
P_NORM = 8


def _crowding_objective_factory(solver, n_steps, *, radius=1.0, beta=4.0, epsilon_min=-5.0, p=3.0):
    ops = solver._jax_ops
    psi0 = jnp.asarray(solver.psi_init)
    mu0 = jnp.asarray(solver.mu_init)
    mu_b = jnp.asarray(solver.mu_boundary)

    def objective(x):
        eps = density_to_epsilon(x, ops, radius=radius, beta=beta, epsilon_min=epsilon_min,
                                 p=p, filter_tol=1e-12, filter_maxiter=5000)
        psi, mu, _ = run_tdgl_scan_from_ops(psi0, mu0, eps, mu_b, ops,
                                            solver.gamma, solver.u, DT, n_steps,
                                            solver.poisson_backend, solver.cg_tol,
                                            solver.cg_atol, solver.cg_maxiter)
        j = edge_current(ops, psi, mu)
        # smooth p-norm surrogate for max |J| (j**2 avoids |.|'s kink at 0)
        return jnp.mean((j**2) ** (P_NORM / 2)) ** (1.0 / P_NORM)

    return objective


@pytest.mark.parametrize("poisson_backend", ["klujax", "cg"])
def test_crowding_objective_gradient_matches_finite_difference(poisson_backend):
    device = make_strip()
    kw = dict(poisson_backend=poisson_backend)
    if poisson_backend == "cg":
        kw.update(cg_tol=1e-13, cg_maxiter=10000)
    solver = make_solver(JaxTDGLSolverScan, device, N_GRAD, **kw)
    objective = _crowding_objective_factory(solver, N_GRAD)
    n = len(device.mesh.sites)
    x0 = jnp.asarray(np.random.default_rng(2).uniform(0.3, 0.9, n))

    # Forward sanity check outside grad: every psi step must be valid, or the
    # objective is a discontinuous function of x and FD is meaningless.
    ops = solver._jax_ops
    eps0 = density_to_epsilon(x0, ops, radius=1.0, beta=4.0, epsilon_min=-5.0, p=3.0)
    _, _, hist = run_tdgl_scan_from_ops(
        jnp.asarray(solver.psi_init), jnp.asarray(solver.mu_init), eps0,
        jnp.asarray(solver.mu_boundary), ops, solver.gamma, solver.u, DT, N_GRAD,
        poisson_backend, solver.cg_tol, solver.cg_atol, solver.cg_maxiter,
    )
    assert not np.isnan(np.asarray(hist)).any(), "invalid psi steps: dt too large"

    # h=1e-3, not the harness default 1e-5: per-site dJ/dx ~1e-7 against
    # J ~0.16 puts h=1e-5 in the round-off regime (measured: FD rel. error
    # 3e-7 at h=1e-2, 2e-5 at 1e-4, 4e-3 at 1e-5, 7e-2 at 1e-6).
    ad, fd, idx = finite_difference_gradient_check(objective, x0, n_samples=8, h=1e-3)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  J(x0) = {float(objective(x0)):.4e}")
    print(f"  AD: {ad}\n  FD: {fd}\n  max abs diff / max |FD| = {rel:.2e}")
    assert rel < 1e-3, rel
    print("PASS")


def test_sensitivity_distribution_on_binary_design():
    """Diagnostic: on a near-binary design, how big is dJ/dx deep in the
    void vs. at the interface vs. deep in the solid? SIMP with p>1 and a
    negative epsilon_min is expected to make the void a near-dead zone."""
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, N_GRAD)
    sites = np.asarray(device.mesh.sites)
    s = sites[:, 0]
    interior = np.abs(sites[:, 1]) < LENGTH / 2 - 2
    x = jnp.asarray(np.where(s < 0, 0.95, 0.05))
    for p, eps_min in [(1.0, -1.0), (3.0, -1.0), (3.0, -5.0)]:
        objective = _crowding_objective_factory(solver, N_GRAD, p=p, epsilon_min=eps_min)
        g = np.abs(np.asarray(jax.grad(objective)(x)))
        g_void = g[interior & (s > 1.0)].mean()
        g_int = g[interior & (np.abs(s) < 0.5)].mean()
        g_solid = g[interior & (s < -1.0)].mean()
        print(f"  p={p}, eps_min={eps_min}: mean|dJ/dx| void {g_void:.2e}, "
              f"interface {g_int:.2e}, solid {g_solid:.2e}  (void/interface {g_void / g_int:.1e})")
        assert np.all(np.isfinite(g))
    print("PASS")
