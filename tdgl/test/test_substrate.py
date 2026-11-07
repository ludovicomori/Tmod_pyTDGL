"""3D substrate heat under the film (tdgl/thermal/substrate.py, THREE_D_ROADMAP
Track A): operator assembly (exact product modes), a 1D analytic slab,
series-resistance steady state, energy balance and the particle track."""

import numpy as np
import pytest

from tdgl.solver.jax_solver import JAX_AVAILABLE

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="needs jax")


def square_grid(nx=6, ny=5, h=0.5):
    """Regular grid as a 2D 'mesh': sites, areas h^2, 4-neighbour edges, w = 1."""
    xs, ys = np.meshgrid(np.arange(nx) * h, np.arange(ny) * h, indexing="ij")
    sites = np.stack([xs.ravel(), ys.ravel()], 1)
    idx = np.arange(nx * ny).reshape(nx, ny)
    edges = np.concatenate([np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], 1),
                            np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1)])
    n_e = len(edges)
    return sites, np.full(nx * ny, h * h), edges, np.full(n_e, h), np.full(n_e, h)


def test_graded_layers():
    from tdgl.thermal.substrate import graded_layers
    dz = graded_layers(4000.0, 1.0, 1.3)
    assert abs(dz.sum() - 4000.0) < 1e-9
    assert np.all(np.diff(dz[:-1]) > 0) and 20 < len(dz) < 40


def test_product_mode_is_exact():
    """Uniform material: (2D lateral mode) x (z mode) decays exactly as
    (1 + dt lambda)^-n with lambda = kappa/C lambda_2 + lambda_z."""
    import jax.numpy as jnp
    from tdgl.thermal.substrate import (graded_layers, make_prism, uniform_params, substrate_step,
                                        _vertical_g)
    sites, areas, edges, el, dl = square_grid()
    dz = graded_layers(6.0, 0.3, 1.4)
    pr = make_prism(sites, areas, edges, el, dl, dz)
    C, kap, delta = 0.7, 0.3, 0.5
    sp = uniform_params(len(dz), C=C, kappa=kap, delta=delta, h_K=1.0, theta_bottom=1.0)
    n = len(areas)
    L2 = np.zeros((n, n))
    for (i, j) in edges:
        L2[i, i] += 1; L2[j, j] += 1; L2[i, j] -= 1; L2[j, i] -= 1
    lam2, V = np.linalg.eigh(L2 / areas[0])
    v = V[:, 3]
    g_mid, g_bot, _ = (np.asarray(x) for x in _vertical_g(pr, sp))
    Kz = np.zeros((len(dz), len(dz)))
    for k, g in enumerate(g_mid):
        Kz[k, k] += g; Kz[k + 1, k + 1] += g; Kz[k, k + 1] -= g; Kz[k + 1, k] -= g
    Kz[-1, -1] += g_bot
    mz = C * dz / delta
    lz, U = np.linalg.eigh(Kz / np.sqrt(np.outer(mz, mz)))
    u = U[:, 2] / np.sqrt(mz)
    lam = kap / C * lam2[3] + lz[2]
    dt, steps = 0.05, 6
    theta = 1.0 + 0.2 * np.outer(u, v) / np.abs(np.outer(u, v)).max()
    x = jnp.asarray(theta)
    for _ in range(steps):
        x = substrate_step(x, dt, pr, sp, tol=1e-13, maxiter=2000)
    ref = 1.0 + (theta - 1.0) * (1.0 + dt * lam) ** (-steps)
    assert np.abs(np.asarray(x) - ref).max() < 1e-9


def test_slab_against_fourier_series():
    """Laterally uniform slab, adiabatic top, cold bottom: top temperature vs
    the analytic series (convergence in dz and dt)."""
    import jax.numpy as jnp
    from tdgl.thermal.substrate import make_prism, uniform_params, run_substrate
    sites, areas, edges, el, dl = square_grid(3, 3)
    L, C, kap = 2.0, 1.0, 0.5
    D = kap / C

    def top_at(t, nz, dt):
        pr = make_prism(sites, areas, edges, el, dl, np.full(nz, L / nz))
        sp = uniform_params(nz, C=C, kappa=kap, delta=1.0, h_K=1.0)
        th, diag = run_substrate(jnp.full((nz, len(areas)), 2.0), pr, sp, dt, int(round(t / dt)))
        return float(th[0, 0])

    def exact(t, zc=0.0):
        s = 0.0
        for m in range(200):
            km = (2 * m + 1) * np.pi / (2 * L)
            s += 4 * (-1) ** m / ((2 * m + 1) * np.pi) * np.cos(km * zc) * np.exp(-D * km**2 * t)
        return 1.0 + s
    t = 1.0
    e1 = abs(top_at(t, 40, 0.01) - exact(t, L / 80))
    e2 = abs(top_at(t, 80, 0.005) - exact(t, L / 160))
    assert e1 < 5e-3 and e2 < 0.6 * e1, (e1, e2)


def test_steady_series_resistance():
    """Film held at theta_f, cold plate at 1: steady flux per area =
    (theta_f - 1) / (1/h_K + delta sum dz / kappa) (series resistances)."""
    import jax.numpy as jnp
    from tdgl.thermal.substrate import graded_layers, make_prism, uniform_params, substrate_step, \
        interface_power
    sites, areas, edges, el, dl = square_grid(4, 4)
    dz = graded_layers(50.0, 0.5, 1.3)
    pr = make_prism(sites, areas, edges, el, dl, dz)
    sp = uniform_params(len(dz), C=0.5, kappa=0.2, delta=0.8, h_K=0.05)
    tf = jnp.full(len(areas), 2.0)
    # one step with dt -> infinity is the steady state (residual transient ~ mass / (dt g))
    th = substrate_step(jnp.ones((len(dz), len(areas))), 1e13, pr, sp, theta_film=tf, tol=1e-13, maxiter=3000)
    flux = np.asarray(interface_power(th, tf, pr, sp)) / areas
    expected = 1.0 / (1.0 / 0.05 + 0.8 * dz.sum() / 0.2)
    assert np.abs(flux / expected - 1).max() < 1e-7


def test_track_energy_times_and_balance():
    """Track: energy = LET x path; arrival times along the path; with an
    adiabatic top, injected = stored + out through the bottom."""
    import jax.numpy as jnp
    from tdgl.thermal.substrate import graded_layers, make_prism, uniform_params, track_segments, \
        run_substrate
    sites, areas, edges, el, dl = square_grid(9, 9, 0.5)
    dz = graded_layers(20.0, 0.25, 1.3)
    pr = make_prism(sites, areas, edges, el, dl, dz)
    sp = uniform_params(len(dz), C=0.5, kappa=0.1, delta=1.0, h_K=0.01)
    seg = track_segments(pr, (2.0, 2.0), 0.3, t_hit=1.0, polar_deg=30.0, azimuth_deg=0.0, speed=10.0)
    path = dz.sum() / np.cos(np.radians(30))
    assert abs(float(jnp.sum(seg.energy)) - 0.3 * path) < 1e-9
    depth_end = dz.sum()
    assert float(jnp.max(seg.t_arr)) < 1.0 + path / 10.0 and float(jnp.min(seg.t_arr)) > 1.0
    th, d = run_substrate(jnp.ones((len(dz), len(areas))), pr, sp, 0.05, 400, track=seg,
                          cloud=(0.3, 0.1, 0.2, 1.0))
    inj, stored, out = float(d.injected[-1]), float(d.energy[-1]), float(d.bottom_out[-1])
    assert inj > 0.9 * float(jnp.sum(seg.energy))
    assert abs(inj - stored - out) < 1e-6 * inj
    assert depth_end > 0


def test_prism_from_tdgl_mesh_conserves_energy():
    import jax.numpy as jnp
    import tdgl
    from tdgl.geometry import box
    from tdgl.thermal.substrate import graded_layers, prism_from_mesh, uniform_params, track_segments, \
        run_substrate
    layer = tdgl.Layer(coherence_length=1.0, london_lambda=2.0, thickness=0.1)
    film = tdgl.Polygon("film", points=box(6, 6)).resample(120)
    dev = tdgl.Device("sq", layer=layer, film=film, length_units="um")
    dev.make_mesh(max_edge_length=0.6, smooth=50)
    dz = graded_layers(30.0, 0.5, 1.3)
    pr = prism_from_mesh(dev.mesh, dz)
    sp = uniform_params(len(dz), C=0.5, kappa=0.1, delta=1.0, h_K=0.01)
    seg = track_segments(pr, (0.0, 0.0), 0.2, t_hit=0.5)
    th, d = run_substrate(jnp.ones((len(dz), len(pr.areas))), pr, sp, 0.05, 200, track=seg,
                          cloud=(0.4, 0.1, 0.2, 0.5))
    inj, stored, out = float(d.injected[-1]), float(d.energy[-1]), float(d.bottom_out[-1])
    assert abs(inj - stored - out) < 1e-6 * inj
