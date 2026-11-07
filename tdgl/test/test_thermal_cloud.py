"""AthermalCloud (tdgl/thermal/deposits.py): a deposit that starts as a point,
spreads as a persistent random walk and turns into heat at rate 1/tau_th."""

import numpy as np
import pytest

from tdgl.solver.jax_solver import JAX_AVAILABLE

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="needs jax")


def grid(h=0.1, L=6.0):
    x = np.arange(-L, L + h / 2, h)
    X, Y = np.meshgrid(x, x)
    return np.stack([X.ravel(), Y.ravel()], 1), np.full(X.size, h * h)


def test_energy_exact_and_segments():
    from tdgl.thermal import AthermalCloud
    sites, areas = grid(0.2)
    c = AthermalCloud((0.3, -0.1), 7.0, 1.0, s0=0.3, v=0.1, mfp=0.2, tau_th=2.0)
    dt, n = 0.05, 1200                       # window [0, 60): all but e^-29.5 of the energy
    q = np.asarray(c.load(sites, areas, n, dt))
    assert abs(dt * (q * areas).sum() - 7.0) < 1e-9
    assert np.all(q[: int(1.0 / dt)] == 0)   # nothing before the hit
    # two windows = one window
    q1 = np.asarray(c.load(sites, areas, 500, dt, 0.0))
    q2 = np.asarray(c.load(sites, areas, 700, dt, 500 * dt))
    assert np.abs(np.concatenate([q1, q2]) - q).max() < 1e-12


def test_width_limits():
    from tdgl.thermal import AthermalCloud
    tau = np.array([1e-3, 1e-2, 1e2, 1e3])
    bal = AthermalCloud((0, 0), 1.0, 0.0, s0=0.1, v=0.5, mfp=1e6, tau_th=1.0)
    np.testing.assert_allclose(bal.width(tau) ** 2, 0.01 + (0.5 * tau) ** 2 / 3, rtol=3e-4)  # next term ~ tau / (3 tau_p)
    dif = AthermalCloud((0, 0), 1.0, 0.0, s0=0.1, v=0.5, mfp=0.05, tau_th=1.0)
    D = 0.5 * 0.05 / 3
    big = tau[2:]
    np.testing.assert_allclose(dif.width(big) ** 2, 0.01 + 2 * D * (big - 0.1), rtol=1e-9)
    still = AthermalCloud((0, 0), 1.0, 0.0, s0=0.4, v=0.0, mfp=1.0, tau_th=1.0)
    np.testing.assert_allclose(still.width(tau), 0.4)


def test_mesh_spread_matches_width():
    """Per-step second moment on a fine mesh = s(age)^2 (interior, resolved)."""
    from tdgl.thermal import AthermalCloud
    sites, areas = grid(0.05, 4.0)
    c = AthermalCloud((0.0, 0.0), 1.0, 0.0, s0=0.2, v=0.2, mfp=0.4, tau_th=5.0)
    dt = 0.5
    q = np.asarray(c.load(sites, areas, 10, dt))
    for k in (0, 4, 9):
        w = q[k] * areas
        var_x = (w * sites[:, 0] ** 2).sum() / w.sum()
        s = c.width((k + 0.5) * dt)
        assert abs(var_x / s**2 - 1) < 0.02, (k, var_x, s**2)


def test_instant_limit_is_gaussian():
    """tau_th -> 0 and v = 0: all energy in the first step with std s0, as
    deposits_to_load with radius s0."""
    from tdgl.thermal import AthermalCloud, deposits_to_load
    sites, areas = grid(0.1, 3.0)
    c = AthermalCloud((0.2, 0.1), 3.0, 0.0, s0=0.5, v=0.0, mfp=1.0, tau_th=1e-9)
    q = np.asarray(c.load(sites, areas, 4, 0.1))
    ref = np.asarray(deposits_to_load([0.05], [(0.2, 0.1)], [3.0], sites, areas, 0.1, 4, radius=0.5))
    np.testing.assert_allclose(q, ref, rtol=1e-9, atol=1e-12)


def test_subgrid_width_collapses_to_nearest_site():
    from tdgl.thermal import AthermalCloud
    sites, areas = grid(0.5, 2.0)
    c = AthermalCloud((0.26, 0.0), 2.0, 0.0, s0=1e-4, v=0.0, mfp=1.0, tau_th=1e-9)
    q = np.asarray(c.load(sites, areas, 1, 0.1))
    assert np.isfinite(q).all()
    assert abs(0.1 * (q * areas).sum() - 2.0) < 1e-12
    assert np.argmax(q[0]) == np.argmin(((sites - [0.26, 0.0]) ** 2).sum(1))
