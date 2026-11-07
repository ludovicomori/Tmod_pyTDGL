"""
test_thermal.py — THERMAL_ROADMAP.md phase T1: standalone heat solver
======================================================================
  1. Newton cooling: uniform excess decays by exactly (1 + dt/tau)^-n
     (backward Euler), and first-order towards exp(-t/tau).
  2. Diffusion: a Gaussian hotspot matches the analytic 2D solution
     (variance s0^2 + 2 D t, amplitude ~ s0^2 / s^2); error shrinks with the
     mesh; energy conserved exactly without escape.
  3. Energy balance with a hotspot pulse, substrate escape and contact
     sinks: E_final = injected - escaped to solver tolerance; injected total
     = pulse energy.
  4. AD vs FD for the hotspot position and energy.

Run:
    pytest tdgl/test/test_thermal.py -v -s
"""

import math

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from tdgl.solver.jax_solver import JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check
from tdgl.test.test_topopt_physics import make_solver, make_square, make_strip
from tdgl.thermal import (
    GaussianHotspot,
    InitialHotspot,
    ThermalParameters,
    heat_step,
    run_heat,
    thermal_energy,
)

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


def _ops(device, biased=False):
    solver = make_solver(JaxTDGLSolverScan, device, 10, biased=biased)
    return solver, solver._jax_ops, jnp.asarray(np.asarray(device.mesh.sites))


def test_newton_cooling_is_exact():
    _, ops, sites = _ops(make_square(0.6))
    tau, dt, n, delta = 5.0, 0.05, 40, 0.3
    params = ThermalParameters(heat_capacity=1.3, conductivity=1.0, escape_time=tau)
    theta0 = jnp.full(ops.areas.shape[0], 1.0 + delta)
    theta, _ = run_heat(theta0, ops, params, dt, n, sites=sites)
    exact_discrete = 1.0 + delta * (1.0 / (1.0 + dt / tau)) ** n
    exact_cont = 1.0 + delta * math.exp(-n * dt / tau)
    err_d = float(jnp.abs(theta - exact_discrete).max())
    err_c = abs(float(theta.mean()) - exact_cont)
    print(f"\n  Newton decay t={n * dt}: vs discrete {err_d:.1e}, vs exp(-t/tau) {err_c:.1e} (O(dt))")
    assert err_d < 1e-10
    assert err_c < 5 * dt / tau * delta
    print("PASS")


@pytest.mark.parametrize("mesh_edge", [0.6, 0.3])
def test_diffusion_of_gaussian_hotspot(mesh_edge):
    _, ops, sites = _ops(make_square(mesh_edge))
    s0, amp, D, t, dt = 0.8, 1.0, 1.0, 1.0, 0.005
    params = ThermalParameters(heat_capacity=1.0, conductivity=D)
    theta0 = InitialHotspot(center=(0.0, 0.0), radius=s0, amplitude=amp).theta0(sites)
    n = int(round(t / dt))
    theta, hist = run_heat(theta0, ops, params, dt, n, sites=sites)
    s2 = s0**2 + 2 * D * t
    r2 = np.sum(np.asarray(sites) ** 2, axis=1)
    exact = 1 + amp * s0**2 / s2 * np.exp(-r2 / (2 * s2))
    inner = r2 < 3.0**2
    err = float(np.abs(np.asarray(theta) - exact)[inner].max()) / (amp * s0**2 / s2)
    e0 = float(thermal_energy(theta0, ops, params))
    drift = abs(float(hist["energy"][-1]) - e0) / e0
    print(f"\n  h={mesh_edge}: max rel. error vs analytic Gaussian {err:.3f}; energy drift {drift:.1e}")
    assert drift < 1e-9, "no escape: thermal energy must be conserved"
    assert err < (0.08 if mesh_edge > 0.5 else 0.04)
    print("PASS")


def test_energy_balance_with_pulse_escape_and_contacts():
    solver, ops, sites = _ops(make_strip(), biased=True)
    contacts = np.zeros(ops.areas.shape[0])
    for t in solver.terminal_info:
        contacts[np.asarray(t.site_indices)] = 1.0
    params = ThermalParameters(heat_capacity=1.0, conductivity=0.5, escape_time=2.0, contact_sink=5.0)
    pulse = GaussianHotspot(center=(0.5, 1.0), radius=0.5, energy=2.0, t0=0.3, duration=0.05)
    dt, n = 0.005, 200
    theta0 = jnp.ones(ops.areas.shape[0])
    theta, hist = run_heat(theta0, ops, params, dt, n, sites=sites, sources=[pulse],
                           contact_mask=jnp.asarray(contacts))
    injected = float(jnp.sum(hist["injected"]))
    escaped = float(jnp.sum(hist["escaped"]))
    final = float(hist["energy"][-1])
    balance = abs(final - (injected - escaped)) / injected
    print(f"\n  injected {injected:.6f} (pulse energy {pulse.energy}), escaped {escaped:.4f}, "
          f"final {final:.4f}; balance error {balance:.1e}; peak theta {float(hist['max_theta'].max()):.3f}")
    assert balance < 1e-9
    assert abs(injected - pulse.energy) / pulse.energy < 1e-6
    print("PASS")


def test_gradient_without_escape_through_the_scan():
    """Regression: with tau_esc = inf (the default, no escape) the heat step
    used C / (tau_esc theta^-m), whose derivative is inf * 0; gradients
    through the coupled scan were wrong by ~1e4 (found with the 3D substrate,
    which switches the film's escape off)."""
    from tdgl.solver.jax_solver import run_tdgl_scan_from_ops
    from tdgl.thermal import thermal_coupling
    device = make_strip()
    n = 80
    s = make_solver(JaxTDGLSolverScan, device, n)
    sites = np.asarray(device.mesh.sites)
    near = jnp.asarray(np.sum(sites**2, axis=1) < 1.0)

    def objective(p):
        prm = ThermalParameters(heat_capacity=1.0, conductivity=0.2, joule=1.0)          # tau_esc = inf
        src = GaussianHotspot(center=(0.0, 0.0), radius=0.6, energy=p[0], t0=0.01, duration=0.01)
        th = thermal_coupling(s._jax_ops, prm, n, 5e-4, sources=[src], sites=sites)
        out = run_tdgl_scan_from_ops(jnp.asarray(s.psi_init), jnp.asarray(s.mu_init), jnp.ones(len(sites)),
                                     jnp.asarray(s.mu_boundary), s._jax_ops, s.gamma, s.u, 5e-4, n, thermal=th)
        return jnp.sum(jnp.where(near, out[3], 0.0)) / jnp.sum(near)

    ad, fd, _ = finite_difference_gradient_check(objective, jnp.asarray([3.0]), n_samples=1, h=1e-4)
    rel = float(np.abs(ad - fd).max() / np.abs(fd).max())
    print(f"\n  no escape: AD {ad} FD {fd} rel {rel:.1e}")
    assert rel < 1e-5


def test_gradient_wrt_hotspot_position_and_energy():
    _, ops, sites = _ops(make_square(0.6))
    params = ThermalParameters(heat_capacity=1.0, conductivity=0.5, escape_time=3.0)
    probe = int(np.argmin(np.sum((np.asarray(sites) - np.array([1.0, 0.5])) ** 2, axis=1)))
    dt, n = 0.01, 60

    def temperature_at_probe(p):  # p = (x0, y0, energy)
        src = GaussianHotspot(center=p[:2], radius=0.6, energy=p[2], t0=0.2, duration=0.05)
        theta, _ = run_heat(jnp.ones(ops.areas.shape[0]), ops, params, dt, n,
                            sites=sites, sources=[src])
        return theta[probe]

    p0 = jnp.asarray([0.2, -0.1, 1.5])
    ad, fd, _ = finite_difference_gradient_check(temperature_at_probe, p0, n_samples=3, h=1e-4)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  d theta(probe) / d(x0, y0, E): AD {ad}  FD {fd}  rel diff {rel:.1e}")
    assert rel < 1e-5
    print("PASS")
