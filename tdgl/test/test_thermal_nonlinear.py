"""
test_thermal_nonlinear.py — temperature-dependent heat capacity and escape time
================================================================================
C(theta) = C theta^n, tau_esc(theta) = tau theta^(-m), lagged in the
backward-Euler heat step (paper Sec. "What the computed temperatures mean").

  1. n = m = 0 reproduces the constant-parameter step bit for bit.
  2. A uniform deposit (no gradients, no escape) heats to
         theta = [1 + (n+1)(theta_lin - 1)]^(1/(n+1))
     (paper eq. theta-nonlinear) for n = 1 (electrons) and n = 3 (phonons);
     the lagged scheme converges at first order in dt.
  3. Uniform cooling with tau(theta) = tau theta^(-m) follows the ODE
         d theta/dt = -theta^m (theta - 1) / tau
     (C cancels), solved exactly for m = 1: theta - 1 = 1/(c e^{t/tau} - 1).
"""

import math

import numpy as np
import pytest

import jax.numpy as jnp

from tdgl.solver.jax_solver import JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan
import tdgl.test.test_topopt_physics as P
from tdgl.thermal import ThermalParameters, run_heat

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


def ops():
    s = P.make_solver(JaxTDGLSolverScan, P.make_square(0.8, size=8.0), 10)
    return s._jax_ops


def test_zero_exponents_are_bitwise_identical():
    o = ops()
    n = o.areas.shape[0]
    rng = np.random.default_rng(0)
    theta0 = jnp.asarray(1 + rng.uniform(0, 2, n))
    params = ThermalParameters(1.3, 0.4, 3.0, 1.0, 0.0)
    a, _ = run_heat(theta0, o, params, 0.01, 30)
    b, _ = run_heat(theta0, o, params, 0.01, 30, c_exponent=0.0, escape_exponent=0.0)
    assert float(jnp.abs(a - b).max()) == 0.0


@pytest.mark.parametrize("n_exp", [1.0, 3.0])
def test_uniform_deposit_matches_enthalpy(n_exp):
    o = ops()
    n = o.areas.shape[0]
    C0, theta_lin, t_dep = 1.0, 5.0, 0.5            # deposit spread over 0.5 time units
    params = ThermalParameters(C0, 1.0, math.inf, 1.0, 0.0)
    exact = (1 + (n_exp + 1) * (theta_lin - 1)) ** (1 / (n_exp + 1))
    errs = []
    for dt in (0.01, 0.005):
        k = int(round(t_dep / dt))
        q = jnp.zeros((k + 10, n)).at[:k].set(C0 * (theta_lin - 1) / t_dep)   # uniform power density
        theta, _ = run_heat(jnp.ones(n), o, params, dt, k + 10, load=q, c_exponent=n_exp)
        errs.append(abs(float(theta.mean()) - exact) / (exact - 1))
        assert float(theta.max() - theta.min()) < 1e-9           # uniform stays uniform
    print(f"\n  n={n_exp:g}: theta_lin {theta_lin} -> exact {exact:.4f}; rel. error {errs[0]:.2e} (dt) "
          f"{errs[1]:.2e} (dt/2), ratio {errs[0] / errs[1]:.2f}")
    assert errs[1] < 0.01 and 1.6 < errs[0] / errs[1] < 2.4


def test_temperature_dependent_escape():
    o = ops()
    n = o.areas.shape[0]
    tau, th0, T = 2.0, 4.0, 3.0
    params = ThermalParameters(1.0, 1.0, tau, 1.0, 0.0)
    c = (1 + 1 / (th0 - 1))                         # theta - 1 = 1 / (c e^{t/tau} - 1), m = 1
    exact = 1 + 1 / (c * math.exp(T / tau) - 1)
    errs = []
    for dt in (0.01, 0.005):
        theta, _ = run_heat(jnp.full(n, th0), o, params, dt, int(round(T / dt)), escape_exponent=1.0)
        errs.append(abs(float(theta.mean()) - exact) / (th0 - 1))
    print(f"\n  m=1 cooling from {th0} over t={T}: exact {exact:.4f}; rel. error {errs[0]:.2e} {errs[1]:.2e}")
    assert errs[1] < 0.01 and 1.6 < errs[0] / errs[1] < 2.4
