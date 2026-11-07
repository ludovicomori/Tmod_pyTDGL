"""
test_circuit_coupling.py — readout circuit inside the TDGL scan (CIRCUIT_READOUT_ROADMAP R2)
============================================================================================
On the current-biased strip of test_topopt_physics (4 x 12 xi, 5 uA):

  V1  R~ -> infinity reproduces the ideal current source exactly;
  V6' replay: the coupled run equals a circuit-free run with the bias
      scheduled as the coupled s(t), to round-off;
  V2' a normal belt (psi = 0, epsilon < 0 across the strip) diverts far
      more current than the superconducting strip (inequality: the strip
      is still relaxing after the warm-up, and the belt device is not
      ohmic at this stage, so a closed form is not a fair reference);
  V4  discrete energy balance: source = load + device + inductor (+ the
      backward-Euler dissipation 1/2 L~ (ds)^2 / dt, which closes it exactly);
  V7  AD vs FD of the final wire current w.r.t. (R~, L~).
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from tdgl.circuit import CircuitCoupling, probe_weights
from tdgl.solver.jax_solver import JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan, run_tdgl_scan_from_ops
from tdgl.test.test_topopt_physics import DT, LENGTH, make_solver, make_strip

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]

N_WARM = 20000          # 10 tau_0: the bias switch-on transient (normal current while the phase
                        # gradient builds up) must be gone before the circuit sees the device
N_RUN = 400


def setup(belt: bool):
    device = make_strip()
    solver = make_solver(JaxTDGLSolverScan, device, N_RUN)
    ops = solver._jax_ops
    sites = np.asarray(device.mesh.sites)
    areas = np.asarray(ops.areas)
    in_belt = np.abs(sites[:, 1]) < 0.75
    eps = jnp.where(jnp.asarray(in_belt), -5.0, 1.0) if belt else jnp.ones(len(sites))
    psi0 = jnp.asarray(solver.psi_init)
    if belt:
        psi0 = jnp.where(jnp.asarray(in_belt), 0.0, psi0)
    # probes inside the wire, 2 xi from the terminals (source at y = +L/2)
    pa = probe_weights(sites, areas, np.abs(sites[:, 1] - (LENGTH / 2 - 2.5)) < 0.5)
    pb = probe_weights(sites, areas, np.abs(sites[:, 1] + (LENGTH / 2 - 2.5)) < 0.5)
    mub = jnp.asarray(solver.mu_boundary)
    out = run_tdgl_scan_from_ops(psi0, jnp.asarray(solver.mu_init), eps, mub, ops, solver.gamma, solver.u, DT,
                                 N_WARM)
    psi, mu, hist = out
    assert not np.isnan(np.asarray(hist)).any()
    V_free = float(pa @ mu - pb @ mu)
    return dict(solver=solver, ops=ops, eps=eps, psi=psi, mu=mu, mub=mub, pa=pa, pb=pb, V_free=V_free)


def run(S, circuit, n=N_RUN):
    return run_tdgl_scan_from_ops(S["psi"], S["mu"], S["eps"], S["mub"], S["ops"], S["solver"].gamma,
                                  S["solver"].u, DT, n, circuit=circuit)


@pytest.fixture(scope="module")
def sc():
    return setup(belt=False)


@pytest.fixture(scope="module")
def normal_belt():
    return setup(belt=True)


def test_infinite_load_is_the_current_source(normal_belt):
    S = normal_belt
    ref = run(S, None)
    c = CircuitCoupling(L=1.0, R=1e12, probe_a=S["pa"], probe_b=S["pb"])
    psi, mu, hist, s, V = run(S, c)
    d_psi = float(jnp.abs(psi - ref[0]).max())
    d_mu = float(jnp.abs(mu - ref[1]).max())
    print(f"\n  R~ = 1e12: |psi - psi_ref| {d_psi:.1e}, |mu - mu_ref| {d_mu:.1e}, 1 - s {1 - float(s[-1]):.1e}")
    assert d_psi < 1e-9 and d_mu < 1e-9 and abs(1 - float(s[-1])) < 1e-9


def test_replay_with_a_scheduled_bias_is_identical(normal_belt):
    """The coupled run equals a circuit-free run whose bias schedule is the
    coupled run's s(t) (step k uses s after step k-1): checks the bias
    scaling and the time level of the voltage, to round-off."""
    S = normal_belt
    R_dev = S["V_free"]
    c = CircuitCoupling(L=0.1 * R_dev, R=R_dev, probe_a=S["pa"], probe_b=S["pb"])
    psi_c, mu_c, _, s, V = run(S, c)
    s_used = np.concatenate([[c.s0], np.asarray(s)[:-1]])
    schedule = jnp.asarray(s_used)[:, None] * S["mub"][None, :]
    psi_r, mu_r, _ = run_tdgl_scan_from_ops(S["psi"], S["mu"], S["eps"], schedule, S["ops"], S["solver"].gamma,
                                            S["solver"].u, DT, N_RUN)
    d_psi = float(jnp.abs(psi_c - psi_r).max())
    d_mu = float(jnp.abs(mu_c - mu_r).max())
    V_end = float(S["pa"] @ mu_r - S["pb"] @ mu_r)
    print(f"\n  replay: |psi| diff {d_psi:.1e}, |mu| diff {d_mu:.1e}, final V {float(V[-1]):.6f} vs replay "
          f"{V_end:.6f}; s went from 1 to {float(s[-1]):.4f}")
    assert d_psi < 1e-10 and d_mu < 1e-10 and abs(V_end - float(V[-1])) < 1e-10
    assert float(s[-1]) < 0.9                 # the belt did divert current


def test_normal_belt_diverts_more_than_the_superconducting_strip(sc, normal_belt):
    """Physics: with the same circuit, a normal belt across the wire pushes
    current into the load; the (still relaxing) superconducting strip
    diverts only a little. After the 10 tau_0 warm-up the superconducting
    strip still shows a decaying probe voltage (~0.1 V0, the switch-on
    transient), so this is an inequality, not a zero test."""
    out = {}
    for name, S in (("superconducting", sc), ("normal belt", normal_belt)):
        c = CircuitCoupling(L=0.2, R=1.0, probe_a=S["pa"], probe_b=S["pb"])
        _, _, _, s, V = run(S, c)
        out[name] = (1 - float(s[-1]), float(V[0]), float(V[-1]))
        print(f"\n  {name}: probe V {out[name][1]:.3f} -> {out[name][2]:.3f} V0, diverted {out[name][0]:.4f} of I_b")
    assert out["normal belt"][0] > 5 * out["superconducting"][0]
    assert out["normal belt"][1] > 5 * out["superconducting"][1]


def test_energy_balance(normal_belt):
    S = normal_belt
    R_dev = S["V_free"]
    c = CircuitCoupling(L=0.05 * 2 * R_dev, R=R_dev, probe_a=S["pa"], probe_b=S["pb"])
    _, _, _, s, V = run(S, c)
    s = np.concatenate([[1.0], np.asarray(s)])
    V = np.asarray(V)
    s1 = s[1:]
    source = DT * np.sum(c.R * (1 - s1))
    load = DT * np.sum(c.R * (1 - s1) ** 2)
    device = DT * np.sum(V * s1)
    inductor = 0.5 * c.L * (s[-1] ** 2 - s[0] ** 2)
    numerical = 0.5 * c.L * np.sum(np.diff(s) ** 2)
    res = source - load - device - inductor - numerical
    print(f"\n  energy (I_b V0 tau0): source {source:.5f}, load {load:.5f}, device {device:.5f}, "
          f"inductor {inductor:.5f}, BE dissipation {numerical:.2e}; residual {res:.1e}")
    assert abs(res) < 1e-10 * abs(source)


def test_gradient_wrt_circuit_matches_finite_difference(normal_belt):
    S = normal_belt
    R_dev = S["V_free"]
    n = 100

    def objective(p):
        c = CircuitCoupling(L=p[1], R=p[0], probe_a=S["pa"], probe_b=S["pb"])
        out = run(S, c, n)
        return out[3][-1]                        # final wire-current fraction

    p0 = jnp.array([R_dev, 0.1 * R_dev])
    ad = np.asarray(jax.grad(objective)(p0))
    h = 1e-4 * np.asarray(p0)
    fd = np.array([(float(objective(p0.at[i].add(h[i]))) - float(objective(p0.at[i].add(-h[i])))) / (2 * h[i])
                   for i in range(2)])
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  d s_final / d(R~, L~): AD {ad}, FD {fd}, rel {rel:.1e}")
    assert rel < 1e-5
