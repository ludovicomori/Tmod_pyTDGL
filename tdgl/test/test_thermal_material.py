"""
test_thermal_material.py — THERMAL_ROADMAP.md phase T5: thermal material map
=============================================================================
  1. x = 1 everywhere reproduces the uniform film exactly.
  2. With a random design, the weighted heat Laplacian keeps zero row sums
     and D L symmetric, and energy is conserved without escape.
  3. Cut-out cross-check (as for the TDGL insulator model): a vacuum notch
     in the DESIGN reproduces heat diffusion on the real notched mesh; an
     oxide-like gap lies between vacuum and full film.
  4. Coupled TDGL (insulator model) + heat with the thermal material map:
     AD gradient of a temperature objective w.r.t. design bumps vs FD.

Run:
    pytest tdgl/test/test_thermal_material.py -v -s
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from tdgl.solver.jax_solver import (
    JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan, run_tdgl_scan_from_ops,
)
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check
from tdgl.test.test_topopt_material import in_notch, make_notched_strip
import tdgl.test.test_topopt_physics as P
from tdgl.thermal import (
    VACUUM, GaussianHotspot, ThermalMaterial, ThermalParameters, run_heat, thermal_coupling,
    thermal_energy, thermal_laplacian, thermal_laplacian_data, thermal_parameters,
)
from tdgl.topopt import VacuumModel, aggregate, weighted_operator_data

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]

PARAMS = ThermalParameters(heat_capacity=1.0, conductivity=1.0)
PULSE = GaussianHotspot(center=(-1.0, 0.0), radius=0.4, energy=1.0, t0=0.02, duration=0.005)
DT, N = 0.01, 100            # heat-only runs: t = 1


def ops_of(device):
    s = P.make_solver(JaxTDGLSolverScan, device, 10)
    return s, s._jax_ops, np.asarray(device.mesh.sites)


def test_unit_density_is_uniform_film():
    _, ops, _ = ops_of(P.make_strip())
    x = jnp.ones(ops.areas.shape[0])
    assert float(jnp.abs(thermal_laplacian_data(ops, x) - ops._mu_lap_Ax).max()) == 0.0
    assert float(jnp.abs(thermal_parameters(PARAMS, x).heat_capacity - 1.0).max()) < 1e-15


def test_weighted_heat_laplacian_conserves_energy():
    _, ops, sites = ops_of(P.make_strip())
    n = ops.areas.shape[0]
    x = jnp.asarray(np.random.default_rng(1).uniform(0.0, 1.0, n))
    L = thermal_laplacian(ops, x).todense()
    DL = np.asarray(ops.areas)[:, None] * np.asarray(L)
    row_sum = float(np.abs(np.asarray(L).sum(axis=1)).max())
    asym = float(np.abs(DL - DL.T).max() / np.abs(DL).max())
    params = thermal_parameters(PARAMS, x)
    theta, hist = run_heat(jnp.ones(n), ops, params, DT, N, sites=jnp.asarray(sites),
                           sources=[PULSE], laplacian=thermal_laplacian(ops, x))
    drift = abs(float(hist["energy"][-1]) - float(jnp.sum(hist["injected"]))) / PULSE.energy
    print(f"\n  random design: max |row sum| {row_sum:.1e}, D L asymmetry {asym:.1e}, "
          f"energy balance {drift:.1e}")
    assert row_sum < 1e-10 and asym < 1e-12 and drift < 1e-9


def _heat(device, x=None, mat=VACUUM):
    _, ops, sites = ops_of(device)
    n = ops.areas.shape[0]
    if x is None:
        lap, params = None, PARAMS
    else:
        lap, params = thermal_laplacian(ops, jnp.asarray(x), mat), thermal_parameters(PARAMS, jnp.asarray(x), mat)
    theta, _ = run_heat(jnp.ones(n), ops, params, DT, N, sites=jnp.asarray(sites), sources=[PULSE],
                        laplacian=lap)
    return np.asarray(theta), sites, np.asarray(ops.areas)


def test_vacuum_notch_matches_real_cut_out():
    region = lambda s: (s[:, 0] > -1.8) & (s[:, 0] < 0.4) & (np.abs(s[:, 1]) < 2.5)
    th_ref, s_ref, a_ref = _heat(make_notched_strip())
    strip = P.make_strip()
    _, _, sites = ops_of(strip)
    x = (~in_notch(sites)).astype(float)
    th_vac, s, a = _heat(strip, x, VACUUM)
    th_oxide, _, _ = _heat(strip, x, ThermalMaterial(k_void=0.3, c_void=0.5))
    th_full, _, _ = _heat(strip)
    mean = lambda th, s_, a_: float(np.sum((a_ * (th - 1))[region(s_)]) / np.sum(a_[region(s_)]))
    ref, vac, oxide, full = (mean(th_ref, s_ref, a_ref), mean(th_vac, s, a),
                             mean(th_oxide, s, a), mean(th_full, s, a))
    err = abs(vac - ref) / ref
    print(f"\n  mean excess theta near the notch at t=1: real cut-out {ref:.4f}, designed vacuum "
          f"{vac:.4f} ({100 * err:.2f}%), oxide gap {oxide:.4f}, full film {full:.4f}")
    assert err < 0.02
    assert ref > oxide > full, "a gap traps heat; an oxide gap less than vacuum"
    assert (vac - full) > 10 * abs(vac - ref), "the notch effect must dwarf the model error"


def test_coupled_gradient_wrt_design_with_thermal_material():
    device = P.make_strip()
    s, ops, sites = ops_of(device)
    n_steps = 120
    s = P.make_solver(JaxTDGLSolverScan, device, n_steps)
    pulse = GaussianHotspot(center=(0.0, 0.0), radius=0.6, energy=3.0, t0=0.02, duration=0.005)
    bumps = jnp.asarray(np.stack([np.exp(-np.sum((sites - c) ** 2, axis=1) / (2 * 0.7**2))
                                  for c in ((0.8, 0.5), (-0.8, 0.5), (0.0, -1.0), (0.5, 1.5))]))
    mat = ThermalMaterial(k_void=0.05, c_void=0.3)
    params = ThermalParameters(heat_capacity=1.0, conductivity=0.3, escape_time=5.0, joule=1.0)
    near = jnp.asarray((np.sum(sites**2, axis=1) < 1.5**2).astype(float))

    def objective(a):
        x = jnp.clip(0.75 + a @ bumps, 0.0, 1.0)
        od = weighted_operator_data(ops, x, VacuumModel())
        th = thermal_coupling(ops, thermal_parameters(params, x, mat), n_steps, P.DT, sources=[pulse],
                              sites=sites, laplacian_data=thermal_laplacian_data(ops, x, mat))
        out = run_tdgl_scan_from_ops(jnp.asarray(s.psi_init), jnp.asarray(s.mu_init),
                                     jnp.ones(ops.areas.shape[0]), jnp.asarray(s.mu_boundary), ops,
                                     s.gamma, s.u, P.DT, n_steps, operator_data=od, thermal=th)
        return aggregate(out[3], near * ops.areas, method="pnorm", p=8.0)   # soft peak theta

    a0 = jnp.asarray([0.1, -0.1, 0.05, 0.0])
    ad, fd, _ = finite_difference_gradient_check(objective, a0, n_samples=4, h=1e-4)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  d(soft peak theta)/d(design bumps): AD {ad}\n  FD {fd}  rel diff {rel:.1e}")
    assert rel < 1e-5
    print("PASS")
