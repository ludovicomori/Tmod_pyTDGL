"""
test_thermal_detector.py — trigger measures (DETECTOR_ROADMAP D3)
==================================================================
  1. Cross-sections of a straight wire: every wire site labelled, section
     means exact for a field constant per section.
  2. belt_measure -> min over sections as p -> -inf; a belt (one section
     with psi = 0) drives it to ~0.
  3. soft_trigger_time -> the hard first-crossing time as s -> 0.
  4. AD vs FD: belt measure of the coupled TDGL + heat scan (insulator model,
     SiO2-like thermal gap) w.r.t. hit energy and position, and the soft
     trigger time of a synthetic series.
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from tdgl.solver.jax_solver import (
    JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan, run_tdgl_scan_from_ops,
)
from tdgl.test.test_jax_gradient_check import finite_difference_gradient_check
import tdgl.test.test_topopt_physics as P
from tdgl.thermal import (
    GaussianHotspot, ThermalMaterial, ThermalParameters, belt_measure, section_labels,
    section_means, soft_trigger_time, thermal_coupling, thermal_laplacian_data,
    thermal_parameters,
)
from tdgl.topopt import VacuumModel, weighted_operator_data

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


def strip():
    device = P.make_strip()
    s = P.make_solver(JaxTDGLSolverScan, device, 10)
    sites = np.asarray(device.mesh.sites)
    wire = np.abs(sites[:, 0]) < 1.0                      # a 2-xi wire inside the 4-xi strip
    centerline = np.stack([np.zeros(25), np.linspace(-6, 6, 25)], axis=1)
    return device, s, sites, wire, centerline


def test_sections_and_belt():
    _, s, sites, wire, cl = strip()
    areas = np.asarray(s._jax_ops.areas)
    lab = section_labels(sites, wire, cl)
    assert (lab[wire] >= 0).all() and (lab[~wire] == -1).all()
    vals = jnp.asarray(cl[lab, 1] * wire)                  # constant per section: its y
    m = np.asarray(section_means(vals, lab, areas, len(cl)))
    used = np.bincount(lab[wire], minlength=len(cl)) > 0
    assert np.abs(m[used] - cl[used, 1]).max() < 1e-12
    psi = jnp.ones(len(sites), dtype=complex)
    psi = psi.at[np.flatnonzero(wire & (lab == 12))].set(0.0)   # a belt at the middle
    active = used.astype(float)
    b_soft = float(belt_measure(psi, lab, areas, len(cl), active, p=-16))
    b_sharp = float(belt_measure(psi + 1e-3, lab, areas, len(cl), active, p=-200))
    print(f"\n  belt at one section: soft (p=-16) {b_soft:.2e}, sharp {b_sharp:.2e}")
    assert b_soft < 1e-3 and b_sharp < 1e-3
    assert abs(float(belt_measure(jnp.ones(len(sites)), lab, areas, len(cl), active)) - 1) < 1e-12


def test_soft_trigger_time_limits_and_gradient():
    t = jnp.linspace(0, 10, 501)
    b = 1.0 - 0.9 * jax.nn.sigmoid((t - 6.0) / 0.3)        # falls through 0.4 near t = 6.1
    hard = float(t[jnp.argmax(b < 0.4)])
    soft = float(soft_trigger_time(t, b, 0.4, s=0.005))
    print(f"\n  first crossing: hard {hard:.3f}, soft {soft:.3f}")
    assert abs(soft - hard) < 0.05

    def latency(c):
        return soft_trigger_time(t, 1.0 - 0.9 * jax.nn.sigmoid((t - c) / 0.3), 0.4, s=0.02)
    ad, fd, _ = finite_difference_gradient_check(lambda x: latency(x[0]), jnp.asarray([6.0]),
                                                 n_samples=1, h=1e-4)
    print(f"  d latency / d shift: AD {ad[0]:.6f}, FD {fd[0]:.6f} (expected ~1)")
    assert abs(ad[0] - fd[0]) < 1e-6 and abs(ad[0] - 1) < 0.05


def test_belt_measure_gradient_through_coupled_scan():
    device, s, sites, wire, cl = strip()
    n = 160
    s = P.make_solver(JaxTDGLSolverScan, device, n)
    ops = s._jax_ops
    areas = np.asarray(ops.areas)
    lab = section_labels(sites, wire, cl)
    used = (np.bincount(lab[wire], minlength=len(cl)) > 0) & (np.abs(cl[:, 1]) < 4.0)
    x = jnp.asarray(wire.astype(float))
    od = weighted_operator_data(ops, x, VacuumModel())
    mat = ThermalMaterial(k_void=0.3, c_void=0.5)
    params = thermal_parameters(ThermalParameters(1.0, 0.2, 50.0, 1.0, 0.0), x, mat)
    lap = thermal_laplacian_data(ops, x, mat)

    def belt(p):                                          # p = (energy, x0)
        pulse = GaussianHotspot(center=(p[1], 0.0), radius=0.6, energy=p[0], t0=0.02, duration=0.005)
        th = thermal_coupling(ops, params, n, P.DT, sources=[pulse], sites=sites, laplacian_data=lap)
        psi = run_tdgl_scan_from_ops(jnp.asarray(s.psi_init), jnp.asarray(s.mu_init),
                                     jnp.ones(len(areas)), jnp.asarray(s.mu_boundary), ops,
                                     s.gamma, s.u, P.DT, n, operator_data=od, thermal=th)[0]
        return belt_measure(psi, lab, areas, len(cl), used.astype(float))

    # h = 1e-3: the derivatives are ~1e-4 while belt ~ 0.9, so with h = 1e-4 the
    # FD is dominated by round-off / CG-tolerance noise (rel 2e-5 observed);
    # h = 1e-3 sits on the plateau (truncation ~h^2).
    ad, fd, _ = finite_difference_gradient_check(belt, jnp.asarray([4.0, 0.3]), n_samples=2, h=1e-3)
    rel = np.abs(ad - fd).max() / np.abs(fd).max()
    print(f"\n  d belt / d(E, x0): AD {ad}  FD {fd}  rel {rel:.1e}")
    assert rel < 1e-5
