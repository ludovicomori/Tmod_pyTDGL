"""
test_twotemp_hotspot.py — TWO_TEMPERATURE_ROADMAP.md phase 2T3: the hotspot phases
====================================================================================
The paper's four phases of a two-temperature hotspot (Sec. "Towards a
two-temperature hotspot"), checked on the mesh (heat only):

  1. electron spike: a short deposit E of radius s into the electrons peaks
     at theta_e = 1 + E / (2 pi s^2 C_e0) (constant C_e), and at
     sqrt(1 + 2 e / C_e0) for C_e ~ theta_e (e = E / (2 pi s^2));
  2. fast electron spreading before the hand-over: the electron spot's
     variance grows at 2 D_e, D_e = kappa_e / C_e;
  3. hand-over: with equal diffusivities, the electrons' share of the excess
     energy relaxes to C_e / (C_e + C_ph) by exactly (1 + dt k)^-n,
     k = G (1/C_e + 1/C_ph);
  4. slow tail: after the hand-over the variance grows at the combined rate
     2 (kappa_e + kappa_ph) / (C_e + C_ph).
"""

import math

import numpy as np
import pytest

import jax.numpy as jnp

from tdgl.solver.jax_solver import JAX_AVAILABLE, KLUJAX_AVAILABLE, JaxTDGLSolverScan
import tdgl.test.test_topopt_physics as P
from tdgl.thermal import GaussianHotspot, TwoTempParameters, run_twotemp

pytestmark = [
    pytest.mark.skipif(not JAX_AVAILABLE, reason="jax is not installed"),
    pytest.mark.skipif(not KLUJAX_AVAILABLE, reason="klujax is not installed"),
]


def setup(mesh=0.3, size=16.0):
    s = P.make_solver(JaxTDGLSolverScan, P.make_square(mesh, size=size), 10)
    o = s._jax_ops
    return o, jnp.asarray(np.asarray(o.areas)), jnp.asarray(np.asarray(s.sites))


def variance(theta, areas, sites):
    w = np.asarray(areas) * (np.asarray(theta) - 1.0)
    r2 = np.sum(np.asarray(sites) ** 2, axis=1)
    return float(np.sum(w * r2) / np.sum(w)) / 2.0          # per-dimension variance


def test_electron_spike():
    o, areas, sites = setup()
    n = areas.shape[0]
    s0, E, C_e0 = 1.0, 2.0, 0.2
    hit = GaussianHotspot(center=(0.0, 0.0), radius=s0, energy=E, t0=0.01, duration=0.002)
    exact_lin = 1 + E / (2 * math.pi * s0**2 * C_e0)
    exact_nl = math.sqrt(1 + 2 * E / (2 * math.pi * s0**2) / C_e0)
    peaks = {}
    for n_e in (0.0, 1.0):
        p = TwoTempParameters(C_e0=C_e0, C_ph0=0.8, kappa_e=1e-4, kappa_ph=0.0, G0=0.0, n_e=n_e)
        _, _, h = run_twotemp(jnp.ones(n), jnp.ones(n), o, p, 2e-4, 100, sites=sites, sources_e=[hit])
        peaks[n_e] = float(h["max_theta_e"].max())
    print(f"\n  spike: C_e const {peaks[0.0]:.3f} (exact {exact_lin:.3f}); C_e ~ theta_e "
          f"{peaks[1.0]:.3f} (exact {exact_nl:.3f})")
    assert abs(peaks[0.0] - exact_lin) / (exact_lin - 1) < 0.03
    assert abs(peaks[1.0] - exact_nl) / (exact_nl - 1) < 0.03


def _spread(G, t_end, dt=0.01, seg=20, C_e0=0.2, C_ph0=0.8, k_e=0.4):
    """Variance histories of the electron spot and of the total excess energy."""
    o, areas, sites = setup()
    n = areas.shape[0]
    hit = GaussianHotspot(center=(0.0, 0.0), radius=1.0, energy=1.0, t0=0.02, duration=0.005)
    p = TwoTempParameters(C_e0=C_e0, C_ph0=C_ph0, kappa_e=k_e, kappa_ph=0.0, G0=G)
    th_e, th_ph = jnp.ones(n), jnp.ones(n)
    times, var_e, var_tot = [], [], []
    for k in range(int(round(t_end / (seg * dt)))):
        th_e, th_ph, _ = run_twotemp(th_e, th_ph, o, p, dt, seg, sites=sites,
                                     sources_e=[hit._replace(t0=hit.t0 - k * seg * dt)])
        times.append((k + 1) * seg * dt)
        var_e.append(variance(th_e, areas, sites))
        e_tot = C_e0 * (np.asarray(th_e) - 1) + C_ph0 * (np.asarray(th_ph) - 1)   # energy-weighted
        var_tot.append(variance(1 + e_tot, areas, sites))
    return np.asarray(times), np.asarray(var_e), np.asarray(var_tot)


def test_fast_electron_spreading_before_handover():
    C_e0, k_e, G = 0.2, 0.4, 0.05                       # tau_e-ph = C_e0 / G = 4
    t, var_e, _ = _spread(G, 0.8)
    early = (t > 0.1) & (t < 0.6)                       # t << tau_e-ph
    slope = np.polyfit(t[early], var_e[early], 1)[0]
    print(f"\n  early electron spreading: d var/dt {slope:.3f} (2 D_e = {2 * k_e / C_e0:.3f})")
    assert abs(slope / (2 * k_e / C_e0) - 1) < 0.1


def test_slow_tail_in_local_equilibrium():
    """With fast exchange (tau_e-ph = 0.2 << diffusion time across the spot)
    electrons and phonons share one temperature and the heat spreads with the
    combined diffusivity kappa_e / (C_e + C_ph). (With slow exchange and
    immobile phonons it spreads SLOWER than that — phonon heat stays where it
    was dumped — so the combined rate needs local equilibrium.) Measured well
    before the spot reaches the domain edge."""
    C_e0, C_ph0, k_e, G = 0.2, 0.8, 0.4, 1.0
    t, _, var_tot = _spread(G, 6.0)
    late = (t > 2.0) & (t < 6.0)                        # >> tau_e-ph, variance << (domain/2)^2
    slope = np.polyfit(t[late], var_tot[late], 1)[0]
    D_comb = k_e / (C_e0 + C_ph0)
    print(f"\n  local-equilibrium tail: d var/dt {slope:.3f} (2 D_comb = {2 * D_comb:.3f}; electrons alone "
          f"would spread at {2 * k_e / C_e0:.1f})")
    assert abs(slope / (2 * D_comb) - 1) < 0.1


def test_handover_rate_with_equal_diffusivities():
    o, areas, sites = setup(0.5, 12.0)
    n = areas.shape[0]
    C_e0, C_ph0, G, D = 0.25, 0.75, 0.2, 0.3
    p = TwoTempParameters(C_e0=C_e0, C_ph0=C_ph0, kappa_e=D * C_e0, kappa_ph=D * C_ph0, G0=G)
    th_e0 = 1 + jnp.exp(-jnp.sum(sites**2, axis=1) / 2.0)          # initial electron spot
    dt, steps = 0.02, 100
    th_e, th_ph, _ = run_twotemp(th_e0, jnp.ones(n), o, p, dt, steps)
    e_e = float(jnp.sum(areas * C_e0 * (th_e - 1)))
    e_ph = float(jnp.sum(areas * C_ph0 * (th_ph - 1)))
    f_eq = C_e0 / (C_e0 + C_ph0)
    k = G * (1 / C_e0 + 1 / C_ph0)
    exact = f_eq + (1 - f_eq) * (1 / (1 + dt * k)) ** steps
    got = e_e / (e_e + e_ph)
    print(f"\n  hand-over: electron share of the excess energy {got:.6f} (exact discrete {exact:.6f}, "
          f"continuous {f_eq + (1 - f_eq) * math.exp(-k * dt * steps):.6f}; equilibrium {f_eq})")
    assert abs(got - exact) < 1e-9
