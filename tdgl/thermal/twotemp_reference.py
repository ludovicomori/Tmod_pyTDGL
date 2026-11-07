"""
twotemp_reference.py — analytical / independent references for the 2T model
=============================================================================
A hierarchy of benchmarks of increasing complexity (TWO_TEMPERATURE_ROADMAP,
"Analytical benchmarks"), NumPy/SciPy only, independent of the JAX solver:

  L0  uniform field: d/dt [e, p] = M(0) [e, p] (exchange + escape)
  L1  one spatial mode with Laplacian eigenvalue mu (-lap v = mu v):
          d/dt [e, p] = M(mu) [e, p],
          M = [[-(k_e mu + G)/C_e,          G / C_e                      ],
               [ G / C_ph,        -(k_ph mu + G)/C_ph - 1/tau_esc         ]]
      continuous: e, p = expm(M t) [e0, p0]; backward Euler:
          ((I - dt M)^{-1})^n [e0, p0]
      The two eigenvalues are the fast (electron-like) and slow (combined)
      branches of the dispersion relation.
  L2  Gaussian hotspot in the infinite plane (linear, constant parameters):
      superposition of modes, mu = k^2, via the Hankel transform
          theta_e(r, t) - 1 = (1/2pi) int_0^inf [expm(M(k^2) t) X0(k)]_e J0(k r) k dk,
          X0(k) = (E / C_e) exp(-k^2 s0^2 / 2) [1, 0]  (energy E in the electrons)
  L3  nonlinear axisymmetric hotspot (C_e ~ th_e^n_e, C_ph ~ th_ph^n_ph,
      G ~ thbar^p, escape): method of lines on a fine radial grid (finite
      volumes in r, conservative), integrated with scipy's BDF — no closed form.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import j0


def mode_matrix(mu, C_e, C_ph, k_e, k_ph, G, tau_esc=np.inf):
    return np.array([[-(k_e * mu + G) / C_e, G / C_e],
                     [G / C_ph, -(k_ph * mu + G) / C_ph - 1.0 / tau_esc]])


def mode_continuous(X0, t, **par):
    return expm(mode_matrix(**par) * t) @ np.asarray(X0, float)


def mode_backward_euler(X0, dt, n, **par):
    A = np.linalg.inv(np.eye(2) - dt * mode_matrix(**par))
    return np.linalg.matrix_power(A, n) @ np.asarray(X0, float)


def branches(k, C_e, C_ph, k_e, k_ph, G, tau_esc=np.inf):
    """Decay rates (-eigenvalues) of the fast and slow branches vs wavenumber k."""
    lam = np.array([np.linalg.eigvals(mode_matrix(kk**2, C_e, C_ph, k_e, k_ph, G, tau_esc)) for kk in k])
    lam = np.sort(-lam.real, axis=1)
    return lam[:, 1], lam[:, 0]          # fast, slow


def gaussian_hotspot(r, t, E, s0, C_e, C_ph, k_e, k_ph, G, tau_esc=np.inf, k_max=None, n_k=4000):
    """L2: (theta_e - 1, theta_ph - 1) at radii r and time t for an energy E
    deposited at t = 0 in the electrons as a Gaussian of std s0."""
    r = np.atleast_1d(np.asarray(r, float))
    k_max = k_max or 12.0 / s0
    k = np.linspace(0.0, k_max, n_k)
    Xe, Xp = np.empty_like(k), np.empty_like(k)
    for i, kk in enumerate(k):
        X = expm(mode_matrix(kk**2, C_e, C_ph, k_e, k_ph, G, tau_esc) * t) @ np.array([1.0, 0.0])
        amp = E / C_e * np.exp(-kk**2 * s0**2 / 2)
        Xe[i], Xp[i] = amp * X[0], amp * X[1]
    J = j0(np.outer(r, k)) * k
    w = np.full_like(k, k[1] - k[0])
    w[0] = w[-1] = 0.5 * (k[1] - k[0])
    return (J * Xe) @ w / (2 * np.pi), (J * Xp) @ w / (2 * np.pi)


def radial_hotspot(t_out, E, s0, C_e0, C_ph0, k_e, k_ph, G0, tau_esc=np.inf, n_e=0.0, n_ph=0.0,
                   p_exchange=0.0, R=None, n_r=800):
    """L3: nonlinear axisymmetric 2T hotspot on a fine radial finite-volume
    grid (zero flux at r = 0 and r = R), BDF in time. Initial condition:
    theta_e - 1 = E / (C_e0 2 pi s0^2) exp(-r^2 / 2 s0^2) chosen so that the
    initial ENERGY (with C_e = C_e0 th^n_e) is E (enthalpy-consistent), theta_ph = 1.
    Returns r (cell centres) and arrays theta_e, theta_ph of shape (len(t_out), n_r)."""
    R = R or 12 * s0
    edges = np.linspace(0.0, R, n_r + 1)
    rc = 0.5 * (edges[:-1] + edges[1:])
    vol = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)            # area of each annulus
    face = 2 * np.pi * edges[1:-1]                               # interface lengths
    dr = edges[1] - edges[0]
    e_area = E / (2 * np.pi * s0**2) * np.exp(-rc**2 / (2 * s0**2))   # energy per area
    th_e0 = (1 + (n_e + 1) * e_area / C_e0) ** (1 / (n_e + 1))       # enthalpy = e_area
    y0 = np.concatenate([th_e0, np.ones(n_r)])

    def rhs(_, y):
        te, tp = y[:n_r], y[n_r:]
        Ce, Cp = C_e0 * te**n_e, C_ph0 * tp**n_ph
        G = G0 * (0.5 * (te + tp)) ** p_exchange
        fe = np.zeros(n_r)
        fp = np.zeros(n_r)
        qe = k_e * face * (te[1:] - te[:-1]) / dr
        qp = k_ph * face * (tp[1:] - tp[:-1]) / dr
        fe[:-1] += qe
        fe[1:] -= qe
        fp[:-1] += qp
        fp[1:] -= qp
        ex = G * (te - tp) * vol
        esc = 0.0 if np.isinf(tau_esc) else Cp / tau_esc * (tp - 1) * vol
        return np.concatenate([(fe - ex) / (Ce * vol), (fp + ex - esc) / (Cp * vol)])

    sol = solve_ivp(rhs, (0.0, float(np.max(t_out))), y0, t_eval=np.asarray(t_out, float), method="BDF",
                    rtol=1e-8, atol=1e-10)
    return rc, sol.y[:n_r].T, sol.y[n_r:].T
