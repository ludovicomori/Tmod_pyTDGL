"""
units.py — physical heat-equation parameters -> dimensionless ThermalParameters
================================================================================
THERMAL_ROADMAP.md phase T0. pyTDGL's scales (docs/background.rst §Units):

    tau_0 = mu_0 sigma lambda^2            time
    xi                                     length
    J_0   = 4 xi B_c2 / (mu_0 lambda^2),   B_c2 = Phi_0 / (2 pi xi^2)
    V_0   = xi J_0 / sigma                 electric potential (mu)

Physical heat equation (per unit volume of a film of thickness d):

    c dT/dt = k lap T + sigma |grad phi|^2 - c (T - T_b)/tau_esc
              - h_c (T - T_b) + q

With theta = T / T_b, t = tau_0 t', r = xi r', phi = V_0 mu, and dividing by
c T_b / tau_0 (so the dimensionless heat capacity is C = 1):

    kappa' = k tau_0 / (c xi^2)              (= thermal diffusivity in xi^2/tau_0)
    tau'   = tau_esc / tau_0
    eta    = J_0^2 tau_0 / (sigma c T_b)     (since sigma V_0^2 / xi^2 = J_0^2 / sigma)
    h_c'   = h_c tau_0 / c
    E'     = E / (c T_b xi^2 d)              (a hotspot energy E in joules)
    t'     = t / tau_0,  r' = r / xi

and the TDGL pair-breaking parameter at the bath, epsilon_0 = T_c/T_b - 1,
must be <= 1 (T_b >= T_c / 2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .model import ThermalParameters

MU_0 = 4e-7 * math.pi            # T m / A (classical value, as used by pyTDGL)
PHI_0 = 2.067833848e-15          # Wb


@dataclass(frozen=True)
class FilmScales:
    """pyTDGL scales of a film. SI inputs: xi, lam [m], sigma [S/m]."""

    xi: float
    lam: float
    sigma: float

    @property
    def tau0(self) -> float:            # s
        return MU_0 * self.sigma * self.lam**2

    @property
    def Bc2(self) -> float:             # T
        return PHI_0 / (2 * math.pi * self.xi**2)

    @property
    def J0(self) -> float:              # A / m^2
        return 4 * self.xi * self.Bc2 / (MU_0 * self.lam**2)

    @property
    def V0(self) -> float:              # V
        return self.xi * self.J0 / self.sigma


@dataclass(frozen=True)
class PhysicalThermal:
    """Thermal properties in SI units.

    heat_capacity c [J / (m^3 K)], conductivity k [W / (m K)],
    escape_time tau_esc [s] (math.inf = none), contact_sink h_c [W / (m^3 K)],
    bath temperature T_b [K].
    """

    heat_capacity: float
    conductivity: float
    escape_time: float
    T_bath: float
    contact_sink: float = 0.0


def dimensionless_thermal(phys: PhysicalThermal, film: FilmScales,
                          joule_factor: float = 1.0) -> ThermalParameters:
    """ThermalParameters (C = 1) for the physical values. joule_factor
    multiplies eta (1 = all Joule power heats the film)."""
    c, tau0 = phys.heat_capacity, film.tau0
    return ThermalParameters(
        heat_capacity=1.0,
        conductivity=phys.conductivity * tau0 / (c * film.xi**2),
        escape_time=phys.escape_time / tau0,
        joule=joule_factor * film.J0**2 * tau0 / (film.sigma * c * phys.T_bath),
        contact_sink=phys.contact_sink * tau0 / c,
    )


def dimensionless_energy(energy: float, phys: PhysicalThermal, film: FilmScales,
                         thickness: float) -> float:
    """A deposited energy E [J] in a film of thickness d [m] -> E'."""
    return energy / (phys.heat_capacity * phys.T_bath * film.xi**2 * thickness)


def epsilon_at_bath(T_c: float, T_bath: float) -> float:
    """epsilon_0 = T_c / T_b - 1; pyTDGL requires <= 1 (T_b >= T_c / 2)."""
    eps = T_c / T_bath - 1.0
    if eps > 1.0:
        raise ValueError(f"T_bath = {T_bath} K < T_c/2 = {T_c / 2} K: epsilon_0 = {eps:.2f} > 1 "
                         "is outside the TDGL model's validity (pyTDGL requires epsilon <= 1)")
    return eps
