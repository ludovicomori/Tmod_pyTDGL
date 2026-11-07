"""
test_thermal_units.py — THERMAL_ROADMAP.md phase T0: unit conversion
=====================================================================
  1. FilmScales reproduces pyTDGL's own scales (Device.tau0, Device.V0,
     Device.K0 / d) for a thin NbN-like film.
  2. Each dimensionless thermal group, multiplied back by its scale,
     recovers the physical term: diffusion, escape, Joule power for
     phi = V_0 mu, contact sink, deposited energy.
  3. epsilon_0 = T_c / T_b - 1 is refused above 1 (T_b < T_c / 2).
"""

import math

import pytest

import tdgl
from tdgl.geometry import box
from tdgl.thermal.units import (
    FilmScales, PhysicalThermal, dimensionless_energy, dimensionless_thermal, epsilon_at_bath,
)

XI, LAM, D, SIGMA = 5e-9, 400e-9, 5e-9, 5e5          # m, m, m, S/m (illustrative)
PHYS = PhysicalThermal(heat_capacity=2.0e4, conductivity=0.1, escape_time=40e-12,
                       T_bath=6.0, contact_sink=1e15)


def test_scales_match_pytdgl_device():
    layer = tdgl.Layer(coherence_length=5, london_lambda=400, thickness=5)
    film = tdgl.Polygon("film", points=box(100, 100))
    device = tdgl.Device("film", layer=layer, film=film, length_units="nm")
    s = FilmScales(XI, LAM, SIGMA)
    sig = tdgl.ureg(f"{SIGMA} S/m")
    tau0 = device.tau0(sig).to("s").magnitude
    V0 = device.V0(sig).to("V").magnitude
    J0 = (device.K0 / device.thickness).to("A/m**2").magnitude
    print(f"\n  tau0 {s.tau0:.3e} s (pyTDGL {tau0:.3e}), V0 {s.V0:.3e} V ({V0:.3e}), "
          f"J0 {s.J0:.3e} A/m^2 ({J0:.3e})")
    for mine, ref in ((s.tau0, tau0), (s.V0, V0), (s.J0, J0)):
        assert abs(mine / ref - 1) < 1e-8


def test_dimensionless_groups_recover_physical_terms():
    s = FilmScales(XI, LAM, SIGMA)
    p = dimensionless_thermal(PHYS, s)
    c, Tb, tau0 = PHYS.heat_capacity, PHYS.T_bath, s.tau0
    rate = c * Tb / tau0                      # W/m^3 per unit dimensionless term
    # diffusion: kappa' lap' theta  <->  k lap T  with lap = lap' / xi^2, T = Tb theta
    assert abs(p.conductivity * rate / (PHYS.conductivity * Tb / XI**2) - 1) < 1e-12
    # escape: (theta-1)/tau'  <->  c (T-Tb)/tau_esc
    assert abs((rate / p.escape_time) / (c * Tb / PHYS.escape_time) - 1) < 1e-12
    # Joule: eta |grad' mu|^2  <->  sigma |grad phi|^2 with phi = V0 mu, grad = grad'/xi
    g = 0.37
    assert abs(p.joule * g**2 * rate / (SIGMA * (s.V0 * g / XI) ** 2) - 1) < 1e-12
    # contact sink
    assert abs(p.contact_sink * rate / (PHYS.contact_sink * Tb) - 1) < 1e-12
    # energy: E' * c Tb xi^2 d = E (a 1550 nm photon)
    E = 6.626e-34 * 2.998e8 / 1550e-9
    assert abs(dimensionless_energy(E, PHYS, s, D) * c * Tb * XI**2 * D / E - 1) < 1e-12
    print(f"\n  tau0 = {tau0 * 1e12:.3f} ps; kappa' = {p.conductivity:.3g}, tau_esc' = "
          f"{p.escape_time:.3g}, eta = {p.joule:.3g}, h_c' = {p.contact_sink:.3g}, "
          f"1550 nm photon E' = {dimensionless_energy(E, PHYS, s, D):.3g}")


def test_epsilon_bound():
    assert abs(epsilon_at_bath(10.0, 6.0) - 2 / 3) < 1e-15
    with pytest.raises(ValueError):
        epsilon_at_bath(10.0, 4.0)
