"""
test_thermal_particles.py — proton stopping power (Bethe) for the particle -> load conversion
==============================================================================================
  1. Water, 100 MeV protons: the tabulated electronic stopping power is
     7.289 MeV cm^2/g (NIST PSTAR); Bethe without corrections must be within 2 %.
  2. Bragg additivity: Z/A and I of water from H and O.
  3. Physics trends: stopping power falls with energy (above ~1 MeV), is
     lower per gram in heavier materials (lower Z/A, higher I), and the film
     deposit scales with d / cos(alpha).
"""

import math

from tdgl.thermal.particles import (
    NBN, SI, SIO2, WATER, film_deposit_eV, let_eV_per_nm, mass_stopping_power,
)


def test_water_100MeV_against_tabulated():
    s = mass_stopping_power(100.0, WATER)
    print(f"\n  water, 100 MeV p: Bethe {s:.3f} MeV cm2/g (tabulated 7.289)")
    assert abs(s / 7.289 - 1) < 0.02


def test_minimum_ionization_with_density_effect():
    """Minimum of the mean stopping power (PDG tables): Si 1.664, water
    1.992 MeV cm^2/g. The density effect makes the RESTRICTED loss constant
    at very high energy (Fermi plateau: exactly constant once delta follows
    its asymptote, x >= x1); the MEAN loss keeps rising because W_max grows."""
    import numpy as np
    for mat, ref in ((SI, 1.664), (WATER, 1.992)):
        e = np.geomspace(300.0, 3e4, 300)
        s = [mass_stopping_power(x, mat) for x in e]
        k = int(np.argmin(s))
        s120 = mass_stopping_power(1.2e5, mat)
        r120 = mass_stopping_power(1.2e5, mat, t_cut_MeV=1e-3)
        print(f"\n  {mat.name}: minimum {s[k]:.3f} at {e[k] / 1e3:.2f} GeV (tabulated {ref}); "
              f"120 GeV mean {s120:.3f} (+{100 * (s120 / s[k] - 1):.0f} %), restricted < 1 keV {r120:.3f}")
        assert abs(s[k] / ref - 1) < 0.025
        p1, p2 = (mass_stopping_power(x, mat, t_cut_MeV=1e-3) for x in (5e6, 5e7))
        assert abs(p1 / p2 - 1) < 1e-3, "restricted loss must be on the Fermi plateau"
        assert r120 < s[k] < s120


def test_restricted_loss_120GeV_film():
    r = mass_stopping_power(1.2e5, SI, t_cut_MeV=1e-3) / mass_stopping_power(1.2e5, SI)
    print(f"\n  Si 120 GeV, restricted to delta electrons < 1 keV: {100 * r:.0f} % of the mean")
    assert 0.3 < r < 0.8


def test_bragg_additivity_water():
    assert abs(WATER.z_over_a - 0.5551) < 2e-3
    # Bragg additivity with free-atom I values gives ~69 eV, below the ~75 eV
    # recommended for liquid water (chemical binding / phase effects). That
    # ~8 % in I is only ~1 % in S at 100 MeV (see the test above).
    assert 66 < WATER.mean_excitation_eV < 72


def test_trends_and_geometry():
    e = [10.0, 30.0, 100.0, 300.0, 1000.0]
    for mat in (NBN, SI, SIO2):
        s = [mass_stopping_power(x, mat) for x in e]
        assert all(a > b for a, b in zip(s, s[1:])), mat.name
    assert mass_stopping_power(100.0, NBN) < mass_stopping_power(100.0, SI)   # per gram
    d1 = film_deposit_eV(100.0, NBN, 5.0)
    assert abs(film_deposit_eV(100.0, NBN, 10.0) / d1 - 2) < 1e-12
    assert abs(film_deposit_eV(100.0, NBN, 5.0, angle_deg=60) / d1 - 2) < 1e-12
    print("\n  LET (eV/nm) for p at 10/100/1000 MeV: " + "; ".join(
        f"{m.name} " + "/".join(f"{let_eV_per_nm(x, m):.2f}" for x in (10, 100, 1000)) for m in (NBN, SI, SIO2)))
