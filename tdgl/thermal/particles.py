"""
particles.py — charged-particle energy loss -> 2D thermal load (paper Sec. particle)
=====================================================================================
Mean electronic stopping power from the Bethe formula (no shell, density or
Barkas corrections), for compounds by Bragg additivity:

    -dE/dx / rho = K z^2 (Z/A) / beta^2 [ 1/2 ln(2 m_e c^2 beta^2 gamma^2 W_max / I^2) - beta^2 ]
    W_max = 2 m_e c^2 beta^2 gamma^2 / (1 + 2 gamma m_e/M + (m_e/M)^2)
    Z/A = sum_j w_j Z_j/A_j,   ln I = sum_j w_j (Z_j/A_j) ln I_j / (Z/A)

Accuracy: ~1-2 % for protons above ~10 MeV (checked against the tabulated
value for water at 100 MeV in tdgl/test/test_thermal_particles.py); it
degrades below a few MeV (shell corrections) and does not describe the Bragg
peak region. Use tabulated stopping powers (e.g. NIST PSTAR) or Geant4 there.

Elemental constants (Z, A, mean excitation energy I) are standard values;
compound densities are typical bulk values — replace them with the measured
values of the actual films. Bragg additivity with free-atom I values
underestimates compound I somewhat (water: 69 vs ~75 eV recommended),
which changes S by ~1 % at 100 MeV.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

K_BETHE = 0.307075          # MeV cm^2 / mol
ME_C2 = 0.51099895          # MeV
MP_C2 = 938.27208816        # MeV
EV = 1.602176634e-19        # J

# Z, A (g/mol), I (eV)
ELEMENTS = {
    "H": (1, 1.008, 19.2),
    "N": (7, 14.007, 82.0),
    "O": (8, 15.999, 95.0),
    "Si": (14, 28.085, 173.0),
    "Nb": (41, 92.906, 417.0),
    "W": (74, 183.84, 727.0),
}


@dataclass(frozen=True)
class Material:
    """A compound by atom counts, e.g. {"Nb": 1, "N": 1}, and its density (g/cm^3)."""

    name: str
    atoms: Dict[str, int]
    density: float

    @property
    def mass_fractions(self):
        m = {el: n * ELEMENTS[el][1] for el, n in self.atoms.items()}
        tot = sum(m.values())
        return {el: v / tot for el, v in m.items()}

    @property
    def z_over_a(self):
        return sum(w * ELEMENTS[el][0] / ELEMENTS[el][1] for el, w in self.mass_fractions.items())

    @property
    def mean_excitation_eV(self):
        za = self.z_over_a
        ln_i = sum(w * ELEMENTS[el][0] / ELEMENTS[el][1] * math.log(ELEMENTS[el][2])
                   for el, w in self.mass_fractions.items()) / za
        return math.exp(ln_i)


NBN = Material("NbN", {"Nb": 1, "N": 1}, 8.4)          # typical film density (check for your films)
SI = Material("Si", {"Si": 1}, 2.33)
SIO2 = Material("SiO2", {"Si": 1, "O": 2}, 2.2)        # amorphous / fused silica
WATER = Material("water", {"H": 2, "O": 1}, 1.0)


def density_effect(beta_gamma: float, mat: Material) -> float:
    """Density-effect correction delta (Sternheimer & Peierls generic
    parametrization for condensed materials; m = 3):

        hbar w_p = 28.816 sqrt(rho Z/A) eV,  C = 2 ln(I / hbar w_p) + 1,
        I < 100 eV: x1 = 2, x0 = 0.2 (C < 3.681) else 0.326 C - 1.0
        I >= 100 eV: x1 = 3, x0 = 0.2 (C < 5.215) else 0.326 C - 1.5
        a = (C - 4.606 x0) / (x1 - x0)^3,  x = log10(beta gamma)
        delta = 0 (x < x0); 4.606 x - C + a (x1 - x)^3 (x0 <= x < x1);
                4.606 x - C (x >= x1)

    It matters near and above minimum ionization (it produces the Fermi
    plateau); it is negligible below ~1 GeV for protons."""
    hwp = 28.816 * math.sqrt(mat.density * mat.z_over_a)
    I = mat.mean_excitation_eV
    cbar = 2 * math.log(I / hwp) + 1
    if I < 100:
        x1, x0 = 2.0, (0.2 if cbar < 3.681 else 0.326 * cbar - 1.0)
    else:
        x1, x0 = 3.0, (0.2 if cbar < 5.215 else 0.326 * cbar - 1.5)
    a = (cbar - 4.606 * x0) / (x1 - x0) ** 3
    x = math.log10(beta_gamma)
    if x < x0:
        return 0.0
    if x < x1:
        return 4.606 * x - cbar + a * (x1 - x) ** 3
    return 4.606 * x - cbar


def mass_stopping_power(kinetic_MeV: float, mat: Material, mass_MeV: float = MP_C2, z: int = 1,
                        t_cut_MeV: float = None) -> float:
    """Mean electronic stopping power -dE/dx / rho in MeV cm^2 / g (Bethe with
    the density effect). With t_cut_MeV: the RESTRICTED energy loss, counting
    only collisions that give the electron less than t_cut — the energy that
    stays near the track when faster delta electrons escape a thin layer:

        [1/2 ln(2 m c^2 b^2 g^2 T_cut / I^2) - b^2/2 (1 + T_cut/W_max) - delta/2]
    """
    gamma = 1.0 + kinetic_MeV / mass_MeV
    beta2 = 1.0 - 1.0 / gamma**2
    bg2 = beta2 * gamma**2
    r = ME_C2 / mass_MeV
    w_max = 2 * ME_C2 * bg2 / (1 + 2 * gamma * r + r**2)
    i_MeV = mat.mean_excitation_eV * 1e-6
    delta = density_effect(math.sqrt(bg2), mat)
    if t_cut_MeV is None or t_cut_MeV >= w_max:
        bracket = 0.5 * math.log(2 * ME_C2 * bg2 * w_max / i_MeV**2) - beta2 - delta / 2
    else:
        bracket = (0.5 * math.log(2 * ME_C2 * bg2 * t_cut_MeV / i_MeV**2)
                   - beta2 / 2 * (1 + t_cut_MeV / w_max) - delta / 2)
    return K_BETHE * z**2 * mat.z_over_a / beta2 * bracket


def let_eV_per_nm(kinetic_MeV: float, mat: Material, **kw) -> float:
    """Linear energy transfer S rho in eV / nm (kw: t_cut_MeV for the restricted loss)."""
    return mass_stopping_power(kinetic_MeV, mat, **kw) * mat.density * 1e6 / 1e7   # MeV/cm -> eV/nm


def film_deposit_eV(kinetic_MeV: float, mat: Material, thickness_nm: float, angle_deg: float = 0.0,
                    t_cut_MeV: float = None) -> float:
    """Energy deposited crossing a layer of thickness d at angle alpha:
    S rho d / cos alpha (mean; restricted to delta electrons below t_cut if
    given). For nm films a fast particle has only a few collisions, so the
    actual deposit fluctuates strongly around this value."""
    return let_eV_per_nm(kinetic_MeV, mat, t_cut_MeV=t_cut_MeV) * thickness_nm / math.cos(math.radians(angle_deg))
