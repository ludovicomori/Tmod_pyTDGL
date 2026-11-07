"""
stack.py — layered 3D stacks above and below the film, in the film's dimensionless units
=========================================================================================
For tdgl.thermal.substrate (per-layer SubstrateParams.C, .kappa and a per-layer LET for track_segments),
used by the kinetic model's 3D option (kinetic.spatial.KineticSubstrate, below and as a cover above the
film) and by the 2T 3D animation (examples/detector/animate_3d.py --stack).

Layers are (name, thickness in nm), listed AWAY from the film (below: downwards; cover: upwards).
Layer materials at temperature T:
  SiO2   the glass model (kinetic.materials.AmorphousSiO2), bulk conductivity (layers >> its mean free
         path only for the thick ones: a thin layer is surface-limited, kappa_layer)
  aSi    amorphous Si: NOT measured here. Assumed glass-like (the universal low-temperature behaviour of
         amorphous solids, Zeller & Pohl): the SiO2 glass model, surface-limited to its thickness
  Si     crystalline Si: Debye c (T_D = 645 K), kappa = c v l / 3 with a boundary-limited mean free path l
         (default 10 um). At < 1 K phonons in Si are ballistic over ~mm: a diffusive layer is only a
         stand-in (it gets the stored energy and the conduction scale right, not the ballistic arrival)
In film units (tdgl.thermal.substrate): C_k = c_k / c_film(T), kappa_k = kappa tau_0 / (c_film(T) xi^2),
dz_k in xi (graded from dz0 within each material layer, restarting at each interface), and the LET of a
120 GeV proton (restricted, delta electrons below 50 keV kept) in film energy units per xi.

The PIXEL stack (the device of the calibration roadmap): a 3 nm WSi line with a 3 nm a-Si cap at the bottom
of a 40 nm SiO2 layer (34 nm of SiO2 above the cap), on 240 nm SiO2 on a 525 um Si wafer (then glue, 10 um
Au, Cu: beyond the reach of a TDGL-scale run, ~0.5 um in 100 ps even ballistically, and not modelled).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .materials import KB, NA, SIO2_GLASS, KineticMaterial

PIXEL_BELOW = (("SiO2", 240.0), ("Si", 2000.0))      # Si truncated at 2 um (run-scale reach, see above)
PIXEL_COVER = (("aSi", 3.0), ("SiO2", 34.0))


@dataclass(frozen=True)
class CrystallineSi:
    rho: float = 2330.0
    T_D: float = 645.0
    v: float = 6000.0           # m/s, Debye-mean (est.)
    mfp_m: float = 10e-6        # boundary-limited mean free path (est.)
    molar_mass: float = 28.085e-3

    def c(self, T):
        n = self.rho / self.molar_mass * NA
        return 12 * np.pi**4 / 5 * n * KB * (T / self.T_D) ** 3

    def kappa(self, T):
        return self.c(T) * self.v * self.mfp_m / 3.0


SI_CRYSTAL = CrystallineSi()
PARTICLES = {"SiO2": "SIO2", "aSi": "SI", "Si": "SI"}


def layer_props(name, T, thickness_nm):
    """(c [J/(m^3 K)], kappa [W/(m K)]) of one layer at T."""
    if name == "SiO2":
        k = SIO2_GLASS.kappa_layer(T, thickness_nm) if thickness_nm < 1e3 else SIO2_GLASS.kappa(T)
        return SIO2_GLASS.c(T), k
    if name == "aSi":
        return SIO2_GLASS.c(T), SIO2_GLASS.kappa_layer(T, thickness_nm)
    if name == "Si":
        return SI_CRYSTAL.c(T), SI_CRYSTAL.kappa(T)
    raise ValueError(f"unknown layer material {name}")


def layer_coefficients(name, thickness_nm):
    """Temperature laws of a layer, c(T) = a1 T + a3 T^3 [J/(m^3 K)] and
    1 / kappa(T) = inv_kb2 / T^2 + 1 / (c(T) vl3)   [W/(m K)]
    (bulk glass kappa = kb2 T^2, in series with the surface-limited c v l / 3; vl3 = v l / 3, inf = no limit)."""
    g, si = SIO2_GLASS, SI_CRYSTAL
    if name in ("SiO2", "aSi"):
        a1 = g.rho * g.A_mass
        a3 = g.B_debye
        inv_kb2 = 1.0 / g.kappa(1.0)
        thin = name == "aSi" or thickness_nm < 1e3
        vl3 = g.v * thickness_nm * 1e-9 / 3.0 if thin else np.inf
        return a1, a3, inv_kb2, vl3
    if name == "Si":
        return 0.0, si.c(1.0), 0.0, si.v * si.mfp_m / 3.0
    if name == "vacuum":                       # a free surface: tiny storage, near-zero conductance (non-singular)
        return 1e-6 * g.rho * g.A_mass, 0.0, 1e12 / g.kappa(1.0), np.inf
    raise ValueError(f"unknown layer material {name}")


def build_stack(mat: KineticMaterial, layers, T=None, dz0_xi=0.5, ratio=1.3, E_MeV=120e3, t_cut_MeV=0.05,
                vacuum_cap=False):
    """Per-layer arrays for tdgl.thermal.substrate in the film's units, layers listed away from the film.
    vacuum_cap: append a thin, nearly insulating layer (a cover's free surface: the substrate solver's far
    boundary is a cold plate, so an adiabatic top is a near-zero conductance there).
    Returns dict(dz, C, kappa, let, name, a1, a3, inv_kb2, vl3) as numpy arrays (Nz,): C, kappa at T (the
    linear solver), and the temperature laws (layer_coefficients) for the nonlinear one (kinetic/stack_nl)."""
    from tdgl.thermal import particles as P
    from tdgl.thermal.substrate import graded_layers
    T = mat.T_b if T is None else T
    c_f = mat.c_film(T)
    xi = mat.xi_nm
    dz, C, kap, let, names, coef = [], [], [], [], [], []
    for name, h_nm in layers:
        d = graded_layers(h_nm / xi, min(dz0_xi, 0.5 * h_nm / xi), ratio)
        c, k = layer_props(name, T, h_nm)
        L = P.let_eV_per_nm(E_MeV, getattr(P, PARTICLES[name]), t_cut_MeV=t_cut_MeV) * xi / mat.energy_unit_eV
        for h in d:
            dz.append(h)
            C.append(c / c_f)
            kap.append(k * mat.tau0_ps * 1e-12 / (c_f * (xi * 1e-9) ** 2))
            let.append(L)
            names.append(name)
            coef.append(layer_coefficients(name, h_nm))
    if vacuum_cap:
        dz.append(dz0_xi)
        C.append(1e-6)
        kap.append(1e-12)
        let.append(0.0)
        names.append("vacuum")
        coef.append(layer_coefficients("vacuum", 0.0))
    coef = np.asarray(coef, dtype=float)
    out = {k: np.asarray(v) for k, v in dict(dz=dz, C=C, kappa=kap, let=let, name=names).items()}
    out.update(a1=coef[:, 0], a3=coef[:, 1], inv_kb2=coef[:, 2], vl3=coef[:, 3])
    return out


def h_K_for(mat: KineticMaterial, stack, share=1.0, T=None):
    """Film-stack boundary conductance h_K so that this stack takes `share` of the film phonons' escape rate
    1 / tau_esc (kinetic.spatial: tau_esc' = C_ph0 / g_top, g_top = 1 / (1/h_K + dz0 / (2 kappa_0)))."""
    T = mat.T_b if T is None else T
    C_ph0 = mat.c_ph(T) / mat.c_film(T)
    g = share * C_ph0 / (mat.tau_esc_ps / mat.tau0_ps)
    inv = 1.0 / g - stack["dz"][0] / (2 * stack["kappa"][0])
    if inv <= 0:
        raise ValueError("the first layer conducts slower than the escape share: make dz0 thinner")
    return 1.0 / inv


def film_at(mat: KineticMaterial, d_nm):
    """The material with a different film thickness: the escape time scales with d (tau_esc = 4 d / (eta u),
    the acoustic-mismatch escape), everything per volume unchanged."""
    return mat.at(d_nm=d_nm, tau_esc_ps=mat.tau_esc_ps * d_nm / mat.d_nm, name=f"{mat.name}, d = {d_nm:g} nm")
