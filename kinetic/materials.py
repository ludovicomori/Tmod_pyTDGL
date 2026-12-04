"""
materials.py — superconductor material sets for the kinetic model, from physical properties
============================================================================================
A material is given by measurable properties; everything the models use is derived from them:

  TDGL       xi, tau_0 = mu_0 sigma lambda^2, the bath epsilon_0 = T_c / T_b - 1 (capped at 1:
             TDGL's bound; below T_c / 2 the kinetic gap carries the low-temperature physics)
             and a suggested gamma = 2 tau_E Delta / hbar (tau_E = tau_eph(T_c))
  heat / 2T  C_ph / C_e at T_b (C_e ~ T, C_ph ~ T^3), tau_e-ph(T_b) from tau_eph(T) ~ T^-p,
             diffusivities, phonon escape — as a spatial.TwoTempMatch, so the kinetic and the 2T
             models share their thermal limit for this material
  kinetic    alpha^2 F ~ Omega^n with n = p - 1 (p = 3 <-> Debye, n = 2, the default law),
             the e-e time tau_ee(k_B T_c) and its exponent
  energy     the 2T energy unit c(T_b) T_b xi^2 d, in eV

  detector   the 1T groups of the detector studies (kappa', tau_esc', eta, energy scale, gamma) via
             tdgl.thermal.units, at TDGL's T_b = T_c / 2, with the oxide ratios from AmorphousSiO2

Presets:
  NBN_LIKE   the paper's illustrative NbN-type set; reproduces the TwoTempMatch defaults and the
             nbn_like detector class (tested)
  WSI        amorphous WSi from MEASURED film data (dirty limit, KineticMaterial.dirty_limit): the
             3.4 nm W:Si = 3:1 film on Si/SiO2 of Sidorova et al. (T_c, rho, D, N_0, tau_eph, C_e/C_ph,
             tau_esc), tau_ee and the T^-3 law of Zhang et al. 2018. Sources and ranges in WSI.sources /
             WSI.note. WSI_LIKE is the same object (the name the earlier runs used).
  SIO2_GLASS amorphous SiO2 below ~1.5 K: c = A T + B_D T^3 (Zeller & Pohl 1971; Debye from T_D),
             kappa = k_B^3 T^2 / (6 pi hbar^2) * 3 / (C v) (tunnelling model, C and v measured)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

MU0 = 4e-7 * np.pi
HBAR = 1.054571817e-34
KB = 1.380649e-23
EV = 1.602176634e-19
NA = 6.02214076e23


@dataclass(frozen=True)
class AmorphousSiO2:
    """Vitreous silica at T <~ 1.5 K (tunnelling two-level systems + Debye phonons).

    c(T) = rho (A T) + B_D T^3        A: Zeller & Pohl, PRB 4, 2029 (1971), A = 10 erg/(g K^2) within x2,
                                      measured 0.1-1 K; B_D: Debye from T_D (a lower bound: the measured
                                      cubic term has an excess over Debye)
    kappa(T) = k_B^3 T^2 / (6 pi hbar^2) * 3 / (C v)
                                      tunnelling-model resonant scattering (each of 3 modes at the mean
                                      velocity); C = P gamma^2 / (rho v^2) = 3.0e-4, v = 4163 m/s, T_D = 348 K,
                                      rho = 2200 kg/m^3: Yu & Carruzzo (arXiv:2101.02787), table of glasses.
                                      Measured: kappa ~ T^1.8 below 1 K (Zeller & Pohl) — T^2 is the model.
    Above ~1.5 K the plateau (kappa ~ const) and the boson-peak heat capacity take over: not modelled."""
    rho: float = 2200.0             # kg/m^3
    A_mass: float = 1e-3            # J/(kg K^2)  (= 10 erg/(g K^2))
    T_D: float = 348.0              # K
    v: float = 4163.0               # m/s, Debye-mean sound velocity
    C_tls: float = 3.0e-4           # tunnelling strength
    molar_mass: float = 60.08e-3    # kg/mol
    atoms: int = 3
    T_valid: float = 1.5            # K

    @property
    def B_debye(self):
        n = self.atoms * self.rho / self.molar_mass * NA
        return 12 * np.pi**4 / 5 * n * KB / self.T_D**3

    def c(self, T):
        """Volumetric heat capacity, J/(m^3 K)."""
        return self.rho * self.A_mass * T + self.B_debye * T**3

    def kappa(self, T):
        """Bulk thermal conductivity, W/(m K)."""
        return KB**3 * T**2 / (6 * np.pi * HBAR**2) * 3.0 / (self.C_tls * self.v)

    def mfp(self, T):
        """Bulk phonon mean free path 3 kappa / (c v), m (~3 um at 0.8 K: ballistic on the film's scale)."""
        return 3.0 * self.kappa(T) / (self.c(T) * self.v)

    def kappa_layer(self, T, d_nm):
        """In-plane conductivity of a layer d thick: the mean free path limited by the layer's surfaces,
        1/l = 1/l_bulk + 1/d (Matthiessen, Casimir limit l -> d), kappa = c v l / 3."""
        l = 1.0 / (1.0 / self.mfp(T) + 1.0 / (d_nm * 1e-9))
        return self.c(T) * self.v * l / 3.0


SIO2_GLASS = AmorphousSiO2()


@dataclass(frozen=True)
class KineticMaterial:
    name: str
    T_c: float              # K
    T_b: float              # K (bath / operating temperature)
    xi_nm: float            # coherence length
    lambda_nm: float        # London penetration depth
    d_nm: float             # film thickness
    sigma: float            # normal conductivity, S/m
    gamma_S: float          # Sommerfeld coefficient, J / (m^3 K^2): c_e = gamma_S T
    r_c: float              # C_ph / C_e at T_c
    D_e: float              # electron diffusivity, nm^2/ps (= 0.01 cm^2/s)
    D_ph: float             # in-plane phonon diffusivity of the film, nm^2/ps
    tau_eph_ps: float       # electron-phonon energy-relaxation time C_e / G ...
    tau_eph_at_K: float     # ... measured at this temperature
    p_eph: float = 3.0      # tau_eph ~ T^-p (3: Debye, alpha^2 F ~ Omega^2)
    tau_esc_ps: float = 40.0        # phonon escape to the substrate
    tau_ee_ps: Optional[float] = None   # e-e time at E = k_B T_c (None: off)
    ee_power: float = 1.0
    note: str = ""
    sources: tuple = ()
    density_g_cm3: Optional[float] = None   # for the stopping power (energy scale of the detector class)
    atoms: Optional[tuple] = None           # ((element, count), ...) for the stopping power

    @classmethod
    def dirty_limit(cls, *, name, T_c, T_b, d_nm, rho_uOhm_cm, D_cm2_s, r_c, tau_eph_ps, tau_eph_at_K,
                    N0_per_eV_cm3=None, **kw):
        """A film from measured T_c, resistivity and diffusivity (dirty limit, BCS gap):
        xi(0)^2 = pi hbar D / (8 k_B T_c)  (GL coherence length from dB_c2/dT, linear extrapolation),
        lambda(0)^2 = hbar rho / (pi mu_0 Delta_0), Delta_0 = 1.764 k_B T_c  (so tau_0 = hbar / (pi Delta_0)),
        gamma_S = (pi^2/3) k_B^2 N_0, N_0 = 1 / (e^2 rho D) (Einstein) unless measured."""
        rho = rho_uOhm_cm * 1e-8
        D = D_cm2_s * 1e-4
        delta0 = 1.764 * KB * T_c
        xi = np.sqrt(np.pi * HBAR * D / (8 * KB * T_c))
        lam = np.sqrt(HBAR * rho / (np.pi * MU0 * delta0))
        N0 = 1.0 / (EV**2 * rho * D) if N0_per_eV_cm3 is None else N0_per_eV_cm3 * 1e6 / EV
        gamma_S = np.pi**2 / 3 * KB**2 * N0
        return cls(name=name, T_c=T_c, T_b=T_b, xi_nm=xi * 1e9, lambda_nm=lam * 1e9, d_nm=d_nm, sigma=1.0 / rho,
                   gamma_S=gamma_S, r_c=r_c, D_e=D * 1e6, tau_eph_ps=tau_eph_ps, tau_eph_at_K=tau_eph_at_K, **kw)

    # ── derived quantities ────────────────────────────────────────────────
    @property
    def tau0_ps(self):
        return MU0 * self.sigma * (self.lambda_nm * 1e-9) ** 2 * 1e12

    @property
    def Tb(self):
        """Bath temperature in T_c."""
        return self.T_b / self.T_c

    @property
    def eps0_natural(self):
        return self.T_c / self.T_b - 1.0

    @property
    def eps0_tdgl(self):
        """TDGL's bath epsilon, capped at 1 (TDGL requires epsilon <= 1)."""
        return min(1.0, self.eps0_natural)

    @property
    def ratio_ph_e_bath(self):
        return self.r_c * (self.T_b / self.T_c) ** 2

    def tau_eph_at(self, T):
        return self.tau_eph_ps * (self.tau_eph_at_K / T) ** self.p_eph

    @property
    def eph_power(self):
        return self.p_eph - 1.0

    @property
    def gamma_tdgl(self):
        """2 tau_E Delta / hbar with tau_E = tau_eph(T_c), Delta = 1.764 k_B T_c (the generalized-TDGL gamma)."""
        return 2 * self.tau_eph_at(self.T_c) * 1e-12 * 1.764 * KB * self.T_c / HBAR

    @property
    def c_total_bath(self):
        """Total volumetric heat capacity at T_b, J/(m^3 K)."""
        return self.gamma_S * self.T_b * (1.0 + self.ratio_ph_e_bath)

    @property
    def energy_unit_eV(self):
        """The 2T energy unit c T_b xi^2 d."""
        return self.c_total_bath * self.T_b * (self.xi_nm * 1e-9) ** 2 * (self.d_nm * 1e-9) / EV

    def two_temp_match(self):
        """The spatial.TwoTempMatch for this material (dimensionless, TDGL units)."""
        from .spatial import TwoTempMatch
        r = self.ratio_ph_e_bath
        C_e0 = 1.0 / (1.0 + r)
        to_tdgl = self.tau0_ps / self.xi_nm**2                    # nm^2/ps -> xi^2 / tau_0
        return TwoTempMatch(T_b=self.Tb, C_e0=C_e0, ratio_ph_e=r,
                            tau_eph=self.tau_eph_at(self.T_b) / self.tau0_ps,
                            kappa_e=self.D_e * to_tdgl * C_e0, kappa_ph=self.D_ph * to_tdgl * C_e0 * r,
                            tau_esc=self.tau_esc_ps / self.tau0_ps)

    @property
    def tau_ee0_tdgl(self):
        """tau_ee at k_B T_c in TDGL tau_0 (None: off)."""
        return None if self.tau_ee_ps is None else self.tau_ee_ps / self.tau0_ps

    def mesh_kwargs(self):
        """Keyword arguments for spatial.build_mesh."""
        return dict(match=self.two_temp_match(), eph_power=self.eph_power,
                    eps0=None if self.eps0_natural <= 1.0 else self.eps0_tdgl)

    def summary(self):
        m = self.two_temp_match()
        return {
            "T_b / T_c": self.Tb, "eps0 (natural)": self.eps0_natural, "eps0 (TDGL)": self.eps0_tdgl,
            "tau_0 [ps]": self.tau0_ps, "C_ph/C_e at T_b": self.ratio_ph_e_bath,
            "tau_eph(T_b) [ps]": self.tau_eph_at(self.T_b), "tau_eph(T_b) [tau_0]": m.tau_eph,
            "alpha^2F exponent n": self.eph_power, "D_e [xi^2/tau_0]": m.kappa_e / m.C_e0,
            "tau_esc [tau_0]": m.tau_esc, "tau_ee(k_B T_c) [tau_0]": self.tau_ee0_tdgl,
            "suggested TDGL gamma": self.gamma_tdgl, "energy unit [eV]": self.energy_unit_eV,
        }

    def at(self, **kw):
        return replace(self, **kw)

    # ── the film for the heat models and TDGL's units ─────────────────────
    @property
    def delta0_meV(self):
        return 1.764 * KB * self.T_c / EV * 1e3

    def c_e(self, T):
        return self.gamma_S * T

    def c_ph(self, T):
        return self.gamma_S * self.T_c * self.r_c * (T / self.T_c) ** 3

    def c_film(self, T):
        """Total volumetric heat capacity, J/(m^3 K)."""
        return self.c_e(T) + self.c_ph(T)

    def k_film(self, T):
        """In-plane thermal conductivity c_e D_e + c_ph D_ph, W/(m K) (the electron part is Wiedemann-Franz:
        with sigma = e^2 N_0 D, L_0 sigma T = gamma_S T D)."""
        return (self.c_e(T) * self.D_e + self.c_ph(T) * self.D_ph) * 1e-6

    def film_scales(self):
        from tdgl.thermal.units import FilmScales
        return FilmScales(self.xi_nm * 1e-9, self.lambda_nm * 1e-9, self.sigma)

    def oxide_ratios(self, T=None, glass: AmorphousSiO2 = None, clamp=False):
        """SiO2-to-film ratios at T (default T_b) for the in-plane oxide strip around the wire (a layer of the
        film's thickness d): k_void, c_void against the film's totals (1T map), and k_void_ph, c_void_ph against
        the film's phonons alone (2T / kinetic phonon map). The strip's conductivity is surface-limited
        (kappa_layer: the bulk mean free path, ~um, is far longer than d). Above the glass model's range: raises,
        or with clamp=True evaluates the glass at T_valid (the heat capacity is then a lower bound)."""
        glass = SIO2_GLASS if glass is None else glass
        T = self.T_b if T is None else T
        Tg = T
        if T > glass.T_valid:
            if not clamp:
                raise ValueError(f"T = {T} K is above the SiO2 model's range ({glass.T_valid} K)")
            Tg = glass.T_valid
        k_ox = glass.kappa_layer(Tg, self.d_nm)
        k_ph = self.c_ph(T) * self.D_ph * 1e-6
        return dict(k_void=k_ox / self.k_film(T), c_void=glass.c(Tg) / self.c_film(T),
                    k_void_ph=k_ox / k_ph if k_ph > 0 else np.inf, c_void_ph=glass.c(Tg) / self.c_ph(T), oxide_T=Tg)

    def substrate_ratios(self, T=None, glass: AmorphousSiO2 = None):
        """A thick SiO2 substrate under the film in the film's dimensionless units at T (default T_b), for
        tdgl.thermal.substrate.SubstrateParams: C = c_glass / c_film and kappa' = kappa_bulk tau_0 / (c_film xi^2);
        and h_K such that the film phonons escape in tau_esc (kinetic.spatial._escape_to_substrate:
        tau_esc' = C_ph0 / g_top, g_top = 1 / (1/h_K + dz0 / (2 kappa')); returned as a function of dz0)."""
        glass = SIO2_GLASS if glass is None else glass
        T = self.T_b if T is None else T
        if T > glass.T_valid:
            raise ValueError(f"T = {T} K is above the SiO2 model's range ({glass.T_valid} K)")
        C = glass.c(T) / self.c_film(T)
        kap = glass.kappa(T) * self.tau0_ps * 1e-12 / (self.c_film(T) * (self.xi_nm * 1e-9) ** 2)
        C_ph0 = self.c_ph(T) / self.c_film(T)
        tau_esc = self.tau_esc_ps / self.tau0_ps

        def h_K(dz0):
            inv = tau_esc / C_ph0 - dz0 / (2 * kap)
            if inv <= 0:
                raise ValueError("the top layer alone conducts slower than the escape: make dz0 thinner")
            return 1.0 / inv
        return dict(C=C, kappa=kap, h_K=h_K, C_ph0=C_ph0, tau_esc=tau_esc)

    def let_eV_per_nm(self, E_MeV=120e3, t_cut_MeV=1e-3):
        """Restricted energy loss of a proton in this film (needs atoms and density)."""
        from tdgl.thermal.particles import Material, let_eV_per_nm
        mat = Material(self.name, dict(self.atoms), self.density_g_cm3)
        return let_eV_per_nm(E_MeV, mat, t_cut_MeV=t_cut_MeV)

    def detector_class(self, T_b=None, gamma=None, u=5.79, reference=None, oxide=True):
        """The detector studies' dimensionless 1T class (examples/detector/common.py MATERIALS), from this
        film's physical properties at T_b (default T_c / 2: TDGL's epsilon_0 = 1, as for nbn_like):
        kappa' = k tau_0 / (c xi^2), tau_esc' = tau_esc / tau_0, eta = J_0^2 tau_0 / (sigma c T_b)
        (tdgl.thermal.units), gamma (default 2 tau_E Delta / hbar), and energy_scale: the factor turning a
        deposit E' given in the reference film's units into this film's, (LET / (c T_b xi^2))_this over
        (LET / (c T_b xi^2))_reference (reference default NBN_LIKE; the LET ratio is 1 without atoms).
        oxide: also the SiO2 ratios (k_void, c_void, c_void_ph, oxide_T) at T_b, the glass evaluated at
        min(T_b, its T_valid) — none for a film whose T_c / 2 is far above it (> 2 T_valid, e.g. NbN)."""
        from tdgl.thermal.units import PhysicalThermal, dimensionless_thermal
        T = 0.5 * self.T_c if T_b is None else T_b
        ref = NBN_LIKE if reference is None else reference
        p = dimensionless_thermal(PhysicalThermal(self.c_film(T), self.k_film(T), self.tau_esc_ps * 1e-12, T),
                                  self.film_scales())

        def unit(m, Tm):
            return m.c_film(Tm) * Tm * (m.xi_nm * 1e-9) ** 2

        T_ref = 0.5 * ref.T_c
        let = 1.0
        if self.atoms is not None and ref.atoms is not None:
            let = self.let_eV_per_nm() / ref.let_eV_per_nm()
        out = dict(gamma=self.gamma_tdgl if gamma is None else gamma, u=u, kappa=float(p.conductivity),
                   tau_esc=float(p.escape_time), eta=float(p.joule),
                   energy_scale=float(let * unit(ref, T_ref) / unit(self, T)))
        if oxide and T <= 2 * SIO2_GLASS.T_valid:
            out.update(self.oxide_ratios(T, clamp=True))
        return out


# The paper's illustrative NbN-type set (protons.Physical): xi 5 nm, lambda 400 nm, d 5 nm, sigma 5e5 S/m,
# c = 2e4 J/m^3K at 6 K with C_ph/C_e = 4 there, kappa_e / C_e0 = 0.09 xi^2/tau_0, tau_e-ph = 20 tau_0 at T_b,
# tau_esc = 400 tau_0. Reproduces spatial.TwoTempMatch() (tests).
_TAU0_NBN = MU0 * 5e5 * (400e-9) ** 2 * 1e12
NBN_LIKE = KineticMaterial(
    name="NbN-like (paper)", T_c=12.0, T_b=6.0, xi_nm=5.0, lambda_nm=400.0, d_nm=5.0, sigma=5e5,
    gamma_S=2e4 / 6.0 / 5.0, r_c=4.0 * 4.0, D_e=0.09 * 25.0 / _TAU0_NBN, D_ph=0.0025 * 25.0 / _TAU0_NBN,
    tau_eph_ps=20.0 * _TAU0_NBN, tau_eph_at_K=6.0, p_eph=3.0, tau_esc_ps=400.0 * _TAU0_NBN,
    note="the paper's illustrative NbN-type film; not a fit to one sample",
    density_g_cm3=8.4, atoms=(("Nb", 1), ("N", 1)))

# Amorphous WSi from measured film data (dirty limit). The film: d = 3.4 nm, W:Si = 3:1, amorphous, on
# thermally oxidised Si, Si cap (Sidorova et al.). Values chosen and how:
#   T_c 3.4 K, rho 2.02e-4 Ohm cm, D 0.58 cm^2/s (dB_c2/dT), N_0 5.3e22 /(eV cm^3)     [S, Table II]
#   tau_eph(T_c) 165 ps: middle of 140-190 ps at 3.4 K                                    [S, abstract]
#   p = 3: tau_eph 118 ps at 3.44 K -> 75 ps at 4 K (4 nm film) gives p = 3.0;
#     S's 3T fits at 2.65 K (tau_eph 290-400 ps) scale with p = 3 onto their 140-190 ps  [Z18, S]
#   C_ph/C_e(T_c) 1.7: S's fits give C_e/C_ph = 0.86-1.1 at 2.65 K, scaled as T^-2 -> 0.52-0.67 at T_c
#   tau_esc 400 ps: S's 2T fit consistent with tau_eph(T_c) (their 3T model instead has a phonon
#     bottleneck: escape of a group of phonons in ~2 ps, conversion ~1.1-1.3 ns)           [S, Fig. 9]
#   tau_ee(k_B T_c) 17.4 ps (4 nm film; 24.4 ps for 5 nm); exponent not recovered -> 1 (2D theory) [Z18]
#   derived (dirty limit): xi(0) 7.15 nm (Z17 measured 7.1-7.4 nm on 5 nm films), lambda(0) 807 nm
#     (Z17: 681-768 nm on 5 nm films), tau_0 = hbar / (pi Delta_0) = 0.40 ps, gamma_S 208 J/(m^3 K^2)
#   NOT measured: D_ph (in-plane phonon diffusivity, placeholder 1 nm^2/ps), the density (14.2 g/cm^3,
#     estimated from the atomic volumes of W and a-Si), T_b (0.8 K: an operating point; WSi SNSPDs run
#     at 0.1-2.5 K)
WSI = KineticMaterial.dirty_limit(
    name="WSi (3.4 nm film, measured)", T_c=3.4, T_b=0.8, d_nm=3.4, rho_uOhm_cm=202.0, D_cm2_s=0.58,
    N0_per_eV_cm3=5.3e22, r_c=1.7, tau_eph_ps=165.0, tau_eph_at_K=3.4, p_eph=3.0, D_ph=1.0,
    tau_esc_ps=400.0, tau_ee_ps=17.4, ee_power=1.0, density_g_cm3=14.2, atoms=(("W", 3), ("Si", 1)),
    note=("measured: T_c, rho, D, N_0, tau_eph(T_c) 140-190 ps, C_e/C_ph(2.65 K) 0.86-1.1, tau_ee(T_c) 17-24 ps, "
          "p = 3; ranges: tau_esc 2 ps (bottleneck group) - 400 ps (2T fit), D_ph and density not measured"),
    sources=("[S] M. Sidorova et al., 'Non-bolometric bottleneck in electron-phonon relaxation in ultrathin "
             "WSi film', Phys. Rev. B 97, 184512 (2018), arXiv:1607.07321",
             "[Z18] X. Zhang et al., 'Superconducting fluctuations and characteristic time scales in amorphous "
             "WSi', Phys. Rev. B 97, 174502 (2018), arXiv:1712.05019",
             "[Z17] X. Zhang et al., 'Characteristics of superconducting tungsten silicide WxSi1-x for single "
             "photon detection', Phys. Rev. B 94, 174509 (2016), arXiv:1607.07854",
             "[ZP] R. C. Zeller and R. O. Pohl, Phys. Rev. B 4, 2029 (1971) (SiO2: c = A T + B T^3, kappa ~ T^1.8)",
             "[YC] C. C. Yu and H. M. Carruzzo, 'Two-level systems and the tunneling model: a critical view', "
             "arXiv:2101.02787 (SiO2: rho, v, T_D, C)"))
WSI_LIKE = WSI

# The 4.7 nm W42Si58 film of Wang et al. 2025 (JINST 20 P12033), nominal values of the paper's 1D wire model
# (examples/compact/wire_model_uq.py): T_c 1.85 K, T_b 0.8 K, R_sq 750 Ohm (room temperature) -> rho 352.5 uOhm cm;
# D, r_c borrowed from the 3.4 nm film (Sidorova), N_0 from the Einstein relation 1 / (e^2 rho D) with this film's rho
# (as Sidorova obtained hers; 3.05e22 /(eV cm^3)), tau_eph scaled as T^-3 to this T_c, tau_esc 100 ps
# (range 2-400 ps).
# C_ph/C_e at T_c (r_c): Sidorova's fitted C_e/C_ph = 0.86-1.1 at 2.65 K (her 3.4 nm film, PRB 97 184512) carried to
# THIS film at T_c = 1.85 K: C_e scales with N_0 (3.05/5.3) and C_e/C_ph as T^-2 ((2.65/1.85)^2), so
# C_e/C_ph(T_c) = 0.98 x 0.5755 x 2.052 = 1.16 (1.0-1.3), r_c = 0.864. (Before 2026-12-03: r_c = 1.7 copied from WSI.)
# Variation: Vodolazov 2017's Debye-calculated 5.65 carried the same way, C_e/C_ph ~ 11 (r_c ~ 0.09).
WSI47 = KineticMaterial.dirty_limit(
    name="WSi 4.7 nm (Wang 2025)", T_c=1.85, T_b=0.8, d_nm=4.7, rho_uOhm_cm=750.0 * 4.7e-1, D_cm2_s=0.58,
    r_c=0.864, tau_eph_ps=165.0 * (3.4 / 1.85) ** 3, tau_eph_at_K=1.85, p_eph=3.0, D_ph=1.0,
    tau_esc_ps=100.0, density_g_cm3=10.5, atoms=(("W", 42), ("Si", 58)),   # 10.5: Si-rich estimate (14.2 was W5Si3)
    note="device film of Wang 2025; only T_c, R_sq (room T) and d measured on it, the rest borrowed from WSI")

PRESETS = {"nbn_like": NBN_LIKE, "wsi": WSI, "wsi_like": WSI, "wsi47": WSI47}
