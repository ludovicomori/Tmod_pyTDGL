"""
g4cmp_bridge.py — G4CMP phonon hits -> the kinetic film model -> TDGL
=====================================================================
The interface for coupling Geant4/G4CMP to this repository's kinetic model
(kinetic/, energy-resolved quasiparticles f(E) and phonons n(Omega), Chang-
Scalapino/Kaplan collisions) and its modified pyTDGL (tdgl/, JAX scan).

Division of labour (DETECTOR_ROADMAP.md §8): G4CMP transports phonons in the
3D substrate and records each phonon that ENTERS the film (time, position,
energy). From there this code takes over: the phonon is added to the film's
phonon distribution at its own energy Omega, and the kinetic collision
integrals decide what happens to it (pair breaking if Omega >= 2 Delta,
escape back to the substrate at the rate 1/tau_esc, re-absorption, ...).
So G4CMP's own film absorption (G4CMPKaplanQP) must be OFF for the film
whose response is computed here, or the hits recorded before it is applied.

Hit table (CSV with a header, or a ROOT TTree via uproot), one row per phonon:

    event   t_ns   x_nm   y_nm   E_meV

Units in the kinetic model: energies in k_B T_c, time in TDGL tau_0 (spatial)
or Kaplan tau_0 (0D), lengths in xi, energy content in the kinetic unit
N_0 (k_B T_c)^2 per xi^2 (see kinetic/spatial.py). `Units` converts.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from kinetic import spatial as SP
from kinetic import zerod as Z
from kinetic.materials import EV, KB, KineticMaterial

COLUMNS = ("event", "t_ns", "x_nm", "y_nm", "E_meV")


# ── reading hits ────────────────────────────────────────────────────────────

def read_hits(path, tree="hits"):
    """Hit table -> dict of numpy arrays (COLUMNS). CSV or ROOT (needs `pip install uproot`)."""
    if str(path).endswith(".root"):
        import uproot                                   # optional; not in requirements.txt
        return uproot.open(path)[tree].arrays(list(COLUMNS), library="np")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {c: np.array([float(r[c]) for r in rows]) for c in COLUMNS}


def select_event(hits, event):
    keep = hits["event"] == event
    return {c: v[keep] for c, v in hits.items()}


# ── units ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Units:
    """Physical -> kinetic/TDGL units for one film (a kinetic.materials.KineticMaterial) on one kinetic mesh."""
    mat: KineticMaterial
    energy_unit: float           # km.energy_unit: kinetic per 2T energy unit (spatial.build_mesh)

    @classmethod
    def of(cls, mat: KineticMaterial, km: SP.KineticMesh):
        return cls(mat, float(km.energy_unit))

    @property
    def kTc_meV(self):
        return KB * self.mat.T_c / EV * 1e3

    def omega(self, E_meV):
        """Phonon energy in k_B T_c."""
        return np.asarray(E_meV, float) / self.kTc_meV

    def energy(self, E_meV):
        """Energy content in kinetic units x xi^2 (what spatial.energies returns)."""
        return np.asarray(E_meV, float) * 1e-3 / self.mat.energy_unit_eV * self.energy_unit

    def time(self, t_ns):
        """TDGL tau_0."""
        return np.asarray(t_ns, float) * 1e3 / self.mat.tau0_ps

    def length(self, x_nm):
        """xi."""
        return np.asarray(x_nm, float) / self.mat.xi_nm


# ── injecting phonons ───────────────────────────────────────────────────────

def _split_bins(g: Z.Grid, Om):
    """Phonon energy Om -> the two neighbouring grid bins and the number per unit energy put in each, so that
    both the phonon NUMBER (E / Om) and the ENERGY land exactly (linear split between Om_k and Om_k+1)."""
    Om = np.atleast_1d(np.asarray(Om, float))
    dE = g.dE
    K = g.Om.shape[0]
    if np.any(Om > float(g.Om[-1])) or np.any(Om < float(g.Om[0])):
        raise ValueError(f"phonon energy outside the grid [{float(g.Om[0]):.3g}, {float(g.Om[-1]):.3g}] k_B T_c: "
                         "raise E_max (phonons reach 2 E_max) or lower dE")
    k = np.minimum(np.floor(Om / dE).astype(int) - 1, K - 2)    # Om_k = (k + 1) dE <= Om
    a = (Om - (k + 1) * dE) / dE                                 # fraction of the number in bin k + 1
    return k, (1.0 - a) / Om, a / Om                             # numbers per unit energy in k, k + 1


def inject_phonons_0d(g: Z.Grid, s: Z.KineticState, Om, energy):
    """0D: add phonons of energy Om (k_B T_c) carrying `energy` (units N_0 (k_B T_c)^2) to a uniform film."""
    k, nk, nk1 = _split_bins(g, Om)
    e = np.broadcast_to(np.asarray(energy, float), k.shape)
    wp = np.asarray(g.beta * g.Om**2 * g.dE)
    dn = np.zeros(g.Om.shape[0])
    np.add.at(dn, k, e * nk / wp[k])
    np.add.at(dn, k + 1, e * nk1 / wp[k + 1])
    return s._replace(n=s.n + jnp.asarray(dn))


def inject_phonons(km: SP.KineticMesh, state: SP.SpatialState, sites, Om, energy, xy, radius):
    """Spatial: add each hit (phonon energy Om_k in k_B T_c, energy content energy_k in kinetic units x xi^2, at
    xy_k in xi) to the phonons of the film, spread with a mesh-normalized Gaussian of std `radius` (xi), so the
    added phonon energy equals sum(energy) exactly on any mesh (as tdgl.thermal.deposits.deposits_to_load)."""
    g = km.g
    sites = np.asarray(sites, float)
    areas = np.asarray(km.areas)
    c_ph = np.asarray(km.c_ph)
    wp = np.asarray(g.beta * g.Om**2 * g.dE)
    k, nk, nk1 = _split_bins(g, Om)
    xy = np.asarray(xy, float).reshape(-1, 2)
    energy = np.atleast_1d(np.asarray(energy, float))
    r2 = ((sites[None, :, :] - xy[:, None, :]) ** 2).sum(-1)
    w = np.exp(-(r2 - r2.min(axis=1, keepdims=True)) / (2 * radius**2))   # shifted: no underflow below the mesh
    w /= (w * areas).sum(axis=1, keepdims=True)                             # sum_i a_i w_i = 1
    dn = np.zeros(np.asarray(state.n).shape)
    for h in range(len(energy)):
        per_site = energy[h] * w[h] / c_ph                                  # energy per area, per phonon capacity
        dn[:, k[h]] += per_site * nk[h] / wp[k[h]]
        dn[:, k[h] + 1] += per_site * nk1[h] / wp[k[h] + 1]
    return state._replace(n=state.n + jnp.asarray(dn))


def hits_to_schedule(hits, units: Units, t0, seg_T, n_seg, origin_nm=(0.0, 0.0)):
    """Group the hits of one event into the coupled run's segments [t0 + j seg_T, t0 + (j+1) seg_T) (TDGL tau_0).
    Returns {segment j: (Om, energy, xy)} in kinetic units; hits outside the window are dropped (run the record in
    windows, or start t0 at the first arrival)."""
    t = units.time(hits["t_ns"])
    j = np.floor((t - t0) / seg_T).astype(int)
    xy = np.c_[units.length(hits["x_nm"] - origin_nm[0]), units.length(hits["y_nm"] - origin_nm[1])]
    Om, E = units.omega(hits["E_meV"]), units.energy(hits["E_meV"])
    out = {}
    for seg in np.unique(j[(j >= 0) & (j < n_seg)]):
        m = j == seg
        out[int(seg)] = (Om[m], E[m], xy[m])
    return out


# ── the coupled run ─────────────────────────────────────────────────────────

def run_event(psi, mu, mu_boundary, jax_ops, km: SP.KineticMesh, state: SP.SpatialState, sites, schedule, *,
              radius, gamma, u, dt, seg_steps, n_seg, callback=None, **kw):
    """kinetic.coupled.run_coupled with G4CMP phonon hits: before segment j the hits of schedule[j]
    (hits_to_schedule) are added to the film phonons. One run_coupled segment per call, so everything
    run_coupled supports (circuit, Joule heating, modified TDGL, ...) passes through **kw unchanged.
    With a circuit (kw circuit=...), its current fraction s is carried across segments and returned fifth.
    Returns (psi, mu, state, t[, s])."""
    from kinetic.coupled import run_coupled
    t = float(kw.pop("t0", 0.0))
    for j in range(n_seg):
        if j in schedule:
            Om, E, xy = schedule[j]
            state = inject_phonons(km, state, sites, Om, E, xy, radius)
        out = run_coupled(psi, mu, mu_boundary, jax_ops, km, state, gamma=gamma, u=u, dt=dt, seg_steps=seg_steps,
                          n_seg=1, t0=t, callback=callback, **kw)
        psi, mu, state, t = out[:4]
        if kw.get("circuit") is not None:
            kw["s0"] = out[4]
    return (psi, mu, state, t) if kw.get("circuit") is None else (psi, mu, state, t, kw["s0"])
