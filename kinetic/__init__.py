"""
kinetic — optional energy-resolved (kinetic) model of a superconducting film
=============================================================================
Separate from tdgl/ (KINETIC_ROADMAP.md). spatial.py (K3): the same on the TDGL
mesh (quasiparticles on the wire, phonons everywhere, diffusion, escape, Joule);
coupled.py (K4): a segment loop driving the unmodified TDGL scan through its
epsilon input. Phase K1 (zerod.py): a uniform film (0D) with
the quasiparticle distribution f(E), the phonon distribution n(Omega), the
Chang-Scalapino / Kaplan electron-phonon collision integrals, phonon escape
and the self-consistent BCS gap. `epsilon_effective` / `theta_effective`
translate a distribution into the epsilon (or the theta) that the existing
TDGL thermal interface takes, so a later coupling needs no change in tdgl/.
"""

from .zerod import (  # noqa: F401
    DELTA0,
    Grid,
    KineticParams,
    KineticState,
    bcs_gap,
    bose,
    diagnostics,
    ee_relax,
    fermi,
    epsilon_effective,
    equilibrium,
    evolve,
    gap_from_f,
    gap_of,
    inject,
    make_grid,
    recombination_rate,
    rhs,
    theta_effective,
)
