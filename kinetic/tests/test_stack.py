"""Layered stacks (kinetic/stack.py) and the two-sided escape (substrate below + cover above, with a track)."""

import numpy as np
import jax.numpy as jnp

from kinetic import materials as M
from kinetic import spatial as S
from kinetic import stack as ST
from kinetic.tests.test_spatial3d import COARSE, film_and_substrate


def test_stack_hand_values():
    """Per-layer arrays in film units: thicknesses add up, C and kappa are the layer values over the film's,
    and the track energy LET x thickness is the per-layer LET summed over its sub-layers."""
    from tdgl.thermal import particles as P
    w = ST.film_at(M.WSI, 3.0)
    assert abs(w.tau_esc_ps - 400.0 * 3.0 / 3.4) < 1e-12 and w.d_nm == 3.0
    s = ST.build_stack(w, ST.PIXEL_BELOW)
    assert abs(np.sum(s["dz"]) * w.xi_nm - (240.0 + 2000.0)) < 1e-6
    sio2 = s["name"] == "SiO2"
    assert abs(np.sum(s["dz"][sio2]) * w.xi_nm - 240.0) < 1e-6
    c_f = w.c_film(w.T_b)
    assert np.allclose(s["C"][sio2], M.SIO2_GLASS.c(w.T_b) / c_f, rtol=1e-12)
    assert np.allclose(s["C"][~sio2], ST.SI_CRYSTAL.c(w.T_b) / c_f, rtol=1e-12)
    e_sio2 = np.sum((s["let"] * s["dz"])[sio2]) * w.energy_unit_eV          # eV
    hand = P.let_eV_per_nm(120e3, P.SIO2, t_cut_MeV=0.05) * 240.0
    assert abs(e_sio2 / hand - 1) < 1e-9
    # h_K gives back the requested share of the escape rate exactly
    hK = ST.h_K_for(w, s, 0.5)
    g = 1.0 / (1.0 / hK + s["dz"][0] / (2 * s["kappa"][0]))
    assert abs(g / (0.5 * (w.c_ph(w.T_b) / c_f) / (w.tau_esc_ps / w.tau0_ps)) - 1) < 1e-12


def test_two_sided_escape_conserves_energy_and_splits_symmetrically():
    """Film phonons escaping into a substrate and a cover at once, plus a track deposit in both: film +
    both stacks + what left through the cold plates = initial + deposits (exact split, to ~1e-10). With the two
    stacks identical (no track), the two receive the same energy."""
    from tdgl.thermal.substrate import TrackSegments, bottom_power, excess_energy
    sites, m, sub = film_and_substrate()
    from kinetic import zerod as Z
    cov = sub._replace()
    step = S.make_stepper(m, contacts=False, collisions=False, diffusion=False, substrate=sub, cover=cov)

    def hot(s):                       # film phonons at 0.8 T_c (collisions off: the phonons hold the excess)
        return s._replace(n=jnp.tile(Z.bose(m.g.Om, 0.8), (m.areas.shape[0], 1)))
    s = hot(S.with_substrate(m, S.equilibrium(m), sub, cov))
    for _ in range(30):
        s = step(s, 0.1)
    Es = float(S.substrate_energy(m, s, sub))
    Ec = float(m.energy_unit * excess_energy(s.theta_c, cov.prism, cov.params))
    assert Es > 0 and abs(Ec / Es - 1) < 1e-10                       # identical stacks: identical shares

    # energy budget with tracks (a short track in each stack)
    tr = TrackSegments(jnp.asarray([[0.0, 0.0]]), jnp.asarray([1], dtype=jnp.int32), jnp.asarray([2.0]),
                       jnp.asarray([0.15]))
    sub_t, cov_t = sub._replace(track=tr), cov._replace(track=tr)
    step = S.make_stepper(m, contacts=False, collisions=False, diffusion=False, substrate=sub_t, cover=cov_t)
    s = hot(S.with_substrate(m, S.equilibrium(m), sub_t, cov_t))

    def total(s):
        return float(sum(S.energies(m, s)) + m.energy_unit * (excess_energy(s.theta_s, sub.prism, sub.params)
                                                              + excess_energy(s.theta_c, cov.prism, cov.params)))
    E0 = total(s)
    dt, out = 0.1, 0.0
    for _ in range(200):                                              # 20 tau_0: the tracks have released
        s = step(s, dt)
        out += dt * float(m.energy_unit * (jnp.sum(bottom_power(s.theta_s, sub.prism, sub.params))
                                           + jnp.sum(bottom_power(s.theta_c, cov.prism, cov.params))))
    from tdgl.thermal.substrate import _released
    released = 2 * 2.0 * float(_released(s.t, 0.15, sub.cloud[3])) * m.energy_unit
    assert released > 0
    assert abs((total(s) + out - E0) / released - 1) < 1e-8
