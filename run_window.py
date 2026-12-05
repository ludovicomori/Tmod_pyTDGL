"""
run_window.py - pause/resume driver: G4CMP injections.parquet -> kinetic film model <-> pyTDGL, one strip window
===============================================================================================================
Same physics loop as run_event.py / g4cmp_bridge.run_event (kinetic.coupled.run_coupled, one segment per call),
but written so that a long window can be run in chunks of limited wall time:

    python run_window.py --parquet <run>/injections.parquet --strip 120 --x0-nm 0 --t-end-ps 10 --outdir OUT
    # ... exits 0 with "paused at t = ..." when the wall budget is nearly used; run the SAME command again to
    # continue (only --t-end-ps, --wall-budget-min, --ckpt-every-seg may change between chunks).

Pipeline
  1. hits    rows of `--strip` inside the window (width x length around the strip centre / --x0-nm) with
             t_ps >= --t-start-ps (all later times are kept, so --t-end-ps can be raised on a restart).
             Strip frame (the bridge's, g4cmp_bridge docstring / run_event.py:291-295): x' across the strip in
             [0, W], y' along the current in [0, L], source terminal at y' = L, drain at y' = 0:
                 x' = (y_local_nm - across_c) + W/2      (default W = 1500, across_c = 0: x' = y_local + 750)
                 y' = (x_nm - x0) + L/2
             i.e. global +y -> x', global +x -> y'. This mirrors handedness (a reflection of the global frame);
             only scalar fields are compared, and the bias direction is a free choice, so it has no effect on them.
             Energy E = E_eV * weight (all weights must be 1, see --allow-weights).
             R1 split (validated in a 0D test; script not in the repo): E > E_c ->
             N = ceil(E / E_c) phonons of E / N at the same t, x, y. Injected as ONE bridge hit with phonon energy
             Om = E / N and energy content E (g4cmp_bridge.inject_phonons is linear in the energy content, so this
             is exactly N identical phonons). N is kept in hits.csv.
             Grid: dE = --dE, E_max = dE * ceil((max(top, 30) + 5) / dE), top = largest split quantum / k_B T_c
             (drive.py: run(); NOT run_event.py:106's max(10, 0.55 E_hit) rule).
  2. units   TDGL lengths in xi, time in the TDGL tau_0 (mat.tau0_ps), energy content via g4cmp_bridge.Units.
             The Kaplan tau_0 of the collision integrals is PINNED to --tau0-ps (km.time_scale =
             tau0_TDGL / tau0_Kaplan), never re-calibrated from the grid (spatial.build_mesh does that).
  3. fresh   mesh + device + kinetic mesh, TDGL settle with the bias (as run_event.py:333-335, no hits), checkpoint
             at segment 0, then the coupled loop.
     resume  if OUTDIR/checkpoint.npz exists: rebuild the static setup (mesh hash checked), load the checkpoint,
             no settle, continue at the stored segment index.
  4. loop    segment j covers proton time [t_start + j T, t_start + (j+1) T), T = seg_steps * dt * tau_0; the hits
             of segment j (absolute index, from the prepared table) are added before it (as g4cmp_bridge.run_event),
             then run_coupled(n_seg=1). The kinetic stepper is built once and passed in (same function as the one
             run_coupled builds by default; built once to avoid re-tracing every segment).
     Carried between segments (checked in kinetic/coupled.py:666-721, jax_solver.py:996-1008 and
     spatial.make_stepper): psi, mu, SpatialState(f, n, t, theta_s, theta_c), the coupled time t. Without a
     circuit, charge mode or thermal coupling nothing else is carried: s/V/phi are re-initialised per call and
     unused here, the Poisson CG warm start is the carried mu, the diffusion CG warm start is the carried f/n.
  5. outputs (OUTDIR)
     checkpoint.npz   psi, mu, f, n, state_t, t (TDGL tau_0), seg (next segment index), E_inj_eV (cumulative),
                      config hash, mesh hash, n_devices          (written to checkpoint.npz.tmp, then renamed)
     timeseries.csv   one row per segment; rows past the checkpoint are dropped on resume (no duplicates)
     snaps/seg_XXXXX.npz  |psi|^2 and the kinetic gap per site after each segment (--snap-every)
     mesh.npz         sites (xi), triangles, xi_nm, inner mask
     hits.csv         the prepared hit table (strip frame, split, units, segment index)
     run_args.txt     args + git revisions + parquet path on first start; one line per restart
     config.json      physics configuration; a resume refuses to continue if it differs
     summary.json     vodolazov only, at the end of the run (see "summary.json" below)
  Exit codes: 0 = paused or done (message on stdout), 1 = error.

Bias current: --ib-frac F (required, > 0): I_b = F x I_dep, the model's OWN uniform depairing current at the
bath. I_ref = K0 W / (3 sqrt 3) (run_event.py:266,298); the terminal current enters as J = 4 I / (K0 W)
(tdgl/solver/solver.py:251), so the uniform GL depairing density 2 / (3 sqrt 3) is I = 0.5 I_ref. kinetic (pyTDGL,
eps = 1 at the bath): I_dep = 0.5 I_ref; vodolazov: I_dep = 0.5 I_ref x depairing_ratio(t_b). The startup printout
gives I_b and I_dep in physical uA (device current x 1000 / xi_nm, the device being built in xi units labelled um;
vodolazov also x physical_current_factor() = 1 / n_s(0), its J_0-unit currents belonging to n_s(T=0) = 0.3754,
kinetic/vodolazov.py:149-163) and I_b / I_dep. Runs made before this change used --bias (I_b / I_ref) or --ib-ua
(physical uA, no n_s factor): see the git history, commit 35f38a1 (the old vodolazov "9 uA" = --ib-frac 0.883).
With no hits the modified TDGL at --ib-frac 1.0 slowly collapses and at 0.9 settles (checked 2026-11-12 with the old
--bias 0.5 / 0.45).

--model vodolazov  (default --model kinetic: everything above; its config.json/hash do not contain the
-----------------   options below)
  Vodolazov's two-temperature heat model (kinetic/vodolazov_heat.py) driving his modified TDGL
  (kinetic/vodolazov.py), through kinetic.coupled.run_coupled(stepper=<2T stepper>, tdgl="modified"), one segment
  per call, same window, frame, hit selection, mesh, segment length, settle time, checkpoint/resume logic.
  No energy grid, so no R1 split (--ec-mev is ignored) and raw hit energies are used.
  Parameters (wsi47 -> what the 2T + modified TDGL use; all via kinetic.materials.WSI47 -> spatial.build_mesh):
    T_c 1.85 K, T_b 0.8 K -> t_b = 0.432       measured T_c (Wang 2025); T_b operating point
    xi 9.70 nm, lambda 1446 nm, d 4.7 nm        dirty limit from rho (R_sq room T, Wang) and D 0.58 cm^2/s (BORROWED
                                                from the 3.4 nm WSi, Sidorova); lambda sets the J_0 / bias scale
    time unit: pyTDGL tau_0 = mu_0 sigma lambda^2 = 0.745 ps, u = 5.79 (kinetic/vodolazov.py:27: Vodolazov's own
                                                prefactor would give another absolute time unit - model choice)
    gamma                                       unused (modified TDGL is pyTDGL's scheme at gamma = 0)
    D_e 58 nm^2/ps -> 0.4595 xi^2/tau_0         electron heat conduction k_s = D_e (pi^2 T_e/6) f_s; D BORROWED
    D_ph = --d-ph-nm2-ps (default 0)            nominal 0: Vodolazov 2017 neglects in-plane phonon diffusion (p.10;
                                                RISQTutorial docs/nominal_setup.md). Overrides the material's D_ph
                                                (wsi47: 1 nm^2/ps = 0.0079 xi^2/tau_0, a PLACEHOLDER) in the 2T
                                                stepper only (km.D_ph; the material, Joule eta, units are untouched).
                                                Runs before 2026-12-03 used 1 nm^2/ps.
    C_ph/C_e: r_c = 0.864 at T_c -> 0.162 at T_b  Sidorova fit carried to this film (MAT WSI47); sets the Debye weight
    N_0 3.05e22 /(eV cm^3)                      Einstein relation 1/(e^2 rho D) with this film's rho (MAT WSI47, since
                                                2026-11-29; runs before that used 5.3e22); enters the eV conversion
                                                (energy unit c T_b xi^2 d) and Joule eta
    Kaplan tau_0 = --tau0-ps (default 38740 ps for wsi47) -> exchange 12 zeta(5) (T_e^5 - T_ph^5) per Kaplan
                                                tau_0, i.e. a NORMAL-state tau_eph(T_c) = C_e/G(T_c) =
                                                pi^2 tau_0 / (360 zeta(5)) = 1024 ps, the material's nominal
                                                (Sidorova's 165 ps at 3.4 K scaled (3.4/1.85)^3; Sidorova's own
                                                conversion tau_0 = 37.82 C_e/G(T_c); nominal_setup.md, range
                                                32870-44610 ps). Runs before 2026-12-03 used the kinetic path's
                                                pinned 11805 ps (C_e/G(T_c) = 312 ps, a kinetic-grid calibration,
                                                not a literature value): pass --tau0-ps 11805.051 to reproduce them.
    tau_esc 100 ps                              wsi47 nominal (range 2-400 ps): GUESS
    Joule eta 69.6 (40.1 with the old N_0), keepout 6 xi (contacts T_e = T_b), --radius 0.5 xi     same as the kinetic path
    E_s(T, Delta), f_s(T, Delta), Delta = 3.0624 |psi| k_B T_c, |psi|_eq(t_b) = 0.5538      BCS formulas, no input
  --ib-frac: I_dep = 0.5 I_ref x depairing_ratio(t_b) = 0.5 x 0.2907 I_ref (kinetic.vodolazov.depairing_ratio);
    physical uA include the 1 / n_s(0) factor (see "Bias current" above).
  settle: --settle-ps of the modified TDGL at T_e = T_b everywhere with the bias, psi starting at |psi|_eq(t_b);
    then the 2T state is the bath equilibrium at the gap TDGL has (VH.equilibrium).
  --deposit phonon: each hit's full energy goes into the film-phonon energy u_ph (no (1 - chi): the 2T model has its
    own escape tau_esc and e-ph exchange). The 2T stepper's own load q only feeds electrons on wire sites
    (vodolazov_heat.py:159), so the driver adds the deposit to state.u_ph directly before the segment and recomputes
    T_ph (the stepper recomputes T_ph from u_ph anyway).
  --deposit electron: e_frac (default 1, i.e. no (1 - chi), an upper bound) of each hit's energy goes into the wire
    electrons' u_e before the segment, T_e re-solved at the current gap (VH._invert_Te), so TDGL sees it in the
    same segment, as the kinetic path's injection.
  --deposit equilibrated: Vodolazov's own start (PR Applied 7, 034014, Sec. V: T_e = T_ph after the fast e-ph
    sharing). Same q per site; on each wire site the common T with [u_e(T, delta) - u_e] + [u_ph(T) - u_ph] = q
    (delta = state.delta, as the electron path), by bisection (equilibrate_deposit), then T_e = T_ph = T there. This
    conserves energy exactly even when T_e != T_ph before the deposit (the old partition is simply replaced).
    Oxide sites (no electrons): all into u_ph, as phonon. E_dep counts both parts.
  All three: mesh-normalized Gaussian, std --radius, shifted by the nearest site (g4cmp_bridge.inject_phonons): the
    film receives exactly the hit energy on any mesh.
  Carried between segments (kinetic/coupled.py:89-143, vodolazov.py, vodolazov_heat.py:110-190): psi, mu, the
    V2TState (T_e, u_e, T_ph, u_ph, t, delta: T_e is also the Newton start, delta the gap of the last step) and the
    coupled time; nothing else (VodolazovOps and the jitted scans are rebuilt / static; no circuit, no charge).
    checkpoint.npz holds all of these plus the cumulative energies. Device count is irrelevant here (no pmap).
  Time series: the kinetic columns (gap_min = the equilibrium gap at T_e over the bath's, psi2_min = |psi|^2 /
    |psi|_eq(t_b)^2, Uqp_ex_eV = electron energy u_e (incl. condensation term) above the start, Uph_ex_eV = phonons)
    + Te/Tph max/min (K), cumulative E_dep (into the film), E_joule (exact, as run_coupled applies it), E_esc
    (trapezoid estimate per segment), resid = E_dep + E_joule - dU - E_esc (contact losses + estimate error),
    substeps of the 2T stepper (cap 4000: a warning is printed), belt_frac (click criterion below). snaps/ also
    hold T_e and T_ph.

Click criterion (vodolazov only; evaluated after every segment)
  The "normal belt": the interior (y' more than 12 xi from either contact, wire sites) is cut into bands of 2 xi
  along the current (y'); in each band, the area-weighted fraction of the strip width where |psi|^2 < 10 % of
  psi2_ref, psi2_ref = median interior |psi|^2 of the settled, pre-hit state (stored in the checkpoint). belt_frac
  = max over bands. Click = belt_frac >= 0.95; t_click = the end time (proton time) of the first segment where it
  holds. Same definition as plot_window_runs.normal_width_series (band 2 xi, contact exclusion 12 xi, 10 %, 0.95),
  except that its reference is the first snapshot (after segment 0) instead of the settled state.
Early stop: --stop-after-click-ps S (default 20; 0 = never stop early) ends the run at the first segment end
  >= t_click + S, status "done (click)". If belt_frac drops below 0.90 again before that (belt_lost; hysteresis, a click needs 0.95), the run is
  NOT stopped early and continues to t_end. Re-running a finished command does nothing (the stop is re-checked
  from the checkpoint before any segment). S may change between chunks (not part of the config).
--settle-cache DIR (vodolazov only): the bias-only settle (VZ.run, hits / 2T model / window position not involved)
  is read from DIR/settle_<key>.npz if present, else computed and written there (tmp + rename: racing jobs write
  identical files). key = sha1 of settle_key_fields(): the operator arrays, psi/mu start and boundary bias actually
  passed to VZ.run (i.e. mesh, device in xi units, I_b), t_b, u, dt, n_settle (settle_ps / TDGL tau_0), backend,
  sha1 of kinetic/vodolazov.py and tdgl/solver/jax_solver.py, jax/klujax versions, plus readable copies (width,
  length, mesh, ib_frac, material xi/lambda/d/T_c/T_b). The file stores psi, mu, the |psi| history, the key fields
  and a content sha1; a mismatch is reported and the settle recomputed (and the file replaced). The 2T bath state,
  energies and psi2_ref are always rebuilt from the loaded psi, so a cached run is bitwise the in-process one. Where
  the settle came from (and the key) is in config.json["settle"] and run_args.txt; neither the option nor that
  entry enters cfg_hash or the resume comparison.
--light: snap_every = 0 (no snaps/), and (vodolazov) no hits.csv / mesh.npz; kept: timeseries.csv, summary.json,
  config.json, run_args.txt, checkpoint.npz (~1 MB, needed for resume). For the kinetic path only snaps/ is dropped.
summary.json (vodolazov; written when the run ends, not on a pause): click, t_click_ps, t_stop_ps, reason ("click"
  = early stop / "t_end"), belt_lost, belt_max, belt_min_after_click, E_inj_eV (injected up to t_stop), E_dep_eV,
  E_window_eV (all hits in [t_start, t_end)), Te_max_K (max over the run), ib_frac, I_b/I_dep in uA, cfg_hash,
  git rev + dirty flag, sha1 of run_window.py and kinetic/materials.py, material fingerprint, segments, wall time
  (all chunks) and mean wall per segment.
Provenance
  config.json / cfg_hash (vodolazov) include "material": the numerical parameters actually used (T_c, T_b, d,
  rho/sigma, D_e, effective D_ph, N_0 / gamma_S, r_c, tau_eph(T_c) = C_e/G, p, tau_esc, density, Joule eta, xi,
  lambda, TDGL tau_0, energy unit), rounded to 6 significant digits. A preset edited in kinetic/materials.py thus
  changes the hash, and a resume with a different material (or --d-ph-nm2-ps) is refused.
  run_args.txt records, at the start and at each restart, the git revision and dirty flag of Tmod_pyTDGL and the
  sha1 of run_window.py and kinetic/materials.py (the dirty flag ignores untracked files, so the sha1s are what
  pins the code). The kinetic path's config is unchanged (no fingerprint).
"""

import argparse
import csv
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TAU0_KAPLAN_WSI47_DE05 = 11805.051   # ps; repo calibration (spatial.build_mesh) for wsi47 at dE 0.5 (0D test)
TAU0_VODO_WSI47 = 38740.0            # ps; vodolazov nominal: C_e/G(T_c) = 1024 ps (Sidorova, nominal_setup.md)
TAU_EE_WSI47_PS = 32.0               # 17.4 ps * 3.4 / 1.85: WSI's tau_ee at the same physical energy (0D test)
RESUMABLE = ("t_end_ps", "wall_budget_min", "ckpt_every_seg", "snap_every", "outdir", "stop_after_click_ps",
             "light", "settle_cache")                                                   # may change on resume
VODO_ONLY = ("model", "deposit", "e_frac", "vh_no_escape", "vh_no_contacts", "d_ph_nm2_ps")  # not in the kinetic cfg
# click criterion (same numbers as plot_window_runs.normal_width_series)
BELT_BAND_XI = 2.0                   # band height along the current, xi
BELT_CONTACT_XI = 12.0               # bands start this far from either contact, xi
BELT_THRESH = 0.1                    # normal: |psi|^2 < BELT_THRESH x psi2_ref
CLICK_BELT = 0.95                    # click: belt fraction >= this
LOST_BELT = 0.90                     # after a click, the belt counts as lost only below this (hysteresis)
TS_COLS = ("seg", "t_ps", "t_rel_ps", "n_hits", "E_seg_eV", "E_inj_eV", "frac", "gap_min", "gap_min_x_nm",
           "gap_min_y_nm", "psi2_min", "Uqp_ex_eV", "Uph_ex_eV", "wall_s")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, help="<run>/injections.parquet (RISQTutorial wire_field.py)")
    ap.add_argument("--strip", type=int, required=True)
    ap.add_argument("--x0-nm", type=float, required=True, help="window centre along the strip (global x), nm")
    ap.add_argument("--length-nm", type=float, default=1000.0, help="window length along the strip, nm")
    ap.add_argument("--width-nm", type=float, default=1000.0, help="window width across (default: the full 1 um strip of the 4.7 nm device)")
    ap.add_argument("--across-c-nm", type=float, default=0.0,
                    help="window centre across, in y_local (only for windows narrower than the strip, e.g. tests)")
    ap.add_argument("--t-start-ps", type=float, default=0.0, help="window start (proton time), ps")
    ap.add_argument("--t-end-ps", type=float, required=True, help="target end (proton time), ps; may be raised later")
    ap.add_argument("--material", default="wsi47")
    ap.add_argument("--mesh", type=float, default=2.0, help="TDGL mesh edge, xi")
    ap.add_argument("--ec-mev", type=float, default=10.0, help="R1 split threshold E_c, meV (0 = no split)")
    ap.add_argument("--tau0-ps", type=float, default=None,
                    help=f"pinned Kaplan tau_0, ps (wsi47 defaults: kinetic {TAU0_KAPLAN_WSI47_DE05} at dE 0.5, a "
                         f"kinetic calibration; vodolazov {TAU0_VODO_WSI47}, i.e. C_e/G(T_c) = 1024 ps)")
    ap.add_argument("--dE", type=float, default=0.5, help="kinetic energy bin, k_B T_c")
    ap.add_argument("--ib-frac", type=float, required=True,
                    help="I_b as a fraction of the model's own uniform depairing current at the bath (1 = 100 %%; "
                         "> 0; see doc)")
    ap.add_argument("--ee", action="store_true",
                    help="e-e scattering on: the preset's tau_ee (wsi47 has none: 32 ps, the 0D test's value)")
    ap.add_argument("--settle-ps", type=float, default=20.0, help="TDGL time with the bias before t_start, ps")
    ap.add_argument("--dt", type=float, default=2e-3, help="TDGL step, tau_0")
    ap.add_argument("--seg-steps", type=int, default=250)
    ap.add_argument("--gamma", type=float, default=10.0)
    ap.add_argument("--keepout", type=float, default=6.0, help="as run_event.py, xi")
    ap.add_argument("--radius", type=float, default=0.5, help="Gaussian spread of each hit, xi (as run_event.py)")
    ap.add_argument("--no-joule", action="store_true")
    ap.add_argument("--allow-weights", action="store_true", help="fold weight != 1 into E (inexact) instead of error")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--wall-budget-min", type=float, default=110.0)
    ap.add_argument("--ckpt-every-seg", type=int, default=5)
    ap.add_argument("--snap-every", type=int, default=1, help="write snaps/ every N segments (0 = never)")
    ap.add_argument("--light", action="store_true",
                    help="campaign output: no snaps/ (snap_every = 0); vodolazov also no hits.csv / mesh.npz")
    ap.add_argument("--stop-after-click-ps", type=float, default=20.0,
                    help="vodolazov: end the run this long after t_click (belt_frac >= 0.95), status 'done (click)'; "
                         "0 = never stop early")
    # ── --model vodolazov (see the "--model vodolazov" section of the docstring) ──
    ap.add_argument("--model", choices=("kinetic", "vodolazov"), default="kinetic",
                    help="kinetic (default): kinetic film model + pyTDGL; vodolazov: Vodolazov 2T heat + modified TDGL")
    ap.add_argument("--deposit", choices=("phonon", "electron", "equilibrated"), default=None,
                    help="vodolazov only (required there): hit energy into the film phonons (u_ph), electrons (u_e), "
                         "or split so that T_e = T_ph on the wire (equilibrated; oxide sites: phonons)")
    ap.add_argument("--e-frac", type=float, default=1.0,
                    help="vodolazov --deposit electron only: fraction of each hit's energy put into the electrons")
    ap.add_argument("--vh-no-escape", action="store_true", help="vodolazov, tests only: phonon escape off")
    ap.add_argument("--vh-no-contacts", action="store_true", help="vodolazov, tests only: contact T_e = T_b rule off")
    ap.add_argument("--d-ph-nm2-ps", type=float, default=None,
                    help="vodolazov only: in-plane film phonon diffusivity D_ph, nm^2/ps, replacing the material's in "
                         "the 2T stepper (default 0: Vodolazov neglects it)")
    ap.add_argument("--settle-cache", default=None, metavar="DIR",
                    help="vodolazov only: reuse / store the bias-only settle as DIR/settle_<key>.npz (see doc)")
    a = ap.parse_args(argv)
    if not a.ib_frac > 0:
        ap.error(f"--ib-frac must be > 0 (got {a.ib_frac})")
    if a.d_ph_nm2_ps is not None and not a.d_ph_nm2_ps >= 0:
        ap.error(f"--d-ph-nm2-ps must be >= 0 (got {a.d_ph_nm2_ps})")
    if not a.stop_after_click_ps >= 0:
        ap.error(f"--stop-after-click-ps must be >= 0 (got {a.stop_after_click_ps})")
    if a.light:
        a.snap_every = 0
    return a


def git_info(path):
    """(HEAD revision, dirty) of the repository at `path`; dirty ignores untracked files. (str(error), None) if git
    fails. safe.directory=*: inside a container (or on another site) the repo may be owned by another uid, and git
    then refuses with "dubious ownership" and prints nothing on stdout."""
    git = ["git", "-c", "safe.directory=*", "-C", str(path)]
    try:
        r = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        rev = r.stdout.strip()
        if r.returncode != 0 or not rev:
            return f"unknown ({r.stderr.strip().splitlines()[-1] if r.stderr.strip() else f'rc {r.returncode}'})", None
        dirty = subprocess.run(git + ["status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        return rev, bool(dirty)
    except Exception as e:                                               # noqa: BLE001
        return f"unknown ({e})", None


def git_rev(path):
    rev, dirty = git_info(path)
    return rev + ("-dirty" if dirty else "")


def sha1_file(path):
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()
    except OSError as e:
        return f"unreadable ({e})"


def code_provenance():
    """git revision / dirty flag of Tmod_pyTDGL and the sha1 of the two files that define a run's physics inputs."""
    rev, dirty = git_info(HERE)
    return dict(git_rev=rev, git_dirty=dirty, sha1_run_window=sha1_file(HERE / "run_window.py"),
                sha1_materials=sha1_file(HERE / "kinetic" / "materials.py"))


def provenance_line(p):
    return (f"Tmod_pyTDGL {HERE}: git {p['git_rev']} dirty {p['git_dirty']}; sha1 run_window.py "
            f"{p['sha1_run_window']}, kinetic/materials.py {p['sha1_materials']}")


def material_fingerprint(mat, eta, D_ph_nm2_ps, sig=6):
    """The numerical material parameters a vodolazov run actually uses (D_ph: the effective, overridden value; eta:
    the Joule factor applied, 0 with --no-joule), rounded to `sig` significant digits (goes into the config hash)."""
    from kinetic.materials import KB, EV

    def r(x):
        return None if x is None else float(f"{float(x):.{sig}g}")
    N0 = mat.gamma_S / (np.pi**2 / 3 * KB**2) * EV / 1e6                # states / (eV cm^3)
    return dict(name=mat.name, T_c_K=r(mat.T_c), T_b_K=r(mat.T_b), d_nm=r(mat.d_nm),
                rho_uOhm_cm=r(1e8 / mat.sigma), D_e_nm2_ps=r(mat.D_e), D_ph_nm2_ps=r(D_ph_nm2_ps),
                N0_per_eV_cm3=r(N0), gamma_S_J_m3K2=r(mat.gamma_S), r_c=r(mat.r_c),
                tau_eph_Tc_ps=r(mat.tau_eph_at(mat.T_c)), p_eph=r(mat.p_eph), tau_esc_ps=r(mat.tau_esc_ps),
                density_g_cm3=r(mat.density_g_cm3), joule_eta=r(eta), xi_nm=r(mat.xi_nm),
                lambda_nm=r(mat.lambda_nm), tau0_tdgl_ps=r(mat.tau0_ps), energy_unit_eV=r(mat.energy_unit_eV))


def belt_setup(sites, areas, sel=None, band_xi=BELT_BAND_XI, contact_excl_xi=BELT_CONTACT_XI):
    """Static part of the click criterion (plot_window_runs.normal_width_series' banding): sites (N, 2) in xi
    (y = sites[:, 1] along the current), areas (N,), sel (N,) bool (e.g. wire sites; default all)."""
    y = sites[:, 1]
    ymax = y.max()
    interior = (y > contact_excl_xi) & (y < ymax - contact_excl_xi)
    if sel is not None:
        interior &= sel
    edges = np.arange(contact_excl_xi, ymax - contact_excl_xi + 1e-9, band_xi)
    band = np.digitize(y, edges) - 1
    nb = len(edges) - 1
    ok = interior & (band >= 0) & (band < nb)
    b, a = band[ok], areas[ok]
    return dict(ok=ok, b=b, a=a, nb=nb, a_band=np.bincount(b, a, minlength=nb), edges=edges)


def belt_ref(bs, psi2):
    """psi2_ref: the median interior |psi|^2 of a superconducting (pre-hit) state."""
    return float(np.median(psi2[bs["ok"]]))


def belt_fraction(bs, psi2, psi2_ref, thresh=BELT_THRESH):
    """Max over bands of the area-weighted fraction of the band (the strip width) with |psi|^2 < thresh psi2_ref.
    psi2 and psi2_ref in the same normalisation."""
    normal = psi2[bs["ok"]] < thresh * psi2_ref
    fb = np.bincount(bs["b"], bs["a"] * normal, minlength=bs["nb"]) / np.maximum(bs["a_band"], 1e-30)
    return float(fb.max())


def atomic_write(path, writer):
    """writer(tmp_path) writes the file; then it is renamed over `path` (same directory: atomic on POSIX)."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        writer(tmp)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)                                               # mkstemp makes 0600
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ── 1. hits ─────────────────────────────────────────────────────────────────

def prepare_hits(a, kTc_meV):
    import pyarrow.parquet as pq
    cols = ("event", "t_ps", "x_nm", "y_nm", "strip", "y_local_nm", "E_eV", "weight")
    tab = pq.read_table(a.parquet, columns=list(cols))
    d = {k: tab[k].to_numpy() for k in cols}
    if len(np.unique(d["event"])) > 1:
        raise SystemExit(f"{a.parquet}: more than one event; this driver takes one event per file")
    W, L = a.width_nm, a.length_nm
    xp = d["y_local_nm"] - a.across_c_nm + W / 2
    yp = d["x_nm"] - a.x0_nm + L / 2
    m = (d["strip"] == a.strip) & (xp >= 0) & (xp <= W) & (yp >= 0) & (yp <= L) & (d["t_ps"] >= a.t_start_ps)
    w = d["weight"][m].astype(float)
    if np.any(w != 1):
        msg = f"{np.sum(w != 1)} selected rows have weight != 1: folding w into E moves the phonon to another bin"
        if not a.allow_weights:
            raise SystemExit(msg + " (pass --allow-weights to accept)")
        print("WARNING:", msg)
    E_meV = 1e3 * d["E_eV"][m] * w
    if a.ec_mev > 0:
        N = np.where(E_meV > a.ec_mev, np.ceil(E_meV / a.ec_mev), 1.0)
    else:
        N = np.ones_like(E_meV)
    o = np.argsort(d["t_ps"][m], kind="stable")
    return dict(t_ps=d["t_ps"][m][o], x_nm=xp[m][o], y_nm=yp[m][o], E_meV=E_meV[o], N_split=N[o],
                Eq_meV=(E_meV / N)[o], x_glob_nm=d["x_nm"][m][o], y_local_nm=d["y_local_nm"][m][o])


def emax_rule(hits, kTc_meV, dE):
    """0D reference rule (drive.py run()): E_max = dE ceil((max(top, 30) + 5) / dE), top = largest quantum."""
    top = max(float(hits["Eq_meV"].max(initial=0.0)) / kTc_meV, 30.0)
    return dE * math.ceil((top + 5.0) / dE)


# ── 2-3. static setup ───────────────────────────────────────────────────────

def build(a, mat, E_max):
    import jax
    import jax.numpy as jnp
    import tdgl
    from tdgl.geometry import box
    from tdgl.solver.jax_solver import JaxTDGLSolverScan
    from kinetic import spatial as SP
    import g4cmp_bridge as B

    backend = "cg" if jax.default_backend() == "gpu" else "klujax"
    xi, tau = mat.xi_nm, mat.tau0_ps
    W, L = a.width_nm / xi, a.length_nm / xi
    layer = tdgl.Layer(coherence_length=1.0, london_lambda=mat.lambda_nm / xi, thickness=mat.d_nm / xi, gamma=a.gamma)
    film = tdgl.Polygon("film", points=box(W, L, center=(W / 2, L / 2))).resample(401)
    source = tdgl.Polygon("source", points=box(W, 1e-2, center=(W / 2, L)))
    drain = tdgl.Polygon("drain", points=box(W, 1e-2, center=(W / 2, 0)))
    device = tdgl.Device("strip", layer=layer, film=film, terminals=[source, drain], length_units="um")
    device.make_mesh(max_edge_length=a.mesh, smooth=100)
    K0W = float((device.K0 * W * device.ureg("um")).to("uA").magnitude)
    I_dep = 0.5 * K0W / (3 * np.sqrt(3))                # pyTDGL uniform depairing current at eps = 1 (device units)
    I_b = a.ib_frac * I_dep
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        opts = tdgl.SolverOptions(solve_time=a.dt, dt_init=a.dt, dt_max=a.dt, adaptive=False, output_file=f.name,
                                  current_units="uA")
        solver = JaxTDGLSolverScan(device, opts, terminal_currents=dict(source=I_b, drain=-I_b))
    ops = solver._jax_ops
    sites, areas = np.asarray(device.mesh.sites), np.asarray(ops.areas)
    N = len(areas)
    inner = (sites[:, 1] > a.keepout) & (sites[:, 1] < L - a.keepout)
    Lap = ops.mu_laplacian_bcoo
    km = SP.build_mesh(areas, np.ones(N, bool), Lap, Lap, np.ones(N), contact=~inner, dE=a.dE, E_max=E_max,
                       **mat.mesh_kwargs())
    tauK_repo = tau / km.time_scale
    km = km._replace(time_scale=float(tau / a.tau0_ps))               # the pinned Kaplan tau_0
    tau_ee0 = None
    if a.ee:
        tau_ee0 = (mat.tau_ee_ps if mat.tau_ee_ps is not None else TAU_EE_WSI47_PS) / tau
    stepper = SP.make_stepper(km, tau_ee0=tau_ee0, ee_power=mat.ee_power)
    units = B.Units.of(mat, km)
    eta = 0.0 if a.no_joule else mat.detector_class(T_b=mat.T_b, oxide=False)["eta"]
    mh = hashlib.sha1(np.ascontiguousarray(sites).tobytes() + np.ascontiguousarray(device.triangles).tobytes())
    return dict(device=device, solver=solver, ops=ops, sites=sites, areas=areas, N=N, inner=inner, km=km,
                stepper=stepper, units=units, eta=eta, I_b=I_b, K0W=K0W, W=W, L=L, backend=backend,
                I_dep=float(I_dep), phys_factor=1.0, gamma=float(solver.gamma), u=float(solver.u), mub=jnp.asarray(solver.mu_boundary),
                mesh_hash=mh.hexdigest(), tauK_repo=float(tauK_repo), tau_ee0=tau_ee0)


# ── checkpoint / time series ────────────────────────────────────────────────

def save_ckpt(out, S, psi, mu, state, t, seg, E_inj, cfg_hash, ndev):
    def w(tmp):
        with open(tmp, "wb") as fh:
            np.savez(fh, psi=np.asarray(psi), mu=np.asarray(mu), f=np.asarray(state.f), n=np.asarray(state.n),
                     state_t=np.float64(state.t), t=np.float64(t), seg=np.int64(seg), E_inj_eV=np.float64(E_inj),
                     cfg_hash=cfg_hash, mesh_hash=S["mesh_hash"], n_devices=np.int64(ndev),
                     has_theta_s=state.theta_s is not None, has_theta_c=state.theta_c is not None)
    if state.theta_s is not None or state.theta_c is not None:
        raise RuntimeError("substrate/cover state is not checkpointed by this driver")
    atomic_write(out / "checkpoint.npz", w)


def write_ts(path, rows):
    def w(tmp):
        with open(tmp, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(TS_COLS)
            wr.writerows(rows)
    atomic_write(path, w)


# ── --model vodolazov: Vodolazov 2T heat (kinetic.vodolazov_heat) + modified TDGL (kinetic.vodolazov) ──────────

VODO_EMAX = 10.0         # k_B T_c: the energy grid of the KineticMesh is not used by the 2T model (only beta, units)
TS_COLS_VODO = TS_COLS[:-1] + ("Te_max_K", "Te_min_K", "Tph_max_K", "Tph_min_K", "E_dep_eV", "E_joule_eV",
                               "E_esc_eV", "resid_eV", "substeps", "belt_frac", "wall_s")


def build_vodolazov(a, mat):
    """Static setup of the vodolazov path: the same device/mesh as build(), the bias scaled to the modified model's
    depairing current, a KineticMesh (units, Laplacians, c_ph, D_e, D_ph, tau_esc, contacts, wire) and the 2T
    stepper with the Kaplan tau_0 pinned to --tau0-ps and D_ph replaced by --d-ph-nm2-ps (km.D_ph only: it enters
    the 2T stepper as a multiplicative conductivity, vodolazov_heat.rates, so 0 is safe)."""
    import jax.numpy as jnp
    import tdgl
    from tdgl.geometry import box
    from tdgl.solver.jax_solver import JaxTDGLSolverScan
    import jax
    from kinetic import spatial as SP
    from kinetic import vodolazov as VZ
    from kinetic import vodolazov_heat as VH
    import g4cmp_bridge as B

    backend = "cg" if jax.default_backend() == "gpu" else "klujax"
    xi, tau = mat.xi_nm, mat.tau0_ps
    W, L = a.width_nm / xi, a.length_nm / xi
    layer = tdgl.Layer(coherence_length=1.0, london_lambda=mat.lambda_nm / xi, thickness=mat.d_nm / xi, gamma=a.gamma)
    film = tdgl.Polygon("film", points=box(W, L, center=(W / 2, L / 2))).resample(401)
    source = tdgl.Polygon("source", points=box(W, 1e-2, center=(W / 2, L)))
    drain = tdgl.Polygon("drain", points=box(W, 1e-2, center=(W / 2, 0)))
    device = tdgl.Device("strip", layer=layer, film=film, terminals=[source, drain], length_units="um")
    device.make_mesh(max_edge_length=a.mesh, smooth=100)
    K0W = float((device.K0 * W * device.ureg("um")).to("uA").magnitude)
    tb = mat.Tb
    dep_ratio = VZ.depairing_ratio(tb)                  # modified model's depairing current / pyTDGL's at eps = 1
    I_dep = 0.5 * K0W / (3 * np.sqrt(3)) * dep_ratio    # the model's own uniform depairing current (device units)
    I_b = a.ib_frac * I_dep
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        opts = tdgl.SolverOptions(solve_time=a.dt, dt_init=a.dt, dt_max=a.dt, adaptive=False, output_file=f.name,
                                  current_units="uA")
        solver = JaxTDGLSolverScan(device, opts, terminal_currents=dict(source=I_b, drain=-I_b))
    ops = solver._jax_ops
    sites, areas = np.asarray(device.mesh.sites), np.asarray(ops.areas)
    N = len(areas)
    inner = (sites[:, 1] > a.keepout) & (sites[:, 1] < L - a.keepout)
    Lap = ops.mu_laplacian_bcoo
    km = SP.build_mesh(areas, np.ones(N, bool), Lap, Lap, np.ones(N), contact=~inner, dE=a.dE, E_max=VODO_EMAX,
                       **mat.mesh_kwargs())
    tauK_repo = tau / km.time_scale
    km = km._replace(time_scale=float(tau / a.tau0_ps))               # the pinned Kaplan tau_0 (as the kinetic path)
    D_ph_mat = float(km.D_ph)
    km = km._replace(D_ph=float(a.d_ph_nm2_ps * tau / xi**2))           # --d-ph-nm2-ps (nm^2/ps -> xi^2 / tau_0)
    stepper = VH.make_stepper(km, contacts=not a.vh_no_contacts, escape=not a.vh_no_escape)
    units = B.Units.of(mat, km)
    eta = 0.0 if a.no_joule else mat.detector_class(T_b=mat.T_b, oxide=False)["eta"]
    mh = hashlib.sha1(np.ascontiguousarray(sites).tobytes() + np.ascontiguousarray(device.triangles).tobytes())
    return dict(device=device, solver=solver, ops=ops, sites=sites, areas=areas, N=N, inner=inner, km=km,
                stepper=stepper, units=units, eta=eta, I_b=I_b, K0W=K0W, W=W, L=L, backend=backend,
                I_dep=float(I_dep), phys_factor=float(VZ.physical_current_factor()), u=float(solver.u), mub=jnp.asarray(solver.mu_boundary), mesh_hash=mh.hexdigest(),
                tauK_repo=float(tauK_repo), dep_ratio=float(dep_ratio), p0=float(VZ.equilibrium_abs_psi(tb)),
                D_ph_mat=D_ph_mat)


def deposit_density(sites, areas, xy, energy, radius, chunk=256):
    """Energy per area per site (sum_i a_i q_i = sum(energy) exactly) from point hits spread with the mesh-normalized
    Gaussian of std `radius`, shifted by the nearest site (g4cmp_bridge.inject_phonons' convention)."""
    q = np.zeros(len(areas))
    for c0 in range(0, len(energy), chunk):
        r2 = ((sites[None, :, :] - xy[c0:c0 + chunk, None, :]) ** 2).sum(-1)
        w = np.exp(-(r2 - r2.min(axis=1, keepdims=True)) / (2 * radius**2))
        w /= (w * areas).sum(axis=1, keepdims=True)
        q += (energy[c0:c0 + chunk, None] * w).sum(0)
    return q


def equilibrate_deposit(VH, cph15_w, Te, u_e, Tph_w, u_ph_w, d, q_w, iters=100):
    """--deposit equilibrated, wire sites: the common T with [u_e(T, d) - u_e] + [u_ph(T) - u_ph] = q per site, by
    bisection on [min(T_e, T_ph), max(T_electron-only, T_phonon-only)] (always a bracket, the sum being increasing
    in T). Returns (T, u_e(T, d), cph15_w T^4)."""
    import jax
    import jax.numpy as jnp
    lo = jnp.minimum(Te, Tph_w)
    hi = jnp.maximum(VH._invert_Te(u_e + q_w, d, Te), ((u_ph_w + q_w) / cph15_w) ** 0.25)

    def body(_, c):
        lo, hi = c
        m = 0.5 * (lo + hi)
        pos = VH.electron_energy(m, d) - u_e + cph15_w * m**4 - u_ph_w - q_w > 0
        return jnp.where(pos, lo, m), jnp.where(pos, m, hi)
    lo, hi = jax.lax.fori_loop(0, iters, body, (lo, hi))
    T = 0.5 * (lo + hi)
    return T, VH.electron_energy(T, d), cph15_w * T**4


def save_ckpt_vodo(out, S, psi, mu, st, t, seg, acc, cfg_hash, ndev, code_sha1=""):
    def w(tmp):
        with open(tmp, "wb") as fh:
            np.savez(fh, psi=np.asarray(psi), mu=np.asarray(mu), Te=np.asarray(st.Te), u_e=np.asarray(st.u_e),
                     Tph=np.asarray(st.Tph), u_ph=np.asarray(st.u_ph), delta=np.asarray(st.delta),
                     state_t=np.float64(st.t), t=np.float64(t), seg=np.int64(seg),
                     **{k: np.float64(v) for k, v in acc.items()},
                     cfg_hash=cfg_hash, mesh_hash=S["mesh_hash"], n_devices=np.int64(ndev), model="vodolazov",
                     sha1_run_window=code_sha1)
    atomic_write(out / "checkpoint.npz", w)


SETTLE_CACHE_VERSION = 1


def _arrays_sha1(*arrays):
    h = hashlib.sha1()
    for x in arrays:
        x = np.ascontiguousarray(np.asarray(x))
        h.update(f"{x.dtype.str}{x.shape}".encode())
        h.update(x.tobytes())
    return h.hexdigest()


def settle_key_fields(a, mat, S, VO, n_settle, psi0, mu0):
    """Everything VZ.run(VO, psi0, mu0, T_b, mub, u, dt, n_settle, backend) depends on (the vodolazov settle): the
    operator arrays, start state and boundary bias actually passed (inputs_sha1: covers the mesh, the device in xi
    units incl. lambda / d, and I_b), the scalars, and the code (kinetic/vodolazov.py, tdgl jax_solver, jax/klujax
    versions). The readable fields (geometry, material subset, ib_frac, settle_ps) are redundant with these but make
    the stored key checkable by eye. Nothing of the hits, the 2T model or the window position enters."""
    import importlib.metadata as md
    from tdgl.solver import jax_solver as JS

    def ver(p):
        try:
            return md.version(p)
        except Exception:                                                  # noqa: BLE001
            return None
    sp = lambda m: [m.data, m.indices]                                    # noqa: E731 (BCOO)
    return dict(
        version=SETTLE_CACHE_VERSION, model="vodolazov", mesh_hash=S["mesh_hash"], width_nm=a.width_nm,
        length_nm=a.length_nm, mesh=a.mesh, material=mat.name, xi_nm=float(mat.xi_nm),
        lambda_nm=float(mat.lambda_nm), d_nm=float(mat.d_nm), T_c_K=float(mat.T_c), T_b_K=float(mat.T_b),
        t_b=float(mat.Tb), tau0_tdgl_ps=float(mat.tau0_ps), ib_frac=a.ib_frac, I_b=float(S["I_b"]),
        settle_ps=a.settle_ps, dt=a.dt, n_settle=int(n_settle), u=float(S["u"]), p0=float(S["p0"]),
        backend=S["backend"],
        inputs_sha1=_arrays_sha1(psi0, mu0, S["mub"], *sp(VO.psi_lap), *sp(VO.psi_grad), *sp(VO.div),
                                 *sp(VO.mu_bdry), VO.Ai, VO.Aj, VO.Ax, VO.areas, VO.e0, VO.e1, VO.pin),
        sha1_vodolazov=sha1_file(HERE / "kinetic" / "vodolazov.py"), sha1_jax_solver=sha1_file(JS.__file__),
        jax=ver("jax"), jaxlib=ver("jaxlib"), klujax=ver("klujax"))


def settle_key(fields):
    return hashlib.sha1(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def settle_cache_load(path, fields, N):
    """(psi, mu, hist) from a settle cache file, or (None, reason) if it is unreadable or does not match."""
    try:
        with np.load(path) as z:
            stored = json.loads(str(z["key_fields"]))
            psi, mu, hist = z["psi"], z["mu"], z["hist"]
            content = str(z["content_sha1"])
    except Exception as e:                                                 # noqa: BLE001
        return None, f"unreadable ({type(e).__name__}: {e})"
    if stored != fields:
        bad = sorted(k for k in set(stored) | set(fields) if stored.get(k) != fields.get(k))
        return None, f"key fields differ: {bad}"
    if psi.shape != (N,) or mu.shape != (N,):
        return None, f"shape {psi.shape} / {mu.shape}, expected ({N},)"
    if _arrays_sha1(psi, mu, hist) != content:
        return None, "content sha1 mismatch (file altered or corrupt)"
    return (psi, mu, hist), None


def settle_cache_save(path, fields, psi, mu, hist):
    """Atomic (tmp + rename in the same directory): two jobs racing on the same key write identical files."""
    psi, mu, hist = np.asarray(psi), np.asarray(mu), np.asarray(hist)

    def w(tmp):
        with open(tmp, "wb") as fh:
            np.savez(fh, psi=psi, mu=mu, hist=hist, key_fields=json.dumps(fields, sort_keys=True),
                     key=settle_key(fields), content_sha1=_arrays_sha1(psi, mu, hist))
    atomic_write(path, w)


def main_vodolazov(a, t_wall0, out, stop_flag, mat, kTc_meV):
    import jax
    import jax.numpy as jnp
    from kinetic import vodolazov as VZ
    from kinetic import vodolazov_heat as VH
    from kinetic.coupled import run_coupled
    from tdgl.thermal.model import joule_power_density
    import g4cmp_bridge as B

    if a.deposit is None:
        raise SystemExit("--model vodolazov needs --deposit phonon|electron|equilibrated")
    if a.ee:
        raise SystemExit("--ee has no meaning in the 2T model")
    if a.deposit != "electron" and a.e_frac != 1.0:
        raise SystemExit("--e-frac applies to --deposit electron only")
    if a.tau0_ps is None:
        if a.material != "wsi47":
            raise SystemExit("--tau0-ps has a default only for wsi47; give it explicitly")
        a.tau0_ps = TAU0_VODO_WSI47
    if a.d_ph_nm2_ps is None:
        a.d_ph_nm2_ps = 0.0                                               # nominal: no in-plane phonon diffusion
    tau = mat.tau0_ps
    seg_T = a.seg_steps * a.dt
    seg_ps = seg_T * tau

    ec_given = a.ec_mev
    a.ec_mev = 0.0                                                        # no R1 split: the 2T model has no grid
    hits = prepare_hits(a, kTc_meV)
    a.ec_mev = ec_given
    drop = RESUMABLE + ("ec_mev", "ee", "gamma")                          # not used by this path
    cfg = {k: v for k, v in vars(a).items() if k not in drop}
    eta_used = 0.0 if a.no_joule else mat.detector_class(T_b=mat.T_b, oxide=False)["eta"]
    mfp = material_fingerprint(mat, eta_used, a.d_ph_nm2_ps)
    cfg.update(E_max_grid=VODO_EMAX, parquet=str(Path(a.parquet).resolve()), n_hits_window=int(len(hits["t_ps"])),
               E_window_eV=float(hits["E_meV"].sum() / 1e3), material_fingerprint=mfp)
    cfg_hash = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    ckpt_path = out / "checkpoint.npz"
    resume = ckpt_path.exists()
    if resume:
        old = json.loads((out / "config.json").read_text())
        old.pop("settle", None)                                           # provenance of the settle, not physics
        diff = {k: (old.get(k), cfg.get(k)) for k in set(old) | set(cfg) if old.get(k) != cfg.get(k)}
        if diff:
            if "material_fingerprint" in diff:
                fo, fn = diff.pop("material_fingerprint")
                fo, fn = fo or {}, fn or {}
                diff["material_fingerprint"] = {k: (fo.get(k), fn.get(k)) for k in set(fo) | set(fn)
                                                if fo.get(k) != fn.get(k)}
            raise SystemExit(f"resume refused: physics configuration differs from {out}/config.json: {diff}")
    prov = code_provenance()

    S = build_vodolazov(a, mat)
    km, units, sites, inner, N, areas = S["km"], S["units"], S["sites"], S["inner"], S["N"], S["areas"]
    xi, p0, tb, Tc = mat.xi_nm, S["p0"], mat.Tb, mat.T_c
    widx = np.asarray(km.wire_idx)
    ndev = jax.local_device_count()
    step = S["stepper"]

    seg_of = np.floor((hits["t_ps"] - a.t_start_ps) / seg_ps).astype(int)
    Ek = units.energy(hits["E_meV"])                                       # kinetic units x xi^2
    xy = np.c_[units.length(hits["x_nm"]), units.length(hits["y_nm"])]
    starts = np.searchsorted(seg_of, np.arange(seg_of.max(initial=-1) + 2))
    n_seg_total = int(math.ceil((a.t_end_ps - a.t_start_ps) / seg_ps - 1e-9))

    def hits_of(j):
        if j + 1 >= len(starts):
            return slice(0, 0)
        return slice(starts[j], starts[j + 1])

    e_unit_eV = mat.energy_unit_eV / km.energy_unit                        # kinetic x xi^2 -> eV
    d_bath = 1.76 * np.tanh(1.74 * np.sqrt(1.0 / tb - 1.0))               # interpolated gap at the bath, k_B T_c
    yp_band = np.abs(sites[:, 1] - 0.75 * S["L"]) < a.mesh
    ym_band = np.abs(sites[:, 1] - 0.25 * S["L"]) < a.mesh
    V_normal = 4 * S["I_b"] / S["K0W"] * (0.5 * S["L"])
    jmask = jnp.asarray(inner, float)
    a_w = jnp.asarray(areas[widx])
    cph15 = np.asarray(km.c_ph) * km.g.beta * np.pi**4 / 15
    uph_b = cph15 * tb**4
    tau_esc = float(km.tau_esc)
    esc_on = (not a.vh_no_escape) and np.isfinite(tau_esc)
    j_joule = jax.jit(lambda mu: jnp.sum(a_w * (km.energy_unit * S["eta"] * joule_power_density(mu, S["ops"])
                                                 * jmask)[km.wire_idx]))

    def esc_rate(st):                                                      # escaping power, kinetic x xi^2 per tau_0
        return float(np.sum(areas * (np.asarray(st.u_ph) - uph_b)) / tau_esc) if esc_on else 0.0

    def film_energy(st):
        return VH.energies(km, st)

    def gap_eq(Te):                                                        # interpolated equilibrium gap at T_e / bath
        return np.asarray(VZ.equilibrium_abs_psi(Te)) * 1.74 * 1.76 / d_bath

    header = (f"{mat.name}: MODEL vodolazov (2T heat kinetic.vodolazov_heat + modified TDGL kinetic.vodolazov, "
              f"run_coupled tdgl='modified'); xi {xi:.3f} nm, TDGL tau_0 {tau:.4f} ps, segment {seg_ps:.4f} ps; "
              f"{N} sites, {S['backend']}, {ndev} devices (unused by this path); t_b = T_b/T_c {tb:.4f}, "
              f"|psi|_eq(t_b) {p0:.4f}; Kaplan tau_0 pinned {a.tau0_ps:.3f} ps (repo calibration on a dE {a.dE} grid: "
              f"{S['tauK_repo']:.3f} ps) -> normal-state tau_eph(T_c) "
              f"{np.pi**2 * a.tau0_ps / (360 * VH.ZETA5):.1f} ps; D_e {float(km.D_e):.4g} xi^2/tau_0, "
              f"D_ph {float(km.D_ph):.4g} xi^2/tau_0 (--d-ph-nm2-ps {a.d_ph_nm2_ps}; material "
              f"{S['D_ph_mat']:.4g}), tau_esc {tau_esc * tau:.1f} ps{' (OFF)' if not esc_on else ''}, "
              f"C_ph/C_e(T_b) {mat.ratio_ph_e_bath:.4f} (beta {km.g.beta:.5g}); contacts "
              f"{'OFF' if a.vh_no_contacts else 'T_e = T_b'}; I_b = {S['I_b'] / S['I_dep']:.4f} x I_dep,mod(t_b), "
              f"I_dep,mod = 0.5 x {S['dep_ratio']:.4f} I_ref; I_b = {S['I_b']:.4g} (device units); Joule eta {S['eta']:.3g}; deposit "
              f"{a.deposit}{f' (e_frac {a.e_frac})' if a.deposit == 'electron' else ''}, Gaussian radius {a.radius} xi")
    print(header, flush=True)
    _s = 1e3 / mat.xi_nm                                                  # device current -> physical uA
    print(f"bias: I_b = {S['I_b'] * _s * S['phys_factor']:.3f} uA, I_dep = {S['I_dep'] * _s * S['phys_factor']:.3f} uA "
          f"(physical), I_b / I_dep = {S['I_b'] / S['I_dep']:.4f}", flush=True)
    print(f"window: strip {a.strip}, x0 {a.x0_nm} nm, {a.width_nm} x {a.length_nm} nm; {len(hits['t_ps'])} hits "
          f"(no split), {hits['E_meV'].sum() / 1e3:.3f} eV from t >= {a.t_start_ps} ps; in [{a.t_start_ps}, "
          f"{a.t_end_ps}) ps: {np.sum(hits['t_ps'] < a.t_end_ps)} hits, "
          f"{hits['E_meV'][hits['t_ps'] < a.t_end_ps].sum() / 1e3:.4f} eV; {n_seg_total} segments to t_end", flush=True)

    bs = belt_setup(sites, areas, sel=np.isin(np.arange(N), widx))      # click criterion: wire sites, bands
    print(f"click criterion: {bs['nb']} bands of {BELT_BAND_XI} xi over y' in [{BELT_CONTACT_XI}, "
          f"{S['L'] - BELT_CONTACT_XI:.1f}] xi, normal = |psi|^2 < {BELT_THRESH} psi2_ref, click = belt >= {CLICK_BELT}; "
          f"stop {a.stop_after_click_ps} ps after the click" + (" (never early)" if not a.stop_after_click_ps else "")
          + (" ; --light" if a.light else ""), flush=True)

    ts_path = out / "timeseries.csv"
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    # energies; click state (t_click_ps nan = none, belt_lost 0/1, belt_min_after nan = no click yet); running
    # Te max; psi2_ref of the click criterion; wall time of the earlier chunks
    acc_keys = ("E_inj_eV", "E_dep_eV", "E_joule_eV", "E_esc_eV", "Ue0", "Uph0", "t_click_ps", "belt_lost",
                "belt_max", "belt_min_after", "Te_max_K", "psi2_ref", "wall_s")
    def ckpt():                                                            # wall_s: all chunks up to now
        save_ckpt_vodo(out, S, psi, mu, st, t, seg, dict(acc, wall_s=acc["wall_s"] + time.time() - t_wall0),
                       cfg_hash, ndev, code_sha1=prov["sha1_run_window"])

    if resume:
        ck = np.load(ckpt_path)
        if str(ck.get("model", "kinetic")) != "vodolazov":
            raise SystemExit("resume refused: the checkpoint is not a vodolazov one")
        if str(ck["mesh_hash"]) != S["mesh_hash"]:
            raise SystemExit("resume refused: the rebuilt mesh differs from the checkpoint's (mesh hash)")
        if str(ck["cfg_hash"]) != cfg_hash:
            raise SystemExit("resume refused: config hash differs from the checkpoint's")
        psi, mu = jnp.asarray(ck["psi"]), jnp.asarray(ck["mu"])
        st = VH.V2TState(jnp.asarray(ck["Te"]), jnp.asarray(ck["u_e"]), jnp.asarray(ck["Tph"]),
                         jnp.asarray(ck["u_ph"]), float(ck["state_t"]), jnp.asarray(ck["delta"]))
        t, seg = float(ck["t"]), int(ck["seg"])
        missing = [k for k in acc_keys if k not in ck.files]
        if missing:
            raise SystemExit(f"resume refused: checkpoint lacks {missing} (written by an older run_window.py)")
        acc = {k: float(ck[k]) for k in acc_keys}
        rows = []
        if ts_path.exists():
            with open(ts_path, newline="") as fh:
                rows = [r for r in csv.reader(fh)][1:]
        rows = [r for r in rows if int(r[0]) < seg]
        write_ts_cols(ts_path, rows, TS_COLS_VODO)
        with open(out / "run_args.txt", "a") as fh:
            fh.write(f"{stamp} RESTART at seg {seg} (t = {a.t_start_ps + seg * seg_ps:.4f} ps): t_end_ps "
                     f"{a.t_end_ps}, wall_budget_min {a.wall_budget_min}, ckpt_every_seg {a.ckpt_every_seg}, "
                     f"devices {ndev}, host {os.uname().nodename}, pid {os.getpid()}, stop_after_click_ps "
                     f"{a.stop_after_click_ps}, light {a.light}; {provenance_line(prov)}\n")
            if str(ck.get("sha1_run_window", "")) != prov["sha1_run_window"]:
                fh.write("  WARNING: run_window.py differs from the one that wrote the checkpoint\n")
                print("WARNING: run_window.py differs from the one that wrote the checkpoint", flush=True)
        print(f"resumed from {ckpt_path}: segment {seg}, t = {a.t_start_ps + seg * seg_ps:.4f} ps", flush=True)
    else:
        with open(out / "run_args.txt", "w") as fh:
            fh.write(f"{stamp} START  host {os.uname().nodename}, pid {os.getpid()}, devices {ndev}\n")
            fh.write(f"command: {' '.join(sys.argv)}\n")
            for k, v in sorted(vars(a).items()):
                fh.write(f"  {k} = {v}\n")
            fh.write(f"  parquet (resolved) = {cfg['parquet']}\n")
            fh.write(f"git Tmod_pyTDGL {HERE}: {git_rev(HERE)}\n")
            fh.write(f"code {provenance_line(prov)}\n")
            rt = HERE.parent / "RISQTutorial"
            fh.write(f"git RISQTutorial {rt}: {git_rev(rt)}\n")
            try:
                import pyarrow.parquet as pq
                md = pq.read_schema(a.parquet).metadata or {}
                fh.write(f"parquet metadata: git_commit {md.get(b'git_commit', b'?').decode()}, git_dirty "
                         f"{md.get(b'git_dirty', b'?').decode()}, source_run {md.get(b'source_run', b'?').decode()}\n")
            except Exception as e:                                         # noqa: BLE001
                fh.write(f"parquet metadata: unreadable ({e})\n")
            fh.write(f"material fingerprint: {json.dumps(mfp, sort_keys=True)}\n")
            fh.write(header + "\n")
        if not a.light:
            hit_cols = ("seg", "t_ps", "x_strip_nm", "y_strip_nm", "x_glob_nm", "y_local_nm", "E_meV", "E_kin")
            hit_tab = np.c_[seg_of, hits["t_ps"], hits["x_nm"], hits["y_nm"], hits["x_glob_nm"], hits["y_local_nm"],
                            hits["E_meV"], Ek]
            np.savetxt(out / "hits.csv", hit_tab, delimiter=",", header=",".join(hit_cols), comments="",
                       fmt=["%d"] + ["%.10g"] * (len(hit_cols) - 1))
            np.savez(out / "mesh.npz", sites=sites, triangles=S["device"].triangles, xi_nm=xi, inner=inner,
                     areas=areas)
        write_ts_cols(ts_path, [], TS_COLS_VODO)
        # the bias alone in the modified TDGL at T_e = T_b everywhere, no hits (psi starts at the bath equilibrium)
        # (--settle-cache: the same psi, mu, hist read from DIR/settle_<key>.npz; everything below is recomputed)
        n_settle = int(round(a.settle_ps / tau / a.dt))
        t1 = time.time()
        VO = VZ.VodolazovOps(S["ops"])
        psi0, mu0 = jnp.asarray(S["solver"].psi_init) * p0, jnp.asarray(S["solver"].mu_init)
        skf = settle_key_fields(a, mat, S, VO, n_settle, psi0, mu0)
        skey = settle_key(skf)
        loaded, sfile = None, None
        if a.settle_cache is not None:
            sdir = Path(a.settle_cache)
            sdir.mkdir(parents=True, exist_ok=True)
            sfile = sdir / f"settle_{skey}.npz"
            if sfile.exists():
                loaded, why = settle_cache_load(sfile, skf, N)
                if loaded is None:
                    print(f"WARNING: settle cache {sfile} rejected ({why}); recomputing and overwriting it",
                          flush=True)
        if loaded is not None:
            psi, mu, hist = (jnp.asarray(x) for x in loaded)
            settle_src = "cache"
            print(f"settle: loaded from cache {sfile}", flush=True)
        else:
            psi, mu, hist = VZ.run(VO, psi0, mu0, jnp.full(N, tb), S["mub"], S["u"], a.dt, n_settle,
                                   backend=S["backend"])
            jax.block_until_ready((psi, mu, hist))                        # (async dispatch: for wall_s)
            settle_src = "computed"
            if sfile is not None:
                settle_cache_save(sfile, skf, psi, mu, hist)
                settle_src = "computed, cache written"
        sinfo = dict(source=settle_src, key=skey, file=str(sfile.resolve()) if sfile is not None else None,
                     wall_s=round(time.time() - t1, 1))
        (out / "config.json").write_text(json.dumps(dict(cfg, settle=sinfo), indent=1, sort_keys=True))
        with open(out / "run_args.txt", "a") as fh:                        # "settle" is not in cfg_hash
            fh.write(f"settle: {settle_src}, key {skey}, file {sinfo['file']}, {sinfo['wall_s']} s\n")
        st = VH.equilibrium(km, VH.gap_from_psi(jnp.abs(psi)[km.wire_idx]))
        t, seg = 0.0, 0
        Ue0, Uph0 = film_energy(st)
        mnp, p2 = np.asarray(mu), np.asarray(jnp.abs(psi) ** 2) / p0**2
        acc = dict(E_inj_eV=0.0, E_dep_eV=0.0, E_joule_eV=0.0, E_esc_eV=0.0, Ue0=Ue0, Uph0=Uph0,
                   t_click_ps=np.nan, belt_lost=0.0, belt_max=0.0, belt_min_after=np.nan, Te_max_K=mat.T_b,
                   psi2_ref=belt_ref(bs, p2), wall_s=0.0)
        ckpt()
        h = np.asarray(hist)
        print(f"settle {a.settle_ps} ps ({n_settle} steps, {settle_src}, key {skey[:12]}): {time.time() - t1:.0f} s; frac "
              f"{(mnp[yp_band].mean() - mnp[ym_band].mean()) / V_normal:+.4f}, min|psi|^2/psi_eq^2 "
              f"{p2[inner].min():.4f}, mean|psi| over the last 10% of the settle changed by "
              f"{(h[-1] - h[int(0.9 * len(h))]) / h[-1]:+.2e} (relative); click psi2_ref (median interior "
              f"|psi|^2/psi_eq^2) {acc['psi2_ref']:.4f}, belt {belt_fraction(bs, p2, acc['psi2_ref']):.3f}; "
              f"checkpoint at segment 0", flush=True)

    budget = 60.0 * a.wall_budget_min
    margin = 120.0
    seg_times = []
    last_ckpt = seg
    ts_fh = open(ts_path, "a", newline="")
    tw = csv.writer(ts_fh)
    status = "done"

    def stop_due():                                                        # early stop after the click
        tc = acc["t_click_ps"]
        return bool(a.stop_after_click_ps > 0 and np.isfinite(tc) and not acc["belt_lost"]
                    and a.t_start_ps + seg * seg_ps >= tc + a.stop_after_click_ps - 1e-9)

    while seg < n_seg_total:
        if stop_due():                                                     # e.g. a finished run started again
            status = "done (click)"
            break
        t_seg0 = time.time()
        sl = hits_of(seg)
        n_h = sl.stop - sl.start
        E_seg = float(hits["E_meV"][sl].sum() / 1e3)
        E_dep_seg = 0.0
        if n_h:
            frac_in = 1.0 if a.deposit == "phonon" else a.e_frac
            q = deposit_density(sites, areas, xy[sl], frac_in * Ek[sl], a.radius)
            if a.deposit == "phonon":                                     # u_ph carries the c_ph weight
                u_ph = st.u_ph + jnp.asarray(q)
                st = st._replace(u_ph=u_ph, Tph=jnp.maximum((u_ph / jnp.asarray(cph15)) ** 0.25, 1e-3))
                E_dep_seg = float(np.sum(areas * q)) * e_unit_eV
            elif a.deposit == "equilibrated":                             # wire: common T_e = T_ph; oxide: u_ph
                cw = jnp.asarray(cph15[widx] if np.ndim(cph15) else cph15)
                Tw, u_e, uph_w = equilibrate_deposit(VH, cw, st.Te, st.u_e, st.Tph[km.wire_idx],
                                                     st.u_ph[km.wire_idx], st.delta, jnp.asarray(q[widx]))
                oxm = np.ones(N, bool)
                oxm[widx] = False
                u_ph = (st.u_ph + jnp.asarray(np.where(oxm, q, 0.0))).at[km.wire_idx].set(uph_w)
                Tph = jnp.maximum((u_ph / jnp.asarray(cph15)) ** 0.25, 1e-3).at[km.wire_idx].set(Tw)
                dE_w = np.sum(areas[widx] * (np.asarray(u_e - st.u_e) + np.asarray(uph_w - st.u_ph[km.wire_idx])))
                qw = float(np.sum(areas[widx] * q[widx]))
                if abs(dE_w - qw) > 1e-8 * qw:
                    print(f"  WARNING: equilibrated split off by {(dE_w - qw) / qw:+.2e} (relative)", flush=True)
                st = st._replace(u_e=u_e, Te=Tw, u_ph=u_ph, Tph=Tph)
                E_dep_seg = float(dE_w + np.sum(areas[oxm] * q[oxm])) * e_unit_eV
            else:                                                         # wire electrons; T_e re-solved at the gap
                u_e = st.u_e + jnp.asarray(q[widx])
                st = st._replace(u_e=u_e, Te=VH._invert_Te(u_e, st.delta, st.Te))
                E_dep_seg = float(np.sum(areas[widx] * q[widx])) * e_unit_eV
        P_esc0 = esc_rate(st)
        res = run_coupled(psi, mu, S["mub"], S["ops"], km, st, gamma=0.0, u=S["u"], dt=a.dt,
                          seg_steps=a.seg_steps, n_seg=1, t0=t, joule_eta=S["eta"], joule_mask=inner,
                          poisson_backend=S["backend"], stepper=step, tdgl="modified")
        psi, mu, st, t = res[:4]
        nsub = int(step.last_substeps)
        seg += 1
        acc["E_inj_eV"] += E_seg
        acc["E_dep_eV"] += E_dep_seg
        acc["E_joule_eV"] += float(j_joule(mu)) * seg_T * e_unit_eV        # P_w as run_coupled applies it
        acc["E_esc_eV"] += 0.5 * (P_esc0 + esc_rate(st)) * seg_T * e_unit_eV   # trapezoid estimate
        Ue, Uph = film_energy(st)
        dU = (Ue - acc["Ue0"] + Uph - acc["Uph0"]) * e_unit_eV
        resid = acc["E_dep_eV"] + acc["E_joule_eV"] - dU - acc["E_esc_eV"]
        p2 = np.asarray(jnp.abs(psi) ** 2) / p0**2
        mnp = np.asarray(mu)
        Te = np.full(N, tb)
        Te[widx] = np.asarray(st.Te)
        Tph = np.asarray(st.Tph)
        gap = gap_eq(Te)
        gi = np.where(inner, gap, np.inf)
        k = int(gi.argmin())
        t_end_seg = a.t_start_ps + seg * seg_ps
        belt = belt_fraction(bs, p2, acc["psi2_ref"])
        acc["belt_max"] = max(acc["belt_max"], belt)
        acc["Te_max_K"] = max(acc["Te_max_K"], float(Te.max()) * Tc)
        if not np.isfinite(acc["t_click_ps"]):
            if belt >= CLICK_BELT:
                acc["t_click_ps"], acc["belt_min_after"] = t_end_seg, belt
                print(f"  CLICK at t = {t_end_seg:.4f} ps: belt_frac {belt:.3f} >= {CLICK_BELT}"
                      + (f"; stopping at t >= {t_end_seg + a.stop_after_click_ps:.4f} ps"
                         if a.stop_after_click_ps else ""), flush=True)
        else:
            acc["belt_min_after"] = min(acc["belt_min_after"], belt)
            if belt < LOST_BELT and not acc["belt_lost"]:
                acc["belt_lost"] = 1.0
                print(f"  BELT LOST at t = {t_end_seg:.4f} ps: belt_frac {belt:.3f} < {LOST_BELT}; no early stop, "
                      "running to t_end", flush=True)
        dt_w = time.time() - t_seg0
        row = (seg - 1, t_end_seg, seg * seg_ps, n_h, E_seg, acc["E_inj_eV"],
               (mnp[yp_band].mean() - mnp[ym_band].mean()) / V_normal, gi[k], sites[k, 0] * xi, sites[k, 1] * xi,
               float(p2[inner].min()), (Ue - acc["Ue0"]) * e_unit_eV, (Uph - acc["Uph0"]) * e_unit_eV,
               float(Te.max()) * Tc, float(Te.min()) * Tc, float(Tph.max()) * Tc, float(Tph.min()) * Tc,
               acc["E_dep_eV"], acc["E_joule_eV"], acc["E_esc_eV"], resid, nsub, belt, dt_w)
        tw.writerow([f"{v:.10g}" if isinstance(v, float) else v for v in row])
        ts_fh.flush()
        if a.snap_every and (seg - 1) % a.snap_every == 0:
            (out / "snaps").mkdir(exist_ok=True)
            np.savez(out / "snaps" / f"seg_{seg - 1:05d}.npz", psi2=p2.astype(np.float32), gap=gap.astype(np.float32),
                     Te=Te.astype(np.float32), Tph=Tph.astype(np.float32), t_ps=row[1])
        print(f"  seg {seg - 1:5d} t = {row[1]:8.4f} ps: {n_h:4d} hits {E_seg:8.4f} eV (cum {acc['E_inj_eV']:.4f}), "
              f"frac {row[6]:+.3f}, min gap_eq(T_e) {row[7]:.4f} at ({row[8]:.0f}, {row[9]:.0f}) nm, min|psi|^2 "
              f"{row[10]:.4f}, U_e {row[11]:.4f} U_ph {row[12]:.4f} eV, T_e max {row[13]:.3f} K, T_ph max "
              f"{row[15]:.3f} K, esc {acc['E_esc_eV']:.4f} joule {acc['E_joule_eV']:.4f} resid {resid:+.2e} eV, "
              f"{nsub} substeps, belt {belt:.3f}, {dt_w:.1f} s", flush=True)
        if nsub >= 4000:
            print("WARNING: the 2T stepper hit its sub-step cap (4000): this segment's heat step did not reach "
                  "the segment end (kinetic.vodolazov_heat max_sub)", flush=True)
        seg_times.append(dt_w)
        if stop_due():
            status = "done (click)"
            break
        if seg >= n_seg_total:
            break
        est = max(seg_times[-3:]) if len(seg_times) > 1 else seg_times[-1]
        elapsed = time.time() - t_wall0
        if stop_flag["sig"] is not None or elapsed + 1.2 * est + margin > budget:
            status = "paused"
            break
        if a.ckpt_every_seg and seg - last_ckpt >= a.ckpt_every_seg:
            ckpt()
            last_ckpt = seg
    ts_fh.close()
    ckpt()
    t_now = a.t_start_ps + seg * seg_ps
    wall = time.time() - t_wall0
    if status == "paused":
        why = f"signal {stop_flag['sig']}" if stop_flag["sig"] is not None else "wall budget"
        print(f"paused at t = {t_now:.4f} ps (segment {seg} of {n_seg_total}; {why}); wall {wall:.0f} s; "
              f"checkpoint {ckpt_path}. Re-run the same command to continue.", flush=True)
    elif status == "done (click)":
        print(f"done (click): t = {t_now:.4f} ps >= t_click {acc['t_click_ps']:.4f} + {a.stop_after_click_ps} ps "
              f"(segment {seg}); wall {wall:.0f} s", flush=True)
    else:
        print(f"done: t = {t_now:.4f} ps >= t_end {a.t_end_ps} ps (segment {seg}); wall {wall:.0f} s", flush=True)
    if status != "paused":
        walls = []
        with open(ts_path, newline="") as fh:
            for r in csv.DictReader(fh):
                walls.append(float(r["wall_s"]))
        tc = acc["t_click_ps"]
        summ = dict(click=bool(np.isfinite(tc)), t_click_ps=float(tc) if np.isfinite(tc) else None,
                    t_stop_ps=t_now, reason="click" if status == "done (click)" else "t_end",
                    belt_lost=bool(acc["belt_lost"]), belt_max=acc["belt_max"],
                    belt_min_after_click=None if not np.isfinite(acc["belt_min_after"]) else acc["belt_min_after"],
                    stop_after_click_ps=a.stop_after_click_ps, t_start_ps=a.t_start_ps, t_end_ps=a.t_end_ps,
                    E_inj_eV=acc["E_inj_eV"], E_dep_eV=acc["E_dep_eV"],
                    E_window_eV=float(hits["E_meV"][hits["t_ps"] < a.t_end_ps].sum() / 1e3),
                    E_joule_eV=acc["E_joule_eV"], E_esc_eV=acc["E_esc_eV"], Te_max_K=acc["Te_max_K"],
                    ib_frac=a.ib_frac, I_b_uA=S["I_b"] * _s * S["phys_factor"],
                    I_dep_uA=S["I_dep"] * _s * S["phys_factor"], model="vodolazov", deposit=a.deposit,
                    tau0_ps=a.tau0_ps, d_ph_nm2_ps=a.d_ph_nm2_ps, psi2_ref=acc["psi2_ref"], cfg_hash=cfg_hash,
                    git_rev=prov["git_rev"], git_dirty=prov["git_dirty"], sha1_run_window=prov["sha1_run_window"],
                    sha1_materials=prov["sha1_materials"], material_fingerprint=mfp, segments=seg,
                    seg_ps=seg_ps, wall_s=acc["wall_s"] + wall, wall_per_seg_s=float(np.mean(walls)) if walls else None,
                    host=os.uname().nodename, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        atomic_write(out / "summary.json", lambda tmp: Path(tmp).write_text(json.dumps(summ, indent=1)))
        print(f"summary: click {summ['click']}, t_click {summ['t_click_ps']}, t_stop {t_now:.4f} ps, reason "
              f"{summ['reason']}, belt_lost {summ['belt_lost']} -> {out / 'summary.json'}", flush=True)
    with open(out / "run_args.txt", "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {status.upper()} at seg {seg} (t = {t_now:.4f} ps), "
                 f"wall {wall:.0f} s\n")
    return 0


def write_ts_cols(path, rows, cols):
    def w(tmp):
        with open(tmp, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(cols)
            wr.writerows(rows)
    atomic_write(path, w)


def main():
    a = parse()
    t_wall0 = time.time()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    stop_flag = {"sig": None}

    def on_signal(signum, _frame):                                         # e.g. condor eviction: pause cleanly
        stop_flag["sig"] = signum
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)

    sys.path.insert(0, str(HERE))
    import jax
    import jax.numpy as jnp
    from tdgl.solver.jax_solver import run_tdgl_scan_from_ops
    from kinetic import spatial as SP
    from kinetic.coupled import run_coupled
    from kinetic.materials import PRESETS
    import g4cmp_bridge as B

    if a.material not in PRESETS:
        raise SystemExit(f"unknown material {a.material}; one of {sorted(PRESETS)}")
    mat = PRESETS[a.material]
    if a.ee and mat.tau_ee_ps is None and a.material != "wsi47":
        raise SystemExit(f"{a.material} has no tau_ee; --ee only knows the wsi47 fill-in value")
    kTc_meV = 1e3 * B.KB * mat.T_c / B.EV
    tau = mat.tau0_ps
    seg_T = a.seg_steps * a.dt                                             # TDGL tau_0
    seg_ps = seg_T * tau

    if a.model == "vodolazov":
        return main_vodolazov(a, t_wall0, out, stop_flag, mat, kTc_meV)
    if (a.deposit is not None or a.e_frac != 1.0 or a.vh_no_escape or a.vh_no_contacts or a.d_ph_nm2_ps is not None
            or a.settle_cache is not None):
        raise SystemExit("--deposit / --e-frac / --vh-* / --d-ph-nm2-ps / --settle-cache belong to --model vodolazov")
    if a.tau0_ps is None:                                                  # the kinetic calibration (not vodolazov's)
        if a.material != "wsi47" or a.dE != 0.5:
            raise SystemExit("--tau0-ps has a default only for wsi47 at dE 0.5; give it explicitly")
        a.tau0_ps = TAU0_KAPLAN_WSI47_DE05

    hits = prepare_hits(a, kTc_meV)
    E_max = emax_rule(hits, kTc_meV, a.dE)
    # the --model vodolazov options are left out of the kinetic config (and its hash)
    cfg = {k: v for k, v in vars(a).items() if k not in RESUMABLE + VODO_ONLY}
    cfg.update(E_max=E_max, parquet=str(Path(a.parquet).resolve()), n_hits_window=int(len(hits["t_ps"])),
               E_window_eV=float(hits["E_meV"].sum() / 1e3))
    cfg_hash = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    ckpt_path = out / "checkpoint.npz"
    resume = ckpt_path.exists()
    if resume:
        old = json.loads((out / "config.json").read_text())
        diff = {k: (old.get(k), cfg.get(k)) for k in set(old) | set(cfg) if old.get(k) != cfg.get(k)}
        if diff:
            raise SystemExit(f"resume refused: physics configuration differs from {out}/config.json: {diff}")

    S = build(a, mat, E_max)
    km, units, sites, inner, N = S["km"], S["units"], S["sites"], S["inner"], S["N"]
    xi = mat.xi_nm
    ndev = jax.local_device_count()

    # the schedule, by ABSOLUTE segment index j: t in [t_start + j T, t_start + (j+1) T)
    seg_of = np.floor((hits["t_ps"] - a.t_start_ps) / seg_ps).astype(int)
    Om = units.omega(hits["Eq_meV"])
    Ek = units.energy(hits["E_meV"])
    xy = np.c_[units.length(hits["x_nm"]), units.length(hits["y_nm"])]
    starts = np.searchsorted(seg_of, np.arange(seg_of.max(initial=-1) + 2))
    n_seg_total = int(math.ceil((a.t_end_ps - a.t_start_ps) / seg_ps - 1e-9))

    def hits_of(j):
        if j + 1 >= len(starts):
            return slice(0, 0)
        return slice(starts[j], starts[j + 1])

    e_unit_eV = mat.energy_unit_eV / km.energy_unit                         # kinetic x xi^2 -> eV
    eq = SP.equilibrium(km)
    d_bath = float(SP.gaps(km, eq.f)[0])
    Uqp0, Uph0 = (float(x) for x in SP.energies(km, eq))
    yp_band = np.abs(sites[:, 1] - 0.75 * S["L"]) < a.mesh
    ym_band = np.abs(sites[:, 1] - 0.25 * S["L"]) < a.mesh
    V_normal = 4 * S["I_b"] / S["K0W"] * (0.5 * S["L"])
    j_gaps = jax.jit(lambda f: SP.gaps(km, f))
    j_en = jax.jit(lambda f, n: SP.energies(km, SP.SpatialState(f, n, 0.0)))

    header = (f"{mat.name}: xi {xi:.3f} nm, TDGL tau_0 {tau:.4f} ps, segment {seg_ps:.4f} ps; {N} sites, "
              f"{S['backend']}, {ndev} devices ({SP.collision_strategy()}); grid dE {a.dE} E_max {E_max} -> "
              f"{km.g.E.shape[0]}+{km.g.Om.shape[0]} bins; Kaplan tau_0 pinned {a.tau0_ps:.3f} ps (repo calibration "
              f"on this grid: {S['tauK_repo']:.3f} ps); tau_ee {'off' if S['tau_ee0'] is None else f'{S['tau_ee0'] * tau:.1f} ps'}; "
              f"I_b = {S['I_b'] / S['I_dep']:.4f} x I_dep (pyTDGL, eps = 1) = {S['I_b']:.4g} (device units); "
              f"Joule eta {S['eta']:.3g}")
    print(header, flush=True)
    _s = 1e3 / mat.xi_nm                                                  # device current -> physical uA
    print(f"bias: I_b = {S['I_b'] * _s * S['phys_factor']:.3f} uA, I_dep = {S['I_dep'] * _s * S['phys_factor']:.3f} uA "
          f"(physical), I_b / I_dep = {S['I_b'] / S['I_dep']:.4f}", flush=True)
    print(f"window: strip {a.strip}, x0 {a.x0_nm} nm, {a.width_nm} x {a.length_nm} nm; {len(hits['t_ps'])} hits "
          f"({hits['N_split'].sum():.0f} phonons after R1 at E_c {a.ec_mev} meV), {hits['E_meV'].sum() / 1e3:.3f} eV "
          f"from t >= {a.t_start_ps} ps; in [{a.t_start_ps}, {a.t_end_ps}) ps: "
          f"{np.sum(hits['t_ps'] < a.t_end_ps)} hits, {hits['E_meV'][hits['t_ps'] < a.t_end_ps].sum() / 1e3:.4f} eV; "
          f"{n_seg_total} segments to t_end", flush=True)

    ts_path = out / "timeseries.csv"
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    if resume:
        ck = np.load(ckpt_path)
        if str(ck["mesh_hash"]) != S["mesh_hash"]:
            raise SystemExit("resume refused: the rebuilt mesh differs from the checkpoint's (mesh hash)")
        if str(ck["cfg_hash"]) != cfg_hash:
            raise SystemExit("resume refused: config hash differs from the checkpoint's")
        if int(ck["n_devices"]) != ndev:
            print(f"WARNING: checkpoint written with {int(ck['n_devices'])} devices, now {ndev}: results stay "
                  "valid but are not bitwise identical to an uninterrupted run", flush=True)
        psi, mu = jnp.asarray(ck["psi"]), jnp.asarray(ck["mu"])
        state = SP.SpatialState(jnp.asarray(ck["f"]), jnp.asarray(ck["n"]), float(ck["state_t"]))
        t, seg, E_inj = float(ck["t"]), int(ck["seg"]), float(ck["E_inj_eV"])
        rows = []
        if ts_path.exists():
            with open(ts_path, newline="") as fh:
                rows = [r for r in csv.reader(fh)][1:]
        rows = [r for r in rows if int(r[0]) < seg]                            # drop rows past the checkpoint
        write_ts(ts_path, rows)
        with open(out / "run_args.txt", "a") as fh:
            fh.write(f"{stamp} RESTART at seg {seg} (t = {a.t_start_ps + seg * seg_ps:.4f} ps): t_end_ps "
                     f"{a.t_end_ps}, wall_budget_min {a.wall_budget_min}, ckpt_every_seg {a.ckpt_every_seg}, "
                     f"devices {ndev}, host {os.uname().nodename}, pid {os.getpid()}; "
                     f"{provenance_line(code_provenance())}\n")
        print(f"resumed from {ckpt_path}: segment {seg}, t = {a.t_start_ps + seg * seg_ps:.4f} ps", flush=True)
    else:
        (out / "config.json").write_text(json.dumps(cfg, indent=1, sort_keys=True))
        with open(out / "run_args.txt", "w") as fh:
            fh.write(f"{stamp} START  host {os.uname().nodename}, pid {os.getpid()}, devices {ndev}\n")
            fh.write(f"command: {' '.join(sys.argv)}\n")
            for k, v in sorted(vars(a).items()):
                fh.write(f"  {k} = {v}\n")
            fh.write(f"  E_max = {E_max}\n  parquet (resolved) = {cfg['parquet']}\n")
            fh.write(f"git Tmod_pyTDGL {HERE}: {git_rev(HERE)}\n")
            fh.write(f"code {provenance_line(code_provenance())}\n")
            rt = HERE.parent / "RISQTutorial"
            fh.write(f"git RISQTutorial {rt}: {git_rev(rt)}\n")
            try:
                import pyarrow.parquet as pq
                md = pq.read_schema(a.parquet).metadata or {}
                fh.write(f"parquet metadata: git_commit {md.get(b'git_commit', b'?').decode()}, git_dirty "
                         f"{md.get(b'git_dirty', b'?').decode()}, source_run {md.get(b'source_run', b'?').decode()}\n")
            except Exception as e:                                         # noqa: BLE001
                fh.write(f"parquet metadata: unreadable ({e})\n")
            fh.write(header + "\n")
        hit_cols = ("seg", "t_ps", "x_strip_nm", "y_strip_nm", "x_glob_nm", "y_local_nm", "E_meV", "N_split",
                    "Eq_meV", "Om_kTc", "E_kin")
        hit_tab = np.c_[seg_of, hits["t_ps"], hits["x_nm"], hits["y_nm"], hits["x_glob_nm"], hits["y_local_nm"],
                        hits["E_meV"], hits["N_split"], hits["Eq_meV"], Om, Ek]
        np.savetxt(out / "hits.csv", hit_tab, delimiter=",", header=",".join(hit_cols), comments="",
                   fmt=["%d"] + ["%.10g"] * (len(hit_cols) - 1))
        np.savez(out / "mesh.npz", sites=sites, triangles=S["device"].triangles, xi_nm=xi, inner=inner,
                 areas=S["areas"])
        write_ts(ts_path, [])
        # the bias alone (isothermal, as run_event.py), no hits
        n_settle = int(round(a.settle_ps / tau / a.dt))
        t1 = time.time()
        o = run_tdgl_scan_from_ops(jnp.asarray(S["solver"].psi_init), jnp.asarray(S["solver"].mu_init), jnp.ones(N),
                                   S["mub"], S["ops"], S["gamma"], S["u"], a.dt, n_settle,
                                   poisson_backend=S["backend"], max_substep_levels=3)
        psi, mu = o[0], o[1]
        state, t, seg, E_inj = eq, 0.0, 0, 0.0
        save_ckpt(out, S, psi, mu, state, t, seg, E_inj, cfg_hash, ndev)
        print(f"settle {a.settle_ps} ps ({n_settle} steps): {time.time() - t1:.0f} s; checkpoint at segment 0",
              flush=True)

    budget = 60.0 * a.wall_budget_min
    margin = 120.0                                                         # checkpoint + exit
    seg_times = []
    last_ckpt = seg
    ts_fh = open(ts_path, "a", newline="")
    tw = csv.writer(ts_fh)
    status = "done"
    while seg < n_seg_total:
        t_seg0 = time.time()
        sl = hits_of(seg)
        n_h = sl.stop - sl.start
        E_seg = float(hits["E_meV"][sl].sum() / 1e3)
        for c0 in range(sl.start, sl.stop, 256):                           # chunks: (hits x sites) temporaries
            c1 = min(c0 + 256, sl.stop)
            state = B.inject_phonons(km, state, sites, Om[c0:c1], Ek[c0:c1], xy[c0:c1], a.radius)
        res = run_coupled(psi, mu, S["mub"], S["ops"], km, state, gamma=S["gamma"], u=S["u"], dt=a.dt,
                          seg_steps=a.seg_steps, n_seg=1, t0=t, joule_eta=S["eta"], joule_mask=inner,
                          max_substep_levels=3, poisson_backend=S["backend"], stepper=S["stepper"])
        psi, mu, state, t = res[:4]
        seg += 1
        E_inj += E_seg
        # observables (as run_event.py's callback) + film energy
        p2 = np.asarray(jnp.abs(psi) ** 2)
        mnp = np.asarray(mu)
        gap = np.asarray(j_gaps(state.f))
        gi = np.where(inner, gap, np.inf)
        k = int(gi.argmin())
        Uqp, Uph = (float(x) for x in j_en(state.f, state.n))
        dt_w = time.time() - t_seg0
        row = (seg - 1, a.t_start_ps + seg * seg_ps, seg * seg_ps, n_h, E_seg, E_inj,
               (mnp[yp_band].mean() - mnp[ym_band].mean()) / V_normal, gi[k] / d_bath, sites[k, 0] * xi,
               sites[k, 1] * xi, float(p2[inner].min()), (Uqp - Uqp0) * e_unit_eV, (Uph - Uph0) * e_unit_eV, dt_w)
        tw.writerow([f"{v:.10g}" if isinstance(v, float) else v for v in row])
        ts_fh.flush()
        if a.snap_every and (seg - 1) % a.snap_every == 0:
            (out / "snaps").mkdir(exist_ok=True)
            np.savez(out / "snaps" / f"seg_{seg - 1:05d}.npz", psi2=p2.astype(np.float32),
                     gap=(gap / d_bath).astype(np.float32), t_ps=row[1])
        print(f"  seg {seg - 1:5d} t = {row[1]:8.4f} ps: {n_h:4d} hits {E_seg:8.4f} eV (cum {E_inj:.4f}), frac "
              f"{row[6]:+.3f}, min gap {row[7]:.4f} at ({row[8]:.0f}, {row[9]:.0f}) nm, min|psi|^2 {row[10]:.4f}, "
              f"U_qp {row[11]:.4f} U_ph {row[12]:.4f} eV, {dt_w:.1f} s", flush=True)
        seg_times.append(dt_w)
        if seg >= n_seg_total:
            break
        est = max(seg_times[-3:]) if len(seg_times) > 1 else seg_times[-1]
        elapsed = time.time() - t_wall0
        if stop_flag["sig"] is not None or elapsed + 1.2 * est + margin > budget:
            status = "paused"
            break
        if a.ckpt_every_seg and seg - last_ckpt >= a.ckpt_every_seg:
            save_ckpt(out, S, psi, mu, state, t, seg, E_inj, cfg_hash, ndev)
            last_ckpt = seg
    ts_fh.close()
    save_ckpt(out, S, psi, mu, state, t, seg, E_inj, cfg_hash, ndev)
    t_now = a.t_start_ps + seg * seg_ps
    wall = time.time() - t_wall0
    if status == "paused":
        why = f"signal {stop_flag['sig']}" if stop_flag["sig"] is not None else "wall budget"
        print(f"paused at t = {t_now:.4f} ps (segment {seg} of {n_seg_total}; {why}); wall {wall:.0f} s; "
              f"checkpoint {ckpt_path}. Re-run the same command to continue.", flush=True)
    else:
        print(f"done: t = {t_now:.4f} ps >= t_end {a.t_end_ps} ps (segment {seg}); wall {wall:.0f} s", flush=True)
    with open(out / "run_args.txt", "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {status.upper()} at seg {seg} (t = {t_now:.4f} ps), "
                 f"wall {wall:.0f} s\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
