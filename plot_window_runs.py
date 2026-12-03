"""Plots for modified-TDGL (Vodolazov 2T) window runs of a WSi microwire hit by
G4CMP phonons/electrons.  Logic only; config + calls live in
plot_window_runs.ipynb.

Inputs per run directory (written by run_window.py):
  timeseries.csv           one row per 0.3725 ps segment
  snaps/seg_XXXXX.npz      psi2, gap, Te, Tph per mesh site (Te/Tph in units of Tc), t_ps
  mesh.npz                 sites (units of xi), triangles, xi_nm, inner, areas

Needs only numpy + matplotlib (+ pillow for the GIF).
"""
import glob
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

# Palette: reference categorical slots 1 (blue) and 2 (orange); grey for the control.
COLORS = {"phonon": "#2a78d6", "electron": "#eb6834", "equilibrated": "#2e9e5b", "nohits": "#8a8984"}
LINESTYLES = {9.0: "-", 8.5: (0, (5, 2.5))}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"

STYLE = {
    "font.size": 9,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


# --------------------------------------------------------------------------- loading
def run_label(name):
    """Return (deposit, bias_uA, label) parsed from a run directory name: the new layout (e.g. phonon_9uA_1ns,
    nohits_9uA) or the old long names (..._phonon_ib9p0_mesh2)."""
    toks = name.split("_")
    dep = "other"
    for d in ("nohits", "phonon", "electron", "equilibrated"):
        if d in toks:
            dep = d
            break
    bias = None
    for tok in toks:
        if tok.startswith("ib") and "p" in tok:
            bias = float(tok[2:].replace("p", "."))
        elif tok.endswith("uA") and tok[:-2].replace("p", "").isdigit():
            bias = float(tok[:-2].replace("p", "."))
    lab = ("no-hit control" if dep == "nohits" else f"{dep} deposit") + (f", {bias:g} µA" if bias else "")
    return dep, bias, lab


def load_timeseries(run_dir):
    return np.genfromtxt(os.path.join(run_dir, "timeseries.csv"), delimiter=",", names=True)


def load_mesh(run_dir):
    m = np.load(os.path.join(run_dir, "mesh.npz"))
    return {k: m[k] for k in m.files}


def snap_files(run_dir, every=1):
    return sorted(glob.glob(os.path.join(run_dir, "snaps", "seg_*.npz")))[::every]


def load_snap(path):
    s = np.load(path)
    return {k: s[k] for k in s.files}


def make_triangulation(mesh):
    xi = float(mesh["xi_nm"])
    x, y = mesh["sites"].T * xi
    return mtri.Triangulation(x, y, mesh["triangles"])


def face_values(mesh, v):
    """Per-triangle value = mean of its three vertex values (flat shading)."""
    return v[mesh["triangles"]].mean(axis=1)


# --------------------------------------------------------------------------- metrics
def normal_width_series(run_dir, every=4, band_xi=2.0, contact_excl_xi=12.0,
                        thresh_rel=0.1, full_width=0.95):
    """Normal-width fraction vs time.

    For each snapshot: sites with psi2 < thresh_rel * psi2_ref are normal, where
    psi2_ref is the median interior psi2 of the *first* snapshot (the
    pre-hit superconducting state; a per-snapshot median collapses to ~0 once
    most of the window is normal).  The interior (y more than contact_excl_xi
    from either contact) is cut into bands of band_xi along y; in each band the
    area-weighted fraction of normal sites is the 'normal width fraction'.  The
    returned value is the max over bands.

    Returns dict(t_ps, wfrac, y_band_nm, t_full) where t_full is the first time
    wfrac >= full_width (NaN if never).
    """
    mesh = load_mesh(run_dir)
    xi = float(mesh["xi_nm"])
    x, y = mesh["sites"].T
    area = mesh["areas"]
    ymax = y.max()
    interior = (y > contact_excl_xi) & (y < ymax - contact_excl_xi)
    edges = np.arange(contact_excl_xi, ymax - contact_excl_xi + 1e-9, band_xi)
    band = np.digitize(y, edges) - 1
    nb = len(edges) - 1
    ok = interior & (band >= 0) & (band < nb)
    b, a = band[ok], area[ok]
    a_band = np.bincount(b, weights=a, minlength=nb)

    files = snap_files(run_dir, every)
    psi_ref = np.median(load_snap(snap_files(run_dir)[0])["psi2"][ok])
    t, w, yb = [], [], []
    for f in files:
        s = load_snap(f)
        normal = s["psi2"][ok] < thresh_rel * psi_ref
        frac_b = np.bincount(b, weights=a * normal, minlength=nb) / np.maximum(a_band, 1e-30)
        i = int(np.argmax(frac_b))
        t.append(float(s["t_ps"]))
        w.append(frac_b[i])
        yb.append(0.5 * (edges[i] + edges[i + 1]) * xi)
    t, w = np.array(t), np.array(w)
    hit = np.nonzero(w >= full_width)[0]
    return {"t_ps": t, "wfrac": w, "y_band_nm": np.array(yb),
            "t_full": t[hit[0]] if len(hit) else np.nan, "psi2_ref": psi_ref}


def first_crossing(t, v, thr):
    i = np.nonzero(v >= thr)[0]
    return t[i[0]] if len(i) else np.nan


# --------------------------------------------------------------------------- plot 1
def plot_timeseries(runs, out_png, tmin=6.5, tmax=150.0, Tc=1.85, click=0.1,
                    every=4, full_width=0.95):
    """runs: list of run directories.  Writes 4 stacked panels; returns summary dict."""
    summary = {}
    with mpl.rc_context(STYLE):
        fig, ax = plt.subplots(4, 1, figsize=(7.5, 10), sharex=True,
                               gridspec_kw={"height_ratios": [1, 1, 1, 1.15]})
        inj_drawn = False
        for rd in runs:
            name = os.path.basename(rd.rstrip("/"))
            dep, bias, lab = run_label(name)
            c = COLORS.get(dep, INK2)
            ls = LINESTYLES.get(bias, "-")
            ts = load_timeseries(rd)
            t = ts["t_ps"]
            nw = normal_width_series(rd, every=every, full_width=full_width)
            t_click = first_crossing(t, ts["frac"], click)
            summary[name] = {"t_click_ps": t_click, "t_full_width_ps": nw["t_full"],
                             "frac_end": ts["frac"][-1], "E_inj_end_eV": ts["E_inj_eV"][-1],
                             "E_joule_end_eV": ts["E_joule_eV"][-1], "E_esc_end_eV": ts["E_esc_eV"][-1],
                             "Te_max_peak_K": ts["Te_max_K"].max(),
                             "resid_end_eV": ts["resid_eV"][-1], "psi2_ref": nw["psi2_ref"]}
            zorder = 2 if dep == "nohits" else 3
            ax[0].plot(t, ts["frac"], color=c, ls=ls, label=lab, zorder=zorder)
            ax[1].plot(nw["t_ps"], nw["wfrac"], color=c, ls=ls, zorder=zorder)
            ax[2].plot(t, ts["Tph_max_K"], color=c, ls=ls, lw=1.0, alpha=0.4, zorder=zorder)
            ax[2].plot(t, ts["Te_max_K"], color=c, ls=ls, zorder=zorder)
            if np.isfinite(nw["t_full"]):
                for a in ax[:2]:
                    a.axvline(nw["t_full"], color=c, ls=ls, lw=0.9, alpha=0.7)
                ax[1].plot(nw["t_full"], full_width, "o", ms=6, color=c,
                           mec="white", mew=1.5, zorder=5)
            if dep != "nohits":
                if not inj_drawn:
                    ax[3].plot(t, ts["E_inj_eV"], color=INK, lw=2.0, label="injected (all impact runs)")
                    inj_drawn = True
                ax[3].plot(t, ts["E_joule_eV"], color=c, ls=ls)
                ax[3].plot(t, ts["E_esc_eV"], color=c, ls=ls, lw=1.0, alpha=0.5)
            else:
                ax[3].plot(t, np.clip(ts["E_joule_eV"], 1e-4, None), color=c, ls=ls)

        ax[0].axhline(click, color=INK2, lw=0.9, ls=":")
        ax[0].text(tmin + 1, click + 0.02, f"click threshold {click:g}", color=INK2, fontsize=8)
        ax[0].set_ylabel("voltage fraction  frac")
        ax[0].set_ylim(-0.03, 1.08)
        ax[0].set_title("(a) voltage fraction  (vertical lines: normal region spans full width)",
                        loc="left")
        ax[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=8)

        ax[1].axhline(full_width, color=INK2, lw=0.9, ls=":")
        ax[1].set_ylabel("normal width fraction")
        ax[1].set_ylim(-0.03, 1.05)
        ax[1].set_title(f"(b) most-normal 2-ξ band: fraction of width with |ψ|² < 10% of pre-hit median"
                        f"  (dot: ≥ {full_width:.0%})", loc="left", fontsize=9)

        ax[2].axhline(Tc, color=INK2, lw=0.9, ls=":")
        ax[2].text(tmax - 1, Tc + 0.3, f"Tc = {Tc} K", color=INK2, fontsize=8, ha="right")
        ax[2].set_ylabel("max temperature (K)")
        ax[2].set_title("(c) Te max (solid) and Tph max (light)", loc="left")

        ax[3].set_yscale("log")
        ax[3].set_ylim(1e-3, None)
        ax[3].set_ylabel("cumulative energy (eV)")
        ax[3].set_xlabel("time (ps)")
        ax[3].set_title("(d) cumulative energy: injected (black), Joule (solid), escaped to substrate (light)",
                        loc="left", fontsize=9)
        h = [Line2D([], [], color=INK, lw=2, label="injected"),
             Line2D([], [], color=INK2, lw=1.6, label="Joule heating"),
             Line2D([], [], color=INK2, lw=1.0, alpha=0.5, label="escaped")]
        ax[3].legend(handles=h, loc="lower right", fontsize=8)
        ax[3].set_xlim(tmin, tmax)
        fig.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
    return summary


# --------------------------------------------------------------------------- plot 2
def _nearest_snap(run_dir, t_target):
    files = snap_files(run_dir)
    ts = load_timeseries(run_dir)
    i = int(np.argmin(np.abs(ts["t_ps"] - t_target)))
    i = min(i, len(files) - 1)
    return files[i]


def _current_arrow(ax, tri):
    x0 = tri.x.max() + 0.04 * (tri.x.max() - tri.x.min())
    ax.annotate("", xy=(x0, tri.y.max() * 0.8), xytext=(x0, tri.y.max() * 0.2),
                xycoords="data", annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    ax.text(x0 + 25, tri.y.max() * 0.5, "I", color=INK2, fontsize=9, va="center",
            clip_on=False)


def plot_psi_maps(run_dir, out_png, times=(50, 80, 100, 120), Tc=1.85, Te_max=None):
    mesh = load_mesh(run_dir)
    tri = make_triangulation(mesh)
    snaps = [load_snap(_nearest_snap(run_dir, t)) for t in times]
    Te_all = [s["Te"] * Tc for s in snaps]
    vmaxT = Te_max or np.ceil(max(v.max() for v in Te_all))
    # Te colormap: sequential, with Tc marked on the colorbar
    with mpl.rc_context({**STYLE, "axes.grid": False}):
        n = len(times)
        fig, ax = plt.subplots(2, n, figsize=(2.6 * n + 1.4, 4.6), sharex=True, sharey=True,
                               constrained_layout=True)
        for j, s in enumerate(snaps):
            fv = face_values(mesh, s["psi2"])
            p = ax[0, j].tripcolor(tri, facecolors=fv, cmap="viridis", vmin=0, vmax=0.9,
                                   rasterized=True)
            ft = face_values(mesh, s["Te"] * Tc)
            q = ax[1, j].tripcolor(tri, facecolors=ft, cmap="inferno", vmin=0.8, vmax=vmaxT,
                                   rasterized=True)
            ax[1, j].tricontour(tri, s["Te"] * Tc, levels=[Tc], colors="white",
                                linewidths=0.7, linestyles="--")
            ax[0, j].set_title(f"t = {float(s['t_ps']):.1f} ps")
            for a in ax[:, j]:
                a.set_aspect("equal")
            ax[1, j].set_xlabel("x across strip (nm)")
        ax[0, 0].set_ylabel("y along current (nm)")
        ax[1, 0].set_ylabel("y along current (nm)")
        for a in ax[:, -1]:
            _current_arrow(a, tri)
        cb = fig.colorbar(p, ax=ax[0, :], shrink=0.9, pad=0.04)
        cb.set_label("|ψ|²")
        cb2 = fig.colorbar(q, ax=ax[1, :], shrink=0.9, pad=0.04)
        cb2.set_label("Te (K)")
        cb2.ax.axhline(Tc, color="white", lw=1.5, ls="--")
        fig.suptitle(os.path.basename(run_dir.rstrip("/"))
                     + "   (contacts at y = 0 and 1000 nm; white dashed contour / colorbar line: Te = Tc)",
                     fontsize=9, color=INK2)
        fig.savefig(out_png, dpi=150)
        plt.close(fig)


# --------------------------------------------------------------------------- plot 3
def make_gif(run_dir, out_gif, every=5, tmin=6.5, tmax=150.0, fps=9, dpi=80,
             Tc=1.85, Te_vmax=9.0):
    mesh = load_mesh(run_dir)
    tri = make_triangulation(mesh)
    ts = load_timeseries(run_dir)
    files = snap_files(run_dir)
    idx = [i for i in range(0, len(files), every) if tmin <= ts["t_ps"][min(i, len(ts) - 1)] <= tmax]
    if idx[-1] != len(files) - 1:
        idx.append(len(files) - 1)

    with mpl.rc_context({**STYLE, "axes.grid": False}):
        fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.9), sharey=True, constrained_layout=True)
        s0 = load_snap(files[idx[0]])
        p = ax[0].tripcolor(tri, facecolors=face_values(mesh, s0["psi2"]), cmap="viridis",
                            vmin=0, vmax=0.9)
        q = ax[1].tripcolor(tri, facecolors=face_values(mesh, s0["Te"] * Tc), cmap="inferno",
                            vmin=0.8, vmax=Te_vmax)
        for a, ttl in zip(ax, ["|ψ|²", "Te (K), colorbar line = Tc"]):
            a.set_aspect("equal")
            a.set_xlabel("x across strip (nm)")
            a.set_title(ttl, fontsize=9)
        ax[0].set_ylabel("y along current (nm)")
        fig.colorbar(p, ax=ax[0], shrink=0.85)
        cb = fig.colorbar(q, ax=ax[1], shrink=0.85)
        cb.ax.axhline(Tc, color="white", lw=1.5, ls="--")
        _current_arrow(ax[1], tri)
        title = fig.suptitle("")
        _, _, lab = run_label(os.path.basename(run_dir.rstrip("/")))

        def update(k):
            i = idx[k]
            s = load_snap(files[i])
            p.set_array(face_values(mesh, s["psi2"]))
            q.set_array(face_values(mesh, s["Te"] * Tc))
            r = min(i, len(ts) - 1)
            title.set_text(f"{lab}    t = {float(s['t_ps']):6.1f} ps    "
                           f"E_inj = {ts['E_inj_eV'][r]:5.1f} eV    frac = {ts['frac'][r]:.3f}")
            return p, q, title

        anim = FuncAnimation(fig, update, frames=len(idx), blit=False)
        anim.save(out_gif, writer=PillowWriter(fps=fps), dpi=dpi)
        plt.close(fig)
    return os.path.getsize(out_gif) / 1e6, len(idx)
