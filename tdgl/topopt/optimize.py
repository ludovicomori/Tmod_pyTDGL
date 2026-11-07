"""
optimize.py — Phase 8: MMA optimizer loop
===========================================
Drives the differentiable pipeline with the method of moving asymptotes
(Svanberg 1987) via `mmapy` (github.com/arjendeetman/GCMMA-MMA-Python):

    minimize f0(x, beta)  subject to  g_i(x, beta) <= 0,  0 <= x <= 1

f0 and g_i are JAX functions of the full per-site design x and the
projection sharpness beta (traced, so beta continuation never
recompiles). Fixed sites (a `DesignDomain`) are removed from the MMA design
vector (pinning bounds with xmin = xmax degenerates MMA's asymptotes), and
the gradients are restricted to the free sites.

Each iteration is snapshotted cheaply (x, objective, constraints, beta,
change, timings) to an .npz. Nothing is plotted during the run;
`export_vtk` writes fields for ParaView afterwards.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from ..solver.jax_solver import JAX_AVAILABLE

if JAX_AVAILABLE:
    import jax
    import jax.numpy as jnp


@dataclass
class TopOptProblem:
    """objective(x, beta) -> scalar; constraints: each (x, beta) -> scalar,
    feasible when <= 0. `domain` (DesignDomain) marks fixed sites; they are
    not design variables. `forward_check(x, beta) -> str | None` (optional)
    runs outside jax.grad before each gradient and returns an error message
    if the forward solve is invalid — e.g. NaN in the scan history (dt too
    large)."""

    objective: Optional[Callable] = None
    constraints: Sequence[Callable] = ()
    n: int = 0
    domain: Optional[object] = None
    forward_check: Optional[Callable] = None
    names: Sequence[str] = field(default_factory=list)
    # Alternative to objective/constraints when several of them need the
    # same simulation: responses(x, beta) -> [f0, g_1, ..., g_m] from ONE
    # scan. Differentiated with jax.jacrev: one forward pass plus a
    # vectorized backward pass, instead of m + 1 full simulations.
    responses: Optional[Callable] = None
    n_constraints: int = 0
    # Optional per-iteration diagnostics: diagnostics(x, beta) -> {name: float}
    # (e.g. grayness, volume); recorded in history as "diag_<name>".
    diagnostics: Optional[Callable] = None


@dataclass
class MMAResult:
    x: np.ndarray            # final full design
    history: dict            # per-iteration arrays (see optimize_mma)
    converged: bool
    message: str


def _as_value_and_grad(fun):
    return jax.jit(jax.value_and_grad(fun))


def optimize_mma(
    problem: TopOptProblem,
    x0,
    *,
    betas: Sequence[float] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
    max_iter_per_beta: int = 40,
    change_tol: float = 1e-3,
    move: float = 0.2,
    c_penalty: float = 1e3,
    objective_scale: Optional[float] = None,
    snapshot_path: Optional[str | Path] = None,
    resume: bool = False,
    verbose: bool = True,
) -> MMAResult:
    """Run MMA with beta continuation.

    resume: continue from `snapshot_path` if it exists. The snapshot holds
        the full MMA state (iterates, asymptotes, beta stage, objective
        scale), so a resumed run continues exactly as the uninterrupted run
        would — for long runs that exceed a job time limit, or crashed.

    For each beta in `betas`: iterate until max |dx| < change_tol or
    `max_iter_per_beta` iterations, then move on to the next beta (the last
    beta ends the run). Standard MMA settings: a0 = 1, a = 0, c = c_penalty,
    d = 0, move limit `move`.

    objective_scale: MMA is scale-sensitive (Svanberg recommends f0 of order
        1-100); f0 is multiplied by this before it's passed to mmasub. None
        (default) picks 10 / |f0| at the first iteration. On an O(0.1)
        objective, leaving it unscaled made MMA crawl (200 iterations to a
        1.5e-4 gap on a convex test problem).

    history keys: f0 (unscaled), g (iters x m), beta, change, time_s, x (iters x n).
    """
    from mmapy import mmasub

    n = problem.n
    domain = problem.domain
    free = np.ones(n, bool) if domain is None else np.asarray(domain.free)
    nf = int(free.sum())

    if problem.responses is not None:
        m = problem.n_constraints

        def with_aux(x, beta):
            r = problem.responses(x, beta)
            return r, r

        jac_fn = jax.jit(jax.jacrev(with_aux, has_aux=True))

        def evaluate(xj, beta):
            J, r = jac_fn(xj, beta)
            return r[0], J[0], [(r[k], J[k]) for k in range(1, m + 1)]
    else:
        m = len(problem.constraints)
        f0_vg = _as_value_and_grad(problem.objective)
        g_vgs = [_as_value_and_grad(g) for g in problem.constraints]

        def evaluate(xj, beta):
            f0, df = f0_vg(xj, beta)
            return f0, df, [vg(xj, beta) for vg in g_vgs]

    # np.array (not asarray): JAX-backed arrays convert read-only.
    x_full = np.array(domain.apply(jnp.asarray(x0)) if domain is not None else x0, dtype=float)
    xmin, xmax = np.zeros((nf, 1)), np.ones((nf, 1))
    a0, a = 1.0, np.zeros((m, 1))
    c, d = c_penalty * np.ones((m, 1)), np.zeros((m, 1))

    # Optimizer state: everything needed to continue a run bit-for-bit.
    state = dict(xval=x_full[free][:, None], xold1=x_full[free][:, None].copy(),
                 xold2=x_full[free][:, None].copy(), low=xmin.copy(), upp=xmax.copy(),
                 k_total=0, bi=0, it=0, scale=objective_scale)
    hist = {k: [] for k in ("f0", "g", "beta", "change", "time_s", "x")}
    converged, message = False, "iteration cap reached"

    if resume and snapshot_path is not None and Path(snapshot_path).exists():
        saved = dict(np.load(snapshot_path))
        for k in ("xval", "xold1", "xold2", "low", "upp"):
            state[k] = saved[f"state_{k}"]
        state["k_total"], state["bi"], state["it"] = (int(saved[f"state_{k}"]) for k in ("k_total", "bi", "it"))
        state["scale"] = float(saved["state_scale"]) or None  # 0.0 = not chosen yet
        for k in list(saved):
            if not k.startswith("state_") and k != "free":
                hist[k] = list(saved[k])
        if verbose:
            print(f"  resumed from {snapshot_path}: {state['k_total']} iterations done, "
                  f"beta stage {state['bi'] + 1}/{len(betas)}", flush=True)

    def save():
        # Write-then-rename so a reader (e.g. a monitoring script) never sees
        # a half-written file — a plain np.savez raced with readers.
        if snapshot_path is not None:
            final = Path(snapshot_path)
            tmp = final.with_name(final.name + ".tmp.npz")
            st = {f"state_{k}": np.asarray(0.0 if v is None else v) for k, v in state.items()}
            np.savez(tmp, free=free, **st, **{k: np.asarray(v) for k, v in hist.items()})
            os.replace(tmp, final)

    while state["bi"] < len(betas):
        beta = betas[state["bi"]]
        stage_done = False
        while state["it"] < max_iter_per_beta:
            t0 = time.perf_counter()
            # Counters advance only once the iteration completes, so an
            # interrupted iteration is redone on resume, not skipped.
            k_total, xval = state["k_total"] + 1, state["xval"]
            objective_scale = state["scale"]
            x_full[free] = xval[:, 0]
            xj = jnp.asarray(x_full)
            if problem.forward_check is not None:
                err = problem.forward_check(xj, beta)
                if err:
                    save()
                    return MMAResult(x_full.copy(), hist, False, f"forward check failed: {err}")
            f0, df, gs = evaluate(xj, beta)
            if objective_scale is None:
                objective_scale = state["scale"] = 10.0 / max(abs(float(f0)), 1e-12)
            f0val = float(f0) * objective_scale
            df0dx = np.asarray(df)[free][:, None] * objective_scale
            fval = np.array([[float(g)] for g, _ in gs]).reshape(m, 1)
            dfdx = np.array([np.asarray(dg)[free] for _, dg in gs]).reshape(m, nf)

            xmma, *_rest, low, upp = mmasub(
                m, nf, k_total, xval, xmin, xmax, state["xold1"], state["xold2"],
                f0val, df0dx, fval, dfdx, state["low"], state["upp"], a0, a, c, d, move=move,
            )
            state["xold2"], state["xold1"] = state["xold1"], xval.copy()
            state["low"], state["upp"] = low, upp
            change = float(np.abs(xmma - xval).max())
            state["xval"] = xmma
            state["k_total"], state["it"] = k_total, state["it"] + 1

            if problem.diagnostics is not None:
                for name, value in problem.diagnostics(xj, beta).items():
                    hist.setdefault(f"diag_{name}", []).append(float(value))
            hist["f0"].append(f0val / objective_scale); hist["g"].append(fval[:, 0].copy())
            hist["beta"].append(beta); hist["change"].append(change)
            hist["time_s"].append(time.perf_counter() - t0)
            hist["x"].append(x_full.copy())
            save()
            if verbose:
                gtxt = " ".join(f"{v:+.3e}" for v in fval[:, 0])
                if problem.diagnostics is not None:
                    gtxt += "] [" + " ".join(f"{k[5:]} {v[-1]:.3f}" for k, v in hist.items()
                                             if k.startswith("diag_"))
                print(f"  it {k_total:4d}  beta {beta:5.1f}  f0 {hist['f0'][-1]:.6e}  g [{gtxt}]  "
                      f"change {change:.2e}  ({hist['time_s'][-1]:.1f}s)", flush=True)
            if change < change_tol:
                if state["bi"] == len(betas) - 1:
                    converged, message = True, f"converged (max |dx| < {change_tol})"
                stage_done = True
                break
        state["bi"] += 1
        state["it"] = 0
        save()
        if stage_done and converged:
            break

    x_full[free] = state["xval"][:, 0]
    save()
    return MMAResult(x_full.copy(), hist, converged, message)


def export_vtk(path, mesh, point_fields: dict):
    """Write a legacy-VTK unstructured triangle grid with per-site fields,
    for ParaView. `mesh` is a tdgl Mesh (sites, elements); fields are arrays
    over the sites (complex values are written as their magnitude)."""
    sites = np.asarray(mesh.sites)
    tri = np.asarray(mesh.elements)
    lines = ["# vtk DataFile Version 3.0", "tdgl topopt", "ASCII", "DATASET UNSTRUCTURED_GRID",
             f"POINTS {len(sites)} double"]
    lines += [f"{x:.9g} {y:.9g} 0" for x, y in sites]
    lines.append(f"CELLS {len(tri)} {4 * len(tri)}")
    lines += [f"3 {a} {b} {c}" for a, b, c in tri]
    lines.append(f"CELL_TYPES {len(tri)}")
    lines += ["5"] * len(tri)
    lines.append(f"POINT_DATA {len(sites)}")
    for name, values in point_fields.items():
        v = np.asarray(values)
        v = np.abs(v) if np.iscomplexobj(v) else v
        lines += [f"SCALARS {name} double 1", "LOOKUP_TABLE default"]
        lines += [f"{float(t):.9g}" for t in v]
    Path(path).write_text("\n".join(lines) + "\n")
