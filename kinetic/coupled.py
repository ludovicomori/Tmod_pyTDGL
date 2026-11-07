"""
coupled.py — the spatial kinetic model driving TDGL (KINETIC_ROADMAP K4)
========================================================================
A segment loop around the unmodified solver, the same structure as the 2T
animations (examples/detector/animate_2t.py):

  1. eps per site from the kinetic state (kinetic on the wire, eps_oxide elsewhere)
  2. TDGL for `seg_steps` steps with that eps  (tdgl.solver.jax_solver.run_tdgl_scan_from_ops)
  3. Joule power of the new mu (tdgl.thermal.model.joule_power_density, the 2T definition)
  4. kinetic step(s) over the same time with that power and any deposit in the window

eps is held for one segment (explicit coupling); its error is checked by halving
the segment (examples/kinetic, benchmarks/kinetic_bench.py). Nothing in tdgl/ is modified.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from . import spatial as SP


def run_coupled(psi, mu, mu_boundary, jax_ops, km: SP.KineticMesh, state: SP.SpatialState, *,
                gamma: float, u: float, dt: float, seg_steps: int, n_seg: int, operator_data=None,
                joule_eta=0.0, joule_mask=None, loads: Sequence[Tuple[float, np.ndarray]] = (),
                spectrum="athermal", E0=8.0, width=1.0, kin_substeps: int = 1, t0: float = 0.0,
                eps_oxide=1.0, max_substep_levels: int = 0, stepper=None,
                callback: Optional[Callable] = None, stop: Optional[Callable] = None,
                circuit=None, s0: float = 1.0, poisson_backend: str = "klujax",
                charge=None, phi0=None, tdgl: str = "pytdgl"):
    """Run n_seg segments of seg_steps TDGL steps each, coupled to the kinetic model.

    loads: (t_inject, q) with q the energy density per site in 2T units (c T_b per xi^2, as
    GaussianHotspot.energy * spatial); injected (electron channel) in the segment containing t_inject.
    joule_eta: the 2T eta (Joule power in 2T units is eta P_J); joule_mask (N,): where it heats (wire).
    circuit: a tdgl.circuit.CircuitCoupling (two-way readout: the wire current fraction s = I_w / I_b is a
    state of the scan, the bias is scaled by s, and s follows L ds/dt = R (1 - s) - V); s is carried from
    segment to segment, starting at s0. The heating then uses the reduced current automatically.
    callback(t, psi, mu, state, eps[, s, V]): after each segment (s, V: the circuit's wire-current fraction and
    device voltage at the end of the segment, only with a circuit). stop(t, psi, mu, state) -> True ends.
    poisson_backend: the TDGL Poisson solver, "klujax" (CPU only) or "cg" (needed on a GPU).
    charge: optional kinetic.charge.ChargeMode — the charge imbalance Phi = mu_n - mu_p on the wire, driven by
    the conversion div J_s of each segment (charge.charge_step), and felt by psi as the phase factor exp(i Phi T)
    after the segment (charge.phase_rotate); phi0: its initial wire values (default 0). The callback then also
    gets phi= (wire values) as a keyword.
    tdgl: "pytdgl" (default, unchanged) or "modified": Vodolazov's modified TDGL (kinetic.vodolazov), valid at
    all T, driven per wire site by t = T_e / T_c: from the heat model's electrons when the stepper is
    kinetic.vodolazov_heat's (it has wants_delta), else from the kinetic gap, t = t_from_gap(Delta[f] / Delta_b).
    Oxide sites stay at T_b. The callback's eps is then the GL-equivalent 2 T_b / t - 1 (for plotting).
    A kinetic.vodolazov_heat stepper is also handed the gap TDGL has (|Delta| from |psi|) every segment.
    Returns (psi, mu, state, t), and s as a fifth element with a circuit; with charge, Phi (wire values) last."""
    from tdgl.solver.jax_solver import run_tdgl_scan_from_ops
    from tdgl.thermal.model import joule_power_density
    from . import charge as CH
    step = stepper or SP.make_stepper(km)
    nw = km.wire_idx.shape[0]
    N = km.areas.shape[0]
    two_temp = getattr(step, "wants_delta", False)
    T_b = km.p.T_b
    if tdgl == "modified":
        from . import vodolazov as VZ
        if charge is not None:
            raise NotImplementedError("the modified TDGL runs without the charge mode for now")
        if circuit is not None:
            # the circuit at the segment level: the terminal bias scaled by s for the segment, the device voltage
            # between the probes after it, s advanced implicitly over the segment (tdgl.circuit.circuit_step).
            # With L~ = 0 and R~ from the line's 2 Z0 this is the meander as seen by the hotspot before any
            # reflection returns: I_w = I_b - V / 2 Z0
            from tdgl.circuit import circuit_step
        VO = VZ.VodolazovOps(jax_ops, operator_data)
        if not two_temp:
            d_b0 = float(SP.gaps(km, SP.equilibrium(km).f)[0])
    elif tdgl != "pytdgl":
        raise ValueError(f"tdgl must be 'pytdgl' or 'modified', not {tdgl!r}")
    if two_temp:
        from . import vodolazov_heat as VH
        eps0 = 1.0 / T_b - 1.0 if km.eps0 is None else km.eps0
        x_b = 1.74 * np.sqrt(max(1.0 / T_b - 1.0, 0.0))
        d_bath = 1.76 * np.tanh(x_b)                             # the interpolated gap at the bath, k_B T_c

        def gap_of_psi(psi):
            ap = jnp.abs(psi)[km.wire_idx]
            if tdgl == "modified":
                return VH.gap_from_psi(ap)
            return d_bath * ap / np.sqrt(eps0)                   # pyTDGL: |psi|_eq = sqrt(eps0) at the bath
    phi = None
    if charge is not None:
        phi = jnp.zeros(nw) if phi0 is None else jnp.asarray(phi0, float)
        d_b = float(SP.gaps(km, state.f).max()) if charge.gap_scaling else None
    eps_fn = jax.jit(lambda f: SP.epsilon_sites(km, f, eps_oxide))
    jmask = jnp.ones(km.areas.shape[0]) if joule_mask is None else jnp.asarray(joule_mask, float)
    mub = jnp.asarray(mu_boundary)
    T = seg_steps * dt
    t = t0
    s, V = float(s0), 0.0
    for _ in range(n_seg):
        if two_temp:
            t_w = state.Te
        elif tdgl == "modified":
            t_w = VZ.t_from_gap(SP.gaps(km, state.f) / d_b0, T_b)
        if tdgl == "modified":
            t_sites = jnp.full(N, T_b).at[km.wire_idx].set(t_w)
            eps = 2.0 * T_b / t_sites - 1.0
            psi, mu, _ = VZ.run(VO, psi, mu, t_sites, mub if circuit is None else mub * s, u, dt, seg_steps,
                                backend=poisson_backend)
            if circuit is not None:
                V = float(jnp.dot(circuit.probe_a, mu) - jnp.dot(circuit.probe_b, mu))
                s = float(circuit_step(circuit, s, V, T))
        else:
            if two_temp:
                eps = jnp.full(N, eps_oxide).at[km.wire_idx].set((1.0 + eps0) * T_b / t_w - 1.0)
            else:
                eps = eps_fn(state.f)
            out = run_tdgl_scan_from_ops(psi, mu, eps, mub, jax_ops, gamma, u, dt, seg_steps,
                                         operator_data=operator_data, max_substep_levels=max_substep_levels,
                                         circuit=None if circuit is None else circuit._replace(s0=s),
                                         poisson_backend=poisson_backend)
            psi, mu = out[0], out[1]
        if circuit is not None and tdgl == "pytdgl":
            s, V = float(out[-2][-1]), float(out[-1][-1])
        if charge is not None:
            src = CH.div_supercurrent(jax_ops, psi, operator_data)[km.wire_idx]
            delta_w = SP.gaps(km, state.f) if charge.gap_scaling else None
            phi = CH.charge_step(km, phi, src, T, charge, delta_w=delta_w, d_b=d_b)
            psi = CH.phase_rotate(psi, jnp.zeros(psi.shape[0]).at[km.wire_idx].set(phi), T)
        P_w = None
        if joule_eta:
            P = joule_eta * joule_power_density(mu, jax_ops, operator_data) * jmask
            P_w = km.energy_unit * P[km.wire_idx]
        q = None
        for ti, qi in loads:
            if t <= ti < t + T:
                q = km.energy_unit * jnp.asarray(qi) if q is None else q + km.energy_unit * jnp.asarray(qi)
        h = T / kin_substeps
        extra = dict(delta_w=gap_of_psi(psi)) if two_temp else {}
        for k in range(kin_substeps):
            state = step(state, h, q=q if k == 0 else None, P_w=P_w, spectrum=spectrum, E0=E0, width=width,
                         **extra)
        t += T
        if callback is not None:
            kw = {} if charge is None else dict(phi=phi)
            if circuit is None:
                callback(t, psi, mu, state, eps, **kw)
            else:
                callback(t, psi, mu, state, eps, s, V, **kw)
        if stop is not None and stop(t, psi, mu, state):
            break
    res = (psi, mu, state, t) if circuit is None else (psi, mu, state, t, s)
    return res if charge is None else res + (phi,)
