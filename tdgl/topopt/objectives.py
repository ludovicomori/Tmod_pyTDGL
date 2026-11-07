"""
objectives.py — Phase 6.5 / 7: volume and current-crowding
=============================================================
Pure-JAX scalar functions of the design and of the scan output, for use
inside `jax.value_and_grad`. Both void models are supported: pass the
`operator_data` from `material.density_to_material` (None for normal metal)
so currents are computed with the same weighted operators the scan used.

MMA-style constraints are expressed as g(x) <= 0.
"""

from __future__ import annotations

from typing import Optional

from ..solver.jax_solver import JAX_AVAILABLE, OperatorData

if JAX_AVAILABLE:
    import jax.numpy as jnp
    from jax.experimental.sparse import BCOO
    from jax.scipy.special import logsumexp


AGGREGATIONS = ("mean", "pnorm", "ks")


def aggregate(values, weights=None, *, method: str = "mean", p: float = 8.0,
              ks_rho: float = 20.0, floor: float = 1e-12):
    """Weighted aggregation of a local quantity into one scalar.

    Averages hide hot spots; these let the most relevant locations dominate:

    "mean":  sum(w v) / sum(w).
    "pnorm": weighted p-mean (sum(w v^p) / sum(w))^(1/p), for v >= 0.
             p -> +inf approaches max(v) (soft max, e.g. peak current);
             p -> -inf approaches min(v) (soft min, e.g. weakest |psi|^2;
             v is floored at `floor` so v^p stays finite).
             Always between min(v) and max(v); p=1 is the mean.
    "ks":    Kreisselmeier-Steinhauser, (1/rho) log(sum(w exp(rho v)) / sum(w)).
             rho > 0: soft max, rho < 0: soft min. Scale-dependent: keep
             v O(1) (normalize first) and pick |rho| ~ 10-50.

    weights: e.g. site areas or edge measures times a region mask (a mask
    restricts the aggregate to the region that matters). None = uniform.
    """
    w = jnp.ones_like(values) if weights is None else weights
    w = w / jnp.sum(w)
    if method == "mean":
        return jnp.sum(w * values)
    if method == "pnorm":
        # Zero-weight (masked) entries must not reach the power: e.g. pinned
        # psi = 0 terminal sites floor to 1e-12, and (1e-12)**p overflows for
        # p <~ -26, making 0 * inf = NaN. Substituting 1 before the power
        # (not masking after it) keeps both the value and the gradient finite.
        v = jnp.where(w > 0, values, 1.0)
        v = jnp.maximum(v, floor) if p < 0 else v
        return jnp.sum(w * v**p) ** (1.0 / p)
    if method == "ks":
        return logsumexp(ks_rho * values, b=w) / ks_rho
    raise ValueError(f"Unknown aggregation {method!r}; expected one of {AGGREGATIONS}.")


def volume_fraction(x_proj, areas):
    """Area-weighted material fraction sum(a x) / sum(a), in [0, 1]."""
    return jnp.sum(areas * x_proj) / jnp.sum(areas)


def grayness(x_proj, areas):
    """Measure of non-discreteness M_nd = 4 <x (1 - x)>_area (Sigmund 2007):
    0 for a black-and-white design, 1 if every site is 0.5. Report it; a
    final design should be near 0 (a few % from the projected interfaces)."""
    return 4.0 * jnp.sum(areas * x_proj * (1.0 - x_proj)) / jnp.sum(areas)


def volume_constraint(x_proj, areas, volume_max: float):
    """MMA-form constraint, feasible when <= 0: volume_fraction / volume_max - 1."""
    return volume_fraction(x_proj, areas) / volume_max - 1.0


def edge_currents(psi, mu, jax_ops, operator_data: Optional[OperatorData] = None):
    """Supercurrent and normal current on each edge (component along the
    edge, dimensionless; dA/dt = 0 as in the scan path), using the given
    (possibly vacuum-weighted) operators.

    Returns (j_s, j_n), each float64 (N_edges,).
    """
    d = jax_ops.operator_data() if operator_data is None else operator_data
    psi_grad = BCOO((d.psi_grad_data, jax_ops.psi_gradient_bcoo.indices),
                    shape=jax_ops.psi_gradient_bcoo.shape)
    mu_grad = BCOO((d.mu_grad_data, jax_ops.mu_gradient_bcoo.indices),
                   shape=jax_ops.mu_gradient_bcoo.shape)
    j_s = (psi.conjugate()[jax_ops.edges0] * (psi_grad @ psi)).imag
    j_n = -(mu_grad @ mu)
    return j_s, j_n


def current_crowding(j, jax_ops, *, aggregation: str = "pnorm", p: float = 8.0,
                     ks_rho: float = 20.0, edge_mask=None, normalize: bool = True):
    """Smooth surrogate for the peak current density on the edges, weighted
    by each edge's area measure (edge length x dual edge length, so it's
    mesh-independent) and an optional `edge_mask` (e.g. to exclude terminal
    regions, where injected current crowds regardless of the design).

    aggregation: "pnorm" (default; p-norm of |j|, p -> inf is max |j|) or
        "ks" (soft max of j^2 / mean(j^2) with parameter ks_rho, then sqrt).
        See `aggregate`.
    normalize=True divides by the same-weighted RMS current, giving a
        scale-free crowding factor >= 1 (1 = perfectly uniform current).
        Unnormalized, it also rewards spreading current over more material,
        which the volume constraint has to balance.

    Works on j**2 (never |j|) so it's smooth at j = 0; p must be >= 2. The
    edge currents are components along each edge, so this measures crowding
    along the mesh edges, not the full |J| vector at sites.
    """
    m = jax_ops.edge_lengths * jax_ops.dual_edge_lengths
    if edge_mask is not None:
        m = m * edge_mask
    j2 = j**2
    mean_j2 = jnp.sum(m * j2) / jnp.sum(m)
    v = j2 / mean_j2  # O(1), mean 1: makes "ks" scale-free
    if aggregation == "pnorm":
        assert p >= 2, "p must be >= 2 for a smooth objective"
        factor = jnp.sqrt(aggregate(v, m, method="pnorm", p=p / 2))
    elif aggregation == "ks":
        factor = jnp.sqrt(aggregate(v, m, method="ks", ks_rho=ks_rho))
    else:
        raise ValueError(f"current_crowding aggregation must be 'pnorm' or 'ks', got {aggregation!r}")
    return factor if normalize else factor * jnp.sqrt(mean_j2)


def edge_density(x_proj, jax_ops):
    """Mean design density of each edge's two sites (the rho_e of the
    insulator model)."""
    return 0.5 * (x_proj[jax_ops.edges0] + x_proj[jax_ops.edges1])


def supervelocity(psi, jax_ops, *, floor: float = 1e-3):
    """Gauge-invariant superfluid velocity along each edge (units of 1/xi):
    v_e = Im[psi_i* (U_ij psi_j - psi_i)] / (e_ij |psi_i| |psi_j|)
        ~ sin(phase difference) / e_ij,
    from the UNweighted covariant gradient: it is a property of psi, not of
    the link's stiffness. `floor` regularizes |psi_i||psi_j| -> 0 (terminals)."""
    grad = jax_ops.psi_gradient_bcoo @ psi
    num = (psi.conjugate()[jax_ops.edges0] * grad).imag
    amp = jnp.abs(psi[jax_ops.edges0]) * jnp.abs(psi[jax_ops.edges1])
    return num / jnp.sqrt(amp**2 + floor**2)


def supervelocity_peak(psi, jax_ops, x_proj, *, p: float = 8.0, edge_mask=None,
                       aggregation: str = "pnorm", ks_rho: float = 20.0,
                       density_power: float = 3.0):
    """Soft maximum of the superfluid velocity |v_s| over the material.

    Physical crowding measure for critical current: in GL, vortex entry /
    depairing happen where v_s reaches its critical value (~1/sqrt(3) in
    units of 1/xi), not where the current density is large. For a
    homogeneous film the two are proportional (J = |psi|^2 v_s) and this
    reduces to current crowding (Clem & Berggren 2011). With a density
    design, carrying a fixed current through a weak (grey, low-stiffness)
    link needs a larger v_s, so, unlike the normalized `current_crowding`
    factor, this objective penalizes spreading current over grey material
    or thinning conductors. It is unnormalized: for a fixed bias current,
    the absolute peak v_s is what sets the critical current.

    Edges are weighted by their measure times rho_e**density_power, times an
    optional fixed `edge_mask` (e.g. excluding the terminals). Void links
    are decoupled, so their psi carries an arbitrary phase and their v_s is
    meaningless (and large). With a LINEAR weight rho_e those links add zero
    to the value but a nonzero derivative ("a little material here pulls
    the garbage v_s into the peak"), which dominated the unfiltered
    sensitivity over the whole void and biased the design against growing
    material into it. rho_e**3 — the SIMP conductance scaling the physics
    uses — has zero slope at the void, so decoupled links carry no weight
    and no sensitivity.
    """
    v = supervelocity(psi, jax_ops)
    m = jax_ops.edge_lengths * jax_ops.dual_edge_lengths * edge_density(x_proj, jax_ops) ** density_power
    if edge_mask is not None:
        m = m * edge_mask
    return jnp.sqrt(aggregate(v**2, m, method=aggregation, p=p / 2, ks_rho=ks_rho))


def terminal_voltage(mu, source_sites, drain_sites):
    """Voltage between two terminals: mean mu on the source sites minus mean
    mu on the drain sites (units of V_0). The "signal" across the device.
    In the superconducting state it is small and fixed by the normal
    contacts at the psi = 0 terminals; any resistive (normal) path — e.g. a
    design that cuts the superconductor and routes the current through void
    as normal current — makes it grow. Constrain it (V <= V_max) to force a
    superconducting connection between the terminals."""
    return jnp.mean(mu[source_sites]) - jnp.mean(mu[drain_sites])


def normal_dissipation(mu, jax_ops, conductance=None):
    """Joule power of the normal current, P = sum_e sigma_e (grad mu)_e^2
    e_e s_e ~ integral of sigma |grad mu|^2 (steady state, dA/dt = 0). The
    steady-state proxy for a thermal constraint: it is the heat source a
    coupled heat equation would receive. `conductance`: per-edge sigma_e —
    for the insulator model pass
    `material.edge_weights(m.x_proj, ops.edges0, ops.edges1, model)`;
    None = uniform (normal-metal model)."""
    grad_mu = jax_ops.mu_gradient_bcoo @ mu
    sigma = 1.0 if conductance is None else conductance
    return jnp.sum(sigma * grad_mu**2 * jax_ops.edge_lengths * jax_ops.dual_edge_lengths)


def superfluid_density(psi, jax_ops, *, density=None, aggregation: str = "pnorm",
                       p: float = -8.0, ks_rho: float = -20.0, site_mask=None,
                       density_power: float = 3.0):
    """Aggregate of |psi|^2 over the sites, weighted by site area, an
    optional fixed `site_mask`, and the design `density` (x_proj).
    The default is a soft MIN (p-mean with p = -8): the weakest point of the
    superconductor. Maximizing it pushes up the most suppressed |psi| — where
    vortices enter / phase slips start as the bias grows, so it is a smooth,
    differentiable stand-in for critical-current robustness (the true
    critical current is a bifurcation, not directly differentiable).
    aggregation="mean" gives the plain average; see `aggregate` for "ks".

    density: pass `m.x_proj` whenever the design can contain void. Each
        site then counts in proportion to how much material it holds, so a
        site fading to void fades out of the objective smoothly — no mask
        switching, no discontinuity, and the gradient stays defined
        everywhere. This matters for the insulator model, where a void site
        is decoupled and its |psi|^2 stays ~1: counting it at full weight
        would score empty space as healthy superconductor. Keep `site_mask`
        for regions fixed by the problem (e.g. excluding pinned terminals),
        never for tracking the design. Sites are weighted by
        density**density_power: with a linear weight a void site's
        meaningless |psi|^2 ~ 1 gives the objective a spurious derivative
        (see supervelocity_peak); the cubic weight has zero slope at the void.
    """
    w = jax_ops.areas
    if site_mask is not None:
        w = w * site_mask
    if density is not None:
        w = w * density**density_power
    return aggregate(jnp.abs(psi) ** 2, w, method=aggregation, p=p, ks_rho=ks_rho)
