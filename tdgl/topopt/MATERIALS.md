# Material definitions for TDGL topology optimization

How a design density `x ∈ [0, 1]` (per mesh site) turns into physics, which
definition to use for which material, and what each one costs. Code:
`tdgl/topopt/material.py`. Numbers: `tdgl/test/test_topopt_sensitivity.py`
and `test_topopt_material.py`. Setup: a 4×12 ξ strip at 5 µA with a
1.5×6 ξ notch designed as `x = 0`, relaxed to t = 4, compared against the
**original NumPy solver on a strip with the notch cut out of the mesh**.

## Which definition for which void

| The void is… | Use | Call |
|---|---|---|
| Etched away / vacuum / air | **Insulator** (edge weights only) | `density_to_material(..., void_model=VacuumModel(), epsilon_min=None)` |
| Insulating fill: SiO₂, Al₂O₃, resist | **Insulator** — same as vacuum (see below) | same |
| Normal metal (Au, Cu cap, metallic inclusion) | **Normal metal** (ε only) | `density_to_material(..., epsilon_min=-5.0)` |
| Weaker superconductor / lower-T_c region, not a void | ε only, `epsilon_min` in (−1, 1) | `density_to_material(..., epsilon_min=0.2)` |

## The three implementations

**1. Normal metal — interpolate ε (pair breaking).** `ε(x) = ε_min + (1−ε_min)·f(x)`
with `f` SIMP or RAMP. `ε < 0` suppresses superconductivity. The normal
conductivity stays uniform, so the void *conducts* and proximity-suppresses ψ
at the interface (decay length ≈ ξ/√|ε_min|).

**2. Insulator — interpolate edge weights (recommended for voids).** Every mesh
edge gets `w_e = w_min + (1−w_min)·f(ρ_e)` with `ρ_e` the mean density of its
two sites. The weight scales the μ-Laplacian and μ-gradient (normal
conductivity σ) and the covariant ψ-Laplacian and ψ-gradient (superfluid
stiffness). Diagonals are rebuilt so rows stay Neumann and D·L stays
symmetric. ε is left alone. No current of either kind enters the void, and
the SC/void interface becomes a free edge.

**3. Both.** Edge weights plus negative ε. Available, but not recommended —
see the table.

| | Normal metal (ε_min = −5) | Weights + ε_min = −5 | **Insulator, SIMP p=3** | **Insulator, RAMP q=8** |
|---|---|---|---|---|
| ⟨\|ψ\|²⟩ beside notch (real notch: 0.992) | 0.829 ✗ | 0.848 ✗ | **0.992** ✓ | **0.992** ✓ |
| Current leaking through notch | 19.1% | 0.0% | 0.1% | 0.4% |
| mean \|dJ/dx\| deep void (>0.9 ξ in) | 2.3e-5 | 7.0e-5 | 6.2e-5 | 8.1e-5 |
| mean \|dJ/dx\| near void (<0.6 ξ in) | 2.9e-4 | 7.6e-4 | 7.0e-4 | 8.2e-4 |
| mean \|dJ/dx\| interface | 1.1e-3 | 4.6e-3 | 3.9e-3 | 4.9e-3 |
| mean \|dJ/dx\| solid | 8.6e-5 | 7.7e-5 | 2.5e-5 | 2.3e-4 |

(J = current-crowding factor; filtered notch design, radius 0.5 ξ, β = 4.)

### Advantages and disadvantages

| | Pros | Cons |
|---|---|---|
| **Normal metal (ε)** | One scalar field; no extra operators; correct for S/N contacts and metallic pinning inclusions (reproduces proximity suppression). | Wrong for insulating voids: the void conducts (19% leak) and suppresses ψ at the edge (0.83 vs 0.99). Weakest void sensitivity (see "why ε kills sensitivity"). Needs very negative ε_min (−1 still leaves \|ψ\|²≈0.57 in the void), which slows relaxation. Normal-metal conductivity is forced equal to the SC's normal state. |
| **Insulator (weights)** | Matches a real cut-out geometry. Keeps void sensitivity alive, 3× the normal-metal model deep in the void. No slow relaxation of ψ in the void (void sites are simply decoupled). Same cost forward; ~1.4× for gradients. | w_min > 0 is required, so ~1/w_min worse conditioning for CG (handled by Jacobi preconditioning; klujax unaffected). A half-weight "interface cell" of about one mesh spacing (edge density is the mean of both ends). Current injected into void has nowhere to go, so **pin terminal regions to x = 1**. ψ at a fully void site stays ≈1 (decoupled), so ψ-based objectives must weight sites by the design density (`superfluid_density(..., density=m.x_proj)`) — see "Topology change is continuous" below. |
| **Both** | Void ψ → 0 as well as decoupled. | Inherits the ε model's interface suppression (0.848) — worse physics, no sensitivity gain. |

### SIMP vs RAMP

- **SIMP** `f = x^p`: slope 0 at x = 0 for p > 1, so fully void regions get no
  derivative from the interpolation itself.
- **RAMP** `f = x/(1+q(1−x))` (Stolpe & Svanberg): similar penalization of
  intermediate densities, but slope `1/(1+q)` at x = 0, so the void always
  keeps a nonzero derivative.

In the table RAMP has the largest void sensitivity in absolute terms (8.1e-5
deep, 8.2e-4 near). Its solid sensitivity is also larger (slope `1+q` at
x = 1 against SIMP's `p`), so its void/solid *ratio* is lower. Both are
available for ε (`epsilon_method=`) and for the weights (`VacuumModel(method=)`).

## Why ε kills sensitivity (and the weights don't)

ε enters TDGL as `(ε − |ψ|²)ψ`, and ψ = 0 is a fixed point. Linearizing
around a void where ψ ≈ 0, a change δε produces a response `∝ δε·ψ → 0`.
So wherever the void has driven ψ to zero, dJ/dε vanishes **whatever the
interpolation**; only the proximity tail near the interface responds.

The edge weights act on terms like `w_e·ψ_i*·U·ψ_j` and `w_e·(μ_j − μ_i)`.
Near the interface these are O(1) on at least one side, so adding material
there changes the current immediately.

Two sensitivity killers remain in any density method, whatever the
material model:
- the projection's slope near x = 0 at large β (`tanh` saturates), which
  calls for β continuation (start around β = 1–4, increase gradually);
- the filter, which is what spreads sensitivity from the interface into
  the void (radius ≳ 2 mesh spacings).

## Topology change is continuous (superconductor ↔ void)

The insulator model does **not** stop material from switching between
superconductor and void. Every edge weight is a smooth function of the
design, so fading a region from x = 1 to x = 0 smoothly fades its links for
both supercurrent and normal current.

`test_topopt_sensitivity.py::test_topology_change_is_continuous` fades the
notch density s from 0 (void) to 1 (superconductor), with no filter so
nothing hides a jump:

| s | 0 (void) | 0.25 | 0.5 | 0.75 | 1 (SC) |
|---|---|---|---|---|---|
| crowding, SIMP | 1.484 | 1.473 | 1.434 | 1.326 | 1.202 |
| crowding, RAMP | 1.485 | 1.471 | 1.449 | 1.395 | 1.202 |
| soft-min \|ψ\|², density³-weighted | 0.871 | 0.872 | 0.874 | 0.879 | 0.887 |

AD matches FD at s = 0 and s = 0.5 for all of them. For current crowding,
the slope at the fully void end is nonzero: 6% (SIMP) / 20% (RAMP) of the
total change per unit s. So a current-based gradient can grow material
back into an empty region, and RAMP gives the stronger restoring force.
The ψ objective's slope there is essentially **zero** (0.00 SIMP / 0.01
RAMP), which is the next point.

**ψ-based objectives, and a correction.** A void site is decoupled, and
with ε left at 1 its |ψ|² stays ≈ 1. Counting it would score empty space as
healthy superconductor, so ψ aggregates must be weighted by the design
density, `superfluid_density(psi, ops, density=m.x_proj)`. That weighting is
smooth — never a mask that flips on/off with the design (which *would* be
discontinuous) — but it must have **zero slope at ρ = 0**. The default is
`density**3`. An earlier linear weight gave the void a large,
purely artificial derivative, and a "114%" void-end slope was reported
from it. With the cubic weight it drops to ~0: a ψ objective sees a fully
void region only through the neighbouring solid's ψ, which is already
≈ 0.99. So ψ objectives provide little restoring force out of a void;
pair them with a current-based objective or constraint (v_s, voltage)
when material must be able to grow. The same rule applies to
`supervelocity_peak` (edges weighted by ρₑ³), where a linear weight made the
unfiltered sensitivity ~100× larger over the void than the physical signal.
Fixed masks are only for regions fixed by the problem (e.g. the pinned
terminals). Current-based objectives need no weighting, since the weighted
operators already carry zero current in the void.

## SiO₂ (or any insulator) as the void

TDGL only sees three things: (i) whether Cooper pairs exist (ε, superfluid
stiffness), (ii) the normal conductivity σ in `∇·(σ∇μ) = ∇·J_s`, and (iii)
the boundary condition at the superconductor's edge. SiO₂ has no pairs and
no conduction. At a superconductor/insulator interface the standard
condition is `n·(∇ − iA)ψ = 0` (de Gennes extrapolation length b → ∞),
which is exactly what the edge weights produce. The dielectric constant
doesn't enter: μ is the electrochemical potential *inside* the conductor,
with no electrostatics outside. Magnetically SiO₂ ≈ vacuum, so screening
(once ported) is unaffected. **So SiO₂ = vacuum = insulator model.**

Further modifications, only if the physics you care about needs them:
- **Heat.** SiO₂ is a poor thermal conductor, which matters for hot spots,
  SNSPD reset and switching currents. pyTDGL has no heat equation, so this
  would be a model extension, not a material setting.
- **Etch damage / oxidized rim.** A thin reduced-T_c band along the edge.
  Could be added as `ε` lowered in a band defined by the filtered density
  gradient (a "damage layer" term) on top of the insulator model.
- **Normal-metal fill with its own σ.** Use weights with `w_min = σ_metal/σ_SC`
  for μ only, plus ε < 0. That would need separate weights for the ψ and μ
  operators — a small extension of `weighted_operator_data`.

## Other ways to penalize the material: the porous-medium analogy

Fluid topopt (Borrvall & Petersson 2003) turns solids into a Brinkman porous
medium: a drag term `−α(x)·u` in the momentum equation, with α large in the
solid so velocity dies there. TDGL has two exact analogues:

| Fluids (Brinkman) | TDGL analogue | Here |
|---|---|---|
| Drag `−α(x)u` damping velocity | Pair-breaking `(ε(x) − 1)ψ` damping ψ | ε interpolation (normal-metal model) |
| Permeability / Darcy conductance of the medium | Conductance of each link for supercurrent (stiffness) and normal current (σ) | Edge weights (insulator model) |

The ε model inherits Brinkman's known weaknesses: leakage vs. α trade-off,
a boundary layer of thickness ~1/√α (here ξ/√|ε|), and weak sensitivity
where the field has died. The link-conductance model avoids them, much as
interpolating permeability rather than adding a drag term does.

Other knobs considered, and why they aren't material factors:
- **u (relaxation-time ratio) or γ (inelastic scattering)**: change only the
  dynamics, not which regions superconduct at steady state.
- **London λ / kinetic inductance alone**: that is the superfluid-stiffness
  half of the edge weights. Splitting stiffness and σ into two independently
  interpolated weights is a natural extension (see "normal-metal fill").
- **An objective penalty** (e.g. ∫_void |ψ|²): changes the target, not the
  physics. Useful as a regularizer, not as a material model.

## Aggregation of local objectives (optional)

`objectives.aggregate(values, weights, method=...)` turns a local field into
a scalar. Plain averages let hot spots hide, so the other methods weight
the most relevant locations:

- `"mean"`: area/edge-weighted average.
- `"pnorm"`: weighted p-mean. p → +∞ is a soft max (peak current), p → −∞ a
  soft min (weakest |ψ|²). Always bracketed by [min, max].
- `"ks"`: Kreisselmeier–Steinhauser (log-sum-exp) with parameter ρ; ρ > 0 soft
  max, ρ < 0 soft min. Scale-dependent, so feed it O(1) values.

Used by `current_crowding(aggregation="pnorm" | "ks")` and
`superfluid_density(aggregation=..., p=-8)`. The latter is a soft minimum of
|ψ|² — the weakest point of the film, a smooth stand-in for critical-current
robustness. Restrict any of them to a region with a mask (`edge_mask`,
`site_mask`).

## References

- Bendsøe & Sigmund, *Topology Optimization* (2003) — SIMP, filters.
- Stolpe & Svanberg, Struct. Multidisc. Optim. 22, 116 (2001) — RAMP.
- Borrvall & Petersson, Int. J. Numer. Meth. Fluids 41, 77 (2003) — Brinkman penalization.
- Lazarov & Sigmund, IJNME 86, 765 (2011) — Helmholtz PDE filter.
- Wang, Lazarov & Sigmund, SMO 43, 767 (2011) — projection, β continuation.
- de Gennes, *Superconductivity of Metals and Alloys* (1966) — S/N and S/I boundary conditions.
- Kreisselmeier & Steinhauser (1979) — KS aggregation.
