# g4cmp_jax: G4CMP phonon hits into the kinetic film model and the modified pyTDGL (JAX), two-way coupled

A self-contained copy of the code the pyTDGL_jax repository itself uses for particle detection. It contains
everything needed: no other repository and no `pip install tdgl`.

```
G4CMP hits (t, x, y, E) ──► film phonons n(Ω) ──► kinetic film (f(E), n(Ω), gap Δ) ──► ε(r) ──► JAX TDGL (ψ, μ)
   g4cmp_bridge.py          inject_phonons          kinetic/spatial.py                     tdgl/solver/jax_solver.py
                                                          ▲                                          │
                                                          └──────── Joule power of μ ◄───────────────┘
                                                                    tdgl/thermal/model.py
                                    the loop: kinetic/coupled.py run_coupled, one segment at a time
```

| folder / file | what it is |
|---|---|
| `tdgl/` | **the modified pyTDGL**: the original solver plus the JAX port (`solver/jax_solver.py`: `lax.scan`, `klujax`/CG Poisson, differentiable), thermal coupling (`thermal/`), topology optimization (`topopt/`) |
| `kinetic/` | the energy-resolved kinetic model (Chang–Scalapino / Kaplan collisions, BCS gap, diffusion, escape) and `coupled.py`, the two-way kinetic ↔ TDGL loop |
| `g4cmp_bridge.py` | the G4CMP interface: reading hits, units, exact phonon injection, `run_event` |
| `run_event.py` | a complete example: one event on a current-biased WSi strip |
| `test_bridge.py` | quick checks (injection exact, units, CSV, the bundled `tdgl` is the one imported) |

These are copies of `tdgl/`, `kinetic/` and `kinetic_g4cmp/g4cmp_bridge.py` from the repository (branch `jax-port`,
2026-11-07). Changes made here can be copied back unchanged.

## Install and run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python -m pytest test_bridge.py kinetic/tests/test_coupled.py -q        # checks, ~1 min
python run_event.py --t-end 10                    # 10 ps after the first hit: ~3 min on a CPU
python run_event.py                               # the full 150 ps: ~30-40 min on a CPU (run it in tmux)
python run_event.py --control                     # the same bias without the hits
```

Run everything **from this folder**: Python puts the script's folder first on the path, so `import tdgl` and
`import kinetic` find the copies here. To use them from elsewhere, add this folder to `PYTHONPATH`.
On an NVIDIA GPU the scripts switch the Poisson solve to CG by themselves (`klujax` is CPU only); `--cpu` forces the CPU.

With your own G4CMP output:

```bash
python run_event.py --hits my_hits.csv --event 3 --bias 0.5 --t-end 100
```

`python run_event.py -h` lists every option (`--material`, `--width`, `--length`, `--mesh`, `--no-joule`, ...).

## What G4CMP has to write

One row per phonon **entering** the film, as CSV or a ROOT ntuple named `hits`:

| column  | unit | meaning |
|---------|------|---------|
| `event` | –    | event id |
| `t_ns`  | ns   | global time of the hit (the first hit of the event opens the simulated window) |
| `x_nm`, `y_nm` | nm | position in the frame of the film: (0, 0) is a corner, x across, y along the strip |
| `E_meV` | meV  | phonon energy |

**Switch off G4CMP's own absorption in this film** (`G4CMPKaplanQP`, or record the hit before it is applied): pair
breaking, re-absorption and escape back to the substrate (`tau_esc_ps`) are computed here from the phonon's energy.

## What it computes

Per coupling segment (`--seg-steps` TDGL steps, 0.2 ps by default):

1. the hits that arrive in the segment are added to the film phonons at their own energy, spread with a Gaussian of
   0.5 ξ (energy and phonon number exact on any mesh);
2. ε per site from the kinetic gap, `ε = ε₀ (Δ/Δ_bath)²`; the JAX TDGL scan advances ψ, μ;
3. the Joule power of μ heats the kinetic quasiparticles (strength `eta` from the material);
4. the kinetic model (collisions, diffusion, escape, self-consistent gap) advances over the same time.

ε is held for one segment (explicit coupling). Lengths are in ξ inside TDGL, time in the material's TDGL τ₀
(0.405 ps for WSi). The plot shows |ψ|² at three times, the normal fraction of the section between the probes
(at 0.25 L and 0.75 L) and the minimum gap.

## Things to know

* **Leads.** pyTDGL's terminals hold ψ = 0 and inject the current as normal current, which converts to supercurrent
  over a few ξ. With the Joule feedback this conversion current alone heats the WSi strip normal at 0.8 K, without
  any hit, if it reaches the kinetic film. So within `--keepout` (6 ξ = 43 nm) of each terminal, the kinetic film is
  held at the bath (`contact`) and not heated: these strips play the role of the leads. With 3 ξ the bias alone still
  heats the strip normal.
* **Bias.** `--bias` is a fraction of `I_ref = K0 W / (3√3)` (pyTDGL's current scale). The switching current of a given
  geometry has to be found with `--control`: it is lower than in the isothermal TDGL, because of the heating.
* **Cost.** Every TDGL site carries a kinetic cell (20 quasiparticle + 40 phonon bins at dE = 0.5 k_B T_c): ~16 s per ps of simulated
  time for the default strip (2599 sites) on a CPU. Coarser `--mesh`, a smaller strip or a GPU help.
* **One event per run.** Hits outside the window `[first hit, first hit + t_end]` are dropped.
* The 150 ps default has not been run to the end in this folder yet: the 10 ps run (first hits, hotspot forming at
  the hit, gap down to 0.32 of the bath value) has.
