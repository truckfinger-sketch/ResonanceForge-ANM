# ResonanceForge: AI-Native Multiphysics Built in Conversation with Claude Opus 4.6

**Anthropic Hackathon Submission — Feb 10–16, 2026**  
**Author: Jeff Stewart**

---

## What This Is

A physics-correct multiphysics simulation engine for NAND flash retention in radiation environments, built entirely through iterative conversation with Claude Opus 4.6 over 4 days.

The AI wrote the code. The human caught every physics mistake. Neither could have built this alone.

**Final result:** Step-resolved energy conservation at machine epsilon (10⁻¹⁶ relative error) across coupled thermal, charge-retention, and radiation domains over simulated year-long missions.

---

## Why It Matters

Most AI coding demos show generation: prompt in, code out, ship it. This project shows something different — **adversarial collaboration**, where a domain expert with 45 years of multiphysics experience used Opus 4.6 as an engineering partner, not a code generator.

The human's job: enforce physical correctness. Every conservation law. Every coupling direction. Every energy accounting entry.

The AI's job: translate those constraints into working code, fast, across multiple complete rewrites.

The result is research-grade simulation code that:
- Tracks every joule through every module at every timestep
- Uses real Arrhenius kinetics (not toy exponentials) for NAND charge retention
- Models radiation via continuous lognormal LET spectrum (not bimodal approximation)
- Adapts timestep automatically when physics demands it
- Crashes rather than silently producing wrong answers

---

## The Engineering Story (4 Iterations)

### v1 → "Your audit is a tautology"

Claude built a multiphysics engine with energy conservation checks. Jeff identified the fatal flaw: the conservation check computed `energy_stored = energy_in - energy_out`, then verified `energy_stored == energy_in - energy_out`. This is algebraically true by definition. It cannot fail. It cannot detect a physics error. The simulation would report "CONSERVATION: VERIFIED" while violating thermodynamics.

**Jeff's rule:** *stored_energy() must be computed from state variables (physics), not from the ledger (accounting).*

### v2 → "Your coupling is conceptual, not real"

Claude rebuilt with `stored_energy()` on every module. Jeff identified that the modules didn't actually read each other's state — thermal didn't affect NAND retention, radiation didn't modify cell voltages. The coupling existed in comments, not in code.

**Jeff's rule:** *For real coupling, the NAND module must read thermal.T at every step. That's Arrhenius: τ(T) = τ₀·exp(Ea/kT).*

### v3 → "Wear is not energy"

Claude added a global energy bus and battery module. Jeff caught that wear (write-cycle degradation) was being modeled as an energy sink, double-counting losses. Wear is cumulative microstructural damage — dimensionless degradation, not joules.

**Jeff's rule:** *Energy causes wear. Wear does NOT consume additional energy.*

### v1.1 (Final) → "Single closure point"

Jeff wrote the final architecture himself: only the thermal module writes to the energy ledger. All other modules inject heat into thermal. Thermal closes the books. One module, one closure, zero ambiguity.

**Jeff's rule:** *Conservation holds by construction because there is exactly one place where input = Δstored + dissipation is computed.*

Additional corrections in this version:
- Continuous lognormal LET spectrum (replacing bimodal Poisson)
- Adaptive timestep: `if dt > 0.1 * τ: dt = 0.1 * τ`
- Physical thermal resistance: `R_th = L/(k·A)` from geometry
- Thermal subcycling for numerical stability at any outer dt

---

## What Got Built

### Core Engine (`v1_1_core.py`)
- **EnergyLedger**: Step-resolved conservation. Checked every timestep, not cumulative.
- **ThermalModule**: Lumped die model with physical R_th. Single closure point for all energy accounting.
- **NANDModule**: Full Vt distribution (per-cell voltages, not just mean). Arrhenius retention τ(T) = τ₀·exp(Ea/kT). Adaptive timestep.
- **RadiationEnvironment**: Poisson hits with continuous lognormal LET spectrum.

### Research Engine (`nand_research_engine.py`)
All features of the core, plus:
- **1D thermal gradient**: Blocks near controller run hotter than edge blocks
- **Wear-dependent activation energy**: Ea(cycles) = Ea_fresh - k·ln(1 + cycles/c₀). Worn oxide → lower barrier → faster charge loss
- **Per-block statistical Vt distribution**: 2048 individual cell voltages per block
- **ECC failure probability**: Poisson-approximated uncorrectable error rate from Vt distribution
- **Monte Carlo confidence bands**: Ensemble statistics across independent trials

### Step-Resolved Simulation (`simulation.py`)
Jeff's clean architecture: bidirectional NAND↔thermal coupling, variance broadening, ECC with finite efficiency.

---

## Running the Demo

```bash
# Requirements: Python 3.8+, NumPy
pip install numpy

# Run the core engine (1-year LEO mission)
python v1_1_core.py

# Run the research engine (Monte Carlo ensemble)
python nand_research_engine.py

# Run the full demo with all validation
python demo.py
```

---

## Key Results

### 1-Year LEO Mission (v1.1 Core)
```
Conservation violations:  0 / 365 days
Cumulative energy error:  1.7e-13 J
Radiation hits:           315,211 (lognormal LET)
Temperature range:        15-35°C (seasonal cycling)
Adaptive substeps:        365 (no subcycling needed at this τ)
```

### 3-Year Hot Data Center (Step-Resolved)
```
Conservation violations:  0 / 1,095 days
Cumulative energy error:  1.5e-13 J
V_mean drift:            5.000 → 4.147 V (Arrhenius at 75°C)
ECC corrections:          649
Write wear:               79 cycles (of 3000 max)
```

### Research Engine — Wear-Dependent Ea
```
Block 0 (2000 writes):  Ea = 0.786 eV  τ(25°C) = 228M days
Block 3 (fresh):         Ea = 0.990 eV  τ(25°C) = 632B days
                         → 2770× retention difference from wear alone
```

### Monte Carlo (10 trials × 90 days)
```
V_mean:  4.769 ± 0.002  [4.766 — 4.772]  90% CI
V_min:   3.150 ± 0.080  [3.011 — 3.217]  90% CI
BER:     0.000 ± 0.000  (ECC adequate at this point)
```

---

## Jeff's Six Non-Negotiable Rules

These rules were established in the first session and enforced throughout:

1. **Every energy transfer accounted for**
2. **Every correction costs energy AND wear**
3. **Every coupling has direction**
4. **No implicit resets**
5. **No hidden state projections**
6. **No magic stabilization**

*"If you violate these rules, you get visually stable sims that are physically meaningless. Don't."*

---

## What This Demonstrates About Opus 4.6

1. **It can be wrong and recover.** The tautological audit, the conceptual-not-real coupling, the wear-as-energy mistake — Opus made real engineering errors. When caught, it understood WHY they were wrong and rebuilt correctly.

2. **It handles sustained technical depth.** Four complete rewrites across coupled thermal/charge/radiation physics, maintaining coherence across 80,000+ tokens of conversation context.

3. **It works as a collaborator, not a generator.** The human provided physical intuition and engineering constraints. The AI provided rapid implementation and systematic testing. Neither skillset alone produces correct code.

4. **It respects domain expertise.** When Jeff said "your audit is a tautology," Opus didn't argue — it verified the claim, agreed, and rebuilt. When Jeff wrote 80 lines that replaced 900, Opus recognized the superior architecture.

---

## Repository Structure

```
resonanceforge/
├── README.md                    # This file
├── demo.py                      # Full demonstration with validation
├── v1_1_core.py                 # Final core engine (Jeff's architecture)
├── simulation.py                # Step-resolved conservative simulation
├── nand_research_engine.py      # Full research engine with Monte Carlo
├── modules.py                   # v3 module library (intermediate iteration)
└── EVOLUTION.md                 # Detailed technical progression v1→v1.1
```

---

## License

MIT

---

*Built by Jeff Stewart in conversation with Claude Opus 4.6, February 2026.*
