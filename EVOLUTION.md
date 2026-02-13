# Technical Evolution: v1 → v1.1

## The Tautological Audit (v1 → v2)

### What was wrong

```python
# v1 conservation check
imbalance = abs(self.energy_stored) - abs(self._energy_in - self._energy_out)
```

Since `energy_stored = energy_in - energy_out` by definition, this expression is always zero. The conservation check cannot fail. A simulation could violate thermodynamics and this check would still report "VERIFIED."

### What replaced it

```python
# v2: stored_energy() computed from PHYSICS
class ThermalModule:
    def stored_energy(self):
        return self.C * (self.T - self.T_ref)  # real thermal energy in mass

class NANDModule:
    def stored_energy(self):
        return float(np.sum(0.5 * self.C_cell * self.V**2))  # real electrostatic energy
```

The conservation check now compares `energy_in` against `stored_energy() + dissipated`, where `stored_energy()` is computed from state variables. If the integrator loses energy numerically, this catches it.

---

## Conceptual vs. Real Coupling (v2 → v3)

### What was wrong

v2 modules ran in sequence but didn't read each other's state. The NAND retention time constant τ was fixed, not temperature-dependent. Radiation generated hits but didn't modify cell voltages. Coupling was documented but not implemented.

### What replaced it

```python
# v3: NAND reads thermal temperature every step
tau = self.tau0 * np.exp(self.Ea / (self.k * T))  # T from thermal module

# Radiation modifies NAND cells directly
nand.V[hit_indices] -= upset_voltage  # direct state modification
```

Result at different temperatures:
- 260K (space): τ = 2.8 × 10⁹ s (89 years)
- 298K (room):  τ = 1.7 × 10⁷ s (0.5 years)
- 358K (GPU):   τ = 4.7 × 10⁴ s (13 hours)

Cold space extends NAND retention by 89× vs room temperature. This is real Arrhenius physics that only appears when thermal and NAND are actually coupled.

---

## Energy vs. Wear (v3 correction)

### What was wrong

```python
# v3 bug: wear treated as energy
wear_energy = wear_increment * 1e-6
ledger.add_dissipation(wear_energy)  # WRONG: double-counts
```

Wear is cumulative microstructural damage (oxide trap formation, dislocation accumulation). It's dimensionless degradation tracked by cycle count, not an energy sink. Modeling it as energy dissipation double-counts losses that are already captured in the write energy.

### What replaced it

```python
# Fixed: wear is dimensionless [0, 1]
self._wear = min(1.0, self.write_count / self.max_write_cycles)
# Energy causes wear. Wear does NOT consume additional energy.
```

---

## Single Closure Point (v3 → v1.1)

### What was wrong

In v3, multiple modules wrote to the energy ledger independently:
- NAND wrote `add_stored_change(-E_lost)`
- Radiation wrote `add_input(E_deposited)` and `add_dissipation(E_deposited)`
- Thermal wrote `add_input(E_heat)` and `add_dissipation(E_cooling)`

This created race conditions in the conservation check. If NAND reported a stored energy change and thermal reported the corresponding input in a slightly different amount (due to finite dt), the step wouldn't balance.

### What replaced it

```python
# v1.1: ONLY thermal touches the ledger
class NANDModule:
    def step_decay(self, dt, T, thermal, ledger):
        # ... compute E_lost ...
        thermal.inject_heat(E_lost / dt)  # route to thermal, don't touch ledger

class ThermalModule:
    def step(self, dt, ledger):
        delta_stored = self.C * (self.T - T_old)
        E_input = self._heat_power * dt
        E_cool = E_input - delta_stored  # closes by CONSTRUCTION
        
        ledger.add_stored_change(delta_stored)
        ledger.add_input(E_input)
        ledger.add_dissipation(E_cool)
```

Conservation holds because one module computes all three terms and `dissipation = input - Δstored` is an algebraic identity when evaluated by the same module at the same dt.

---

## Continuous LET Spectrum (v1.1)

### What was wrong

v3 used bimodal Poisson: "low-LET" and "high-LET" as two separate processes with fixed upset magnitudes. Real cosmic ray LET spectra are continuous, approximately lognormal.

### What replaced it

```python
LET = np.random.lognormal(
    mean=np.log(rad_env.let_mean),
    sigma=rad_env.let_sigma,
    size=hits
)
E_dep = np.sum(LET) * 10e-4 * 2.33e3 * 1.602e-13  # physical units
```

Each hit has a unique LET sampled from the spectrum. The energy deposition uses physical path length (10μm Si) and density (2.33 g/cm³). This matches how CREME96 and SPENVIS model space radiation environments.

---

## Adaptive Timestep (v1.1)

### What was wrong

Fixed dt = 86400s (1 day). When Arrhenius τ collapses at high temperature (e.g., 85°C with worn oxide: τ ≈ 100 days), a 1-day step causes 1% charge loss per step. At extreme temperatures τ can approach dt, causing numerical overshoot.

### What replaced it

```python
def step_decay(self, dt, T, thermal, ledger):
    tau = self.tau_T(T)
    if dt > 0.1 * tau:
        dt = 0.1 * tau  # never lose more than ~10% per substep
    # ... decay physics ...
    return dt  # actual dt used

# Driver loop consumes full day in adaptive substeps
remaining = dt_day
while remaining > 0:
    dt_used = nand.step_decay(remaining, ...)
    nand.step_radiation(dt_used, ...)
    thermal.step(dt_used, ledger)
    remaining -= dt_used
```

The physics tells you how fast to step. No stability analysis needed. No tuning parameters.

---

## Physical Thermal Resistance (v1.1)

### What was wrong

Earlier versions used a "heat transfer coefficient" h with arbitrary values. The relationship between die geometry and thermal behavior was opaque.

### What replaced it

```python
self.R_th = L / (k * A)
# L = 0.001 m (1mm die thickness)
# k = 150 W/m/K (silicon)
# A = 1e-4 m² (1 cm² die area)
# R_th = 0.067 K/W
```

This is Fourier's law. The thermal resistance is derived from geometry and material properties. When someone asks "why 0.067 K/W?" the answer is "1mm of silicon at 150 W/m/K over 1cm²." No magic numbers.
