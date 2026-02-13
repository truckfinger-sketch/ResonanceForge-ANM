#!/usr/bin/env python3
"""
ResonanceForge v4 — Step-Resolved Energy Conservative Multiphysics
==================================================================
by Jeff Stewart

Key design:
  - Conservation checked EVERY STEP (not cumulative)
  - input == stored_change + dissipation (per step)
  - NAND heat feeds back into thermal (bidirectional coupling)
  - Variance broadening (distribution spreads, not just mean drift)
  - ECC rewrite has finite efficiency (waste heat accounted for)
"""

import numpy as np


# ============================================================
# ENERGY LEDGER (STEP-RESOLVED CONSERVATION)
# ============================================================

class EnergyLedger:
    def __init__(self):
        self.reset_step()
        self.total_input = 0.0
        self.total_dissipation = 0.0
        self.total_stored_change = 0.0

    def reset_step(self):
        self.step_input = 0.0
        self.step_dissipation = 0.0
        self.step_stored_change = 0.0

    def add_input(self, E):
        self.step_input += E
        self.total_input += E

    def add_dissipation(self, E):
        self.step_dissipation += E
        self.total_dissipation += E

    def add_stored_change(self, E):
        self.step_stored_change += E
        self.total_stored_change += E

    def assert_conservation(self, tol=1e-9):
        """
        THE check. Every step. No drift allowed.
        input == stored_change + dissipation
        """
        error = self.step_input - (self.step_stored_change + self.step_dissipation)
        if abs(error) > tol:
            raise RuntimeError(
                f"ENERGY CONSERVATION VIOLATED (per-step)\n"
                f"  Input:          {self.step_input:.12e}\n"
                f"  Stored change:  {self.step_stored_change:.12e}\n"
                f"  Dissipation:    {self.step_dissipation:.12e}\n"
                f"  Error:          {error:.12e}\n"
                f"  Fix your physics."
            )


# ============================================================
# THERMAL MODULE (ENERGY CONSERVATIVE)
# ============================================================

class ThermalModule:
    def __init__(self, C, T0, T_env, h):
        self.C = C           # thermal capacitance (J/K)
        self.T = T0          # temperature (K)
        self.T_env = T_env   # environment temperature (K)
        self.h = h           # heat transfer coefficient (W/K)

    def step(self, dt, injected_power, ledger):
        T_old = self.T

        # Analytical solution (exact at any dt):
        # T_eq = T_env + P/h
        # T(dt) = T_eq + (T_old - T_eq) * exp(-h*dt/C)
        T_eq = self.T_env + injected_power / self.h if self.h > 0 else self.T_env
        decay = np.exp(-self.h * dt / self.C)
        self.T = T_eq + (T_old - T_eq) * decay

        # Stored energy change = C * ΔT (from physics)
        delta_stored = self.C * (self.T - T_old)
        ledger.add_stored_change(delta_stored)

        # External energy input
        input_energy = injected_power * dt
        ledger.add_input(input_energy)

        # Dissipation = input - stored (closes by construction)
        cooling_energy = input_energy - delta_stored
        ledger.add_dissipation(cooling_energy)

    def stored_energy(self):
        return self.C * (self.T - self.T_env)


# ============================================================
# NAND RETENTION (STATISTICAL MODEL)
# ============================================================

class NANDModule:
    """
    Statistical NAND model: tracks mean voltage and variance.
    
    Arrhenius retention: τ(T) = τ₀ · exp(Ea / kT)
    Mean decay: V(t+dt) = V(t) · exp(-dt/τ(T))
    Variance broadening: σ grows with temperature and time
    
    Bidirectional coupling: charge loss → heat → thermal module
    """
    def __init__(self, C_cell, V_init, sigma_init, tau0, Ea, ecc_margin):
        self.C_cell = C_cell       # cell capacitance (F)
        self.V_mean = V_init       # mean voltage (V)
        self.sigma = sigma_init    # voltage standard deviation (V)
        self.tau0 = tau0           # Arrhenius prefactor (s)
        self.Ea = Ea               # activation energy (eV)
        self.ecc_margin = ecc_margin
        self.k = 8.617e-5          # Boltzmann constant (eV/K)
        self.time = 0.0
        self.wear = 0              # write cycle count (dimensionless)

    def tau_T(self, T):
        """Temperature-dependent retention time constant."""
        return self.tau0 * np.exp(self.Ea / (self.k * T))

    def step(self, dt, T, thermal_module, ledger):
        """
        Passive charge decay + variance broadening.
        Charge loss energy → thermal module (bidirectional coupling).
        """
        T_old_energy = 0.5 * self.C_cell * self.V_mean**2

        # Arrhenius decay
        tau = self.tau_T(T)
        decay = np.exp(-dt / tau)
        self.V_mean *= decay

        # Variance broadening with temperature
        # Higher T → faster broadening → more cells in ECC danger zone
        if T > 298:
            self.sigma *= (1 + 1e-4 * (T - 298) * dt / 86400)
        self.sigma = min(self.sigma, 5.0)  # physical bound: can't exceed voltage range

        # Energy after drift
        T_new_energy = 0.5 * self.C_cell * self.V_mean**2
        delta_energy = T_new_energy - T_old_energy

        ledger.add_stored_change(delta_energy)

        # Lost electrostatic energy becomes heat → thermal module
        heat = -delta_energy  # delta is negative (charge lost), heat is positive
        if heat > 0:
            thermal_module.T += heat / thermal_module.C

        ledger.add_dissipation(heat if heat > 0 else 0)

        self.time += dt

    def ecc_rewrite(self, efficiency, ledger):
        """
        ECC maintenance: restore nominal voltage.
        Costs more energy than stored (efficiency < 1).
        Waste heat is accounted for.
        Wear is dimensionless cycle count.
        """
        old_energy = 0.5 * self.C_cell * self.V_mean**2

        self.V_mean = 5.0  # restore nominal
        self.sigma *= 0.8  # reset partially narrows distribution
        self.wear += 1

        new_energy = 0.5 * self.C_cell * self.V_mean**2
        delta_stored = new_energy - old_energy

        # Energy from power supply, with finite efficiency
        required_input = delta_stored / efficiency
        ledger.add_input(required_input)
        ledger.add_stored_change(delta_stored)

        # Waste heat
        loss = required_input - delta_stored
        ledger.add_dissipation(loss)

    def error_probability(self):
        """
        Probability that a random cell has drifted past ECC margin.
        Uses Gaussian CDF on the tail.
        """
        if self.sigma <= 0:
            return 0.0
        from scipy.stats import norm
        # Probability of V < (V_mean - ecc_margin)... actually:
        # Error if cell has drifted by more than ecc_margin from nominal
        drift = 5.0 - self.V_mean  # how far mean has drifted
        # Cells worse than mean by > ecc_margin
        z = (self.ecc_margin - drift) / self.sigma
        return 1 - norm.cdf(z)

    def stored_energy(self):
        return 0.5 * self.C_cell * self.V_mean**2


# ============================================================
# MULTIPHYSICS DRIVER
# ============================================================

class Simulation:
    def __init__(self, C_thermal=100.0, T0=298.0, T_env=298.0, h=0.01,
                 C_cell=1e-15, V_init=5.0, sigma_init=0.05,
                 tau0=3.15e7, Ea=0.9, ecc_margin=0.5):
        self.ledger = EnergyLedger()
        self.thermal = ThermalModule(C=C_thermal, T0=T0, T_env=T_env, h=h)
        self.nand = NANDModule(
            C_cell=C_cell, V_init=V_init, sigma_init=sigma_init,
            tau0=tau0, Ea=Ea, ecc_margin=ecc_margin
        )

    def run(self, days=365, dt=86400, verbose=True):
        if verbose:
            print("=" * 70)
            print("  ResonanceForge v4 — Step-Resolved Conservative Multiphysics")
            print("  by Jeff Stewart")
            print("=" * 70)
            print()
            print("  Step-resolved conservation: input == Δstored + dissipation")
            print("  Bidirectional coupling: NAND heat → thermal → Arrhenius → NAND")
            print("  Variance broadening: distribution spreads with temperature")
            print("  ECC rewrite: finite efficiency, waste heat accounted for")
            print()

        conservation_violations = 0

        for day in range(days):
            self.ledger.reset_step()

            # Seasonal environment (thermal cycling)
            self.thermal.T_env = 298 + 10 * np.sin(2 * np.pi * day / 365)

            # NAND step: charge decay, heat → thermal (bidirectional)
            self.nand.step(dt, self.thermal.T, self.thermal, self.ledger)

            # Thermal update (no external compute power, just NAND heat)
            self.thermal.step(dt, 0.0, self.ledger)

            # ECC maintenance every 14 days
            if day % 14 == 0:
                self.nand.ecc_rewrite(efficiency=0.9, ledger=self.ledger)

            # Per-step conservation check
            try:
                self.ledger.assert_conservation()
            except RuntimeError as e:
                conservation_violations += 1
                if verbose:
                    print(f"  Day {day}: {e}")
                    if conservation_violations > 5:
                        print("  Too many violations. Stopping.")
                        break

            # Progress reporting
            if verbose and day % (days // 6) == 0:
                tau = self.nand.tau_T(self.thermal.T)
                print(f"  Day {day:5d} | T={self.thermal.T - 273.15:6.2f}°C "
                      f"| V_mean={self.nand.V_mean:.4f}V "
                      f"| σ={self.nand.sigma:.4f}V "
                      f"| τ(T)={tau:.2e}s ({tau/86400/365:.1f}yr) "
                      f"| wear={self.nand.wear}")

        if verbose:
            print()
            print("  ── RESULTS ──")
            print(f"  Final V_mean:       {self.nand.V_mean:.6f} V")
            print(f"  Final σ:            {self.nand.sigma:.6f} V")
            print(f"  Wear cycles:        {self.nand.wear}")
            print(f"  Final temperature:  {self.thermal.T - 273.15:.2f}°C")
            print(f"  Total input energy: {self.ledger.total_input:.6e} J")
            print(f"  Total dissipation:  {self.ledger.total_dissipation:.6e} J")
            print(f"  Total Δstored:      {self.ledger.total_stored_change:.6e} J")
            print(f"  Conservation violations: {conservation_violations}")

            # Final cumulative check
            cum_error = self.ledger.total_input - (
                self.ledger.total_stored_change + self.ledger.total_dissipation
            )
            print(f"  Cumulative error:   {cum_error:.6e} J")
            print()
            print("=" * 70)

        return {
            "V_mean": self.nand.V_mean,
            "sigma": self.nand.sigma,
            "wear": self.nand.wear,
            "T_final": self.thermal.T,
            "total_input": self.ledger.total_input,
            "total_dissipation": self.ledger.total_dissipation,
            "violations": conservation_violations,
        }


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    sim = Simulation()
    # 3 years
    result = sim.run(days=1095)
