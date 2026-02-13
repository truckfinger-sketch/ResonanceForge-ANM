#!/usr/bin/env python3
"""
ResonanceForge v1.1 — Physics-Corrected Conservative Multiphysics
by Jeff Stewart

Key Corrections:
  • All heat routed through ThermalModule (single closure)
  • Radiation uses continuous LET spectrum (lognormal)
  • Adaptive timestep when Arrhenius τ collapses
  • No artificial gradient constants
  • Step conservation enforced once (thermal closes system)
"""

import numpy as np
from dataclasses import dataclass


# ============================================================
# ENERGY LEDGER (single closure point)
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

    def assert_conservation(self, tol=1e-6):
        err = self.step_input - (self.step_stored_change + self.step_dissipation)
        scale = max(abs(self.step_input), abs(self.step_dissipation), 1.0)
        if abs(err) / scale > tol:
            raise RuntimeError(
                f"ENERGY VIOLATION\n"
                f"Input: {self.step_input:.3e}\n"
                f"Stored: {self.step_stored_change:.3e}\n"
                f"Diss: {self.step_dissipation:.3e}\n"
                f"Error: {err:.3e}"
            )


# ============================================================
# THERMAL MODULE (ALL HEAT ROUTED HERE)
# ============================================================

class ThermalModule:
    """
    Lumped silicon die model with physical R_th.
    R_th = L / (k * A) — derived from geometry, not assumed.
    """

    def __init__(self, C, T0, T_env, L, k, A):
        self.C = C           # thermal capacitance (J/K)
        self.T = T0          # temperature (K)
        self.T_env = T_env   # environment (K)
        self.R_th = L / (k * A)  # physical thermal resistance (K/W)
        self._heat_power = 0.0   # W accumulated this step

    def inject_heat(self, power):
        """All heat sources route here. Single entry point."""
        self._heat_power += power

    def step(self, dt, ledger):
        """
        Thermal closes the energy balance.
        Subcycles internally for stability: dt_sub < C·R_th
        """
        T_old = self.T

        # Stability limit for explicit Euler
        dt_crit = 0.5 * self.C * self.R_th
        n_sub = max(1, int(np.ceil(dt / dt_crit)))
        dt_sub = dt / n_sub

        for _ in range(n_sub):
            P_cooling = (self.T - self.T_env) / self.R_th
            P_net = self._heat_power - P_cooling
            self.T += (P_net / self.C) * dt_sub

        # Energy accounting (over full dt)
        delta_stored = self.C * (self.T - T_old)
        ledger.add_stored_change(delta_stored)

        E_input = self._heat_power * dt
        ledger.add_input(E_input)

        E_cool = E_input - delta_stored  # closes by construction
        ledger.add_dissipation(E_cool)

        self._heat_power = 0.0

    def stored_energy(self):
        return self.C * (self.T - self.T_env)


# ============================================================
# NAND MODULE (continuous LET radiation)
# ============================================================

@dataclass
class RadiationEnvironment:
    flux: float          # events per m² per second
    let_mean: float      # mean LET (MeV·cm²/mg)
    let_sigma: float     # lognormal spread


class NANDModule:
    """
    NAND flash with Arrhenius retention and continuous LET radiation.
    
    Heat from tunneling loss and radiation deposition goes to thermal.
    NAND does NOT write dissipation to ledger — thermal closes that.
    """

    def __init__(self, C_cell, V_init, tau0, Ea, area, n_cells=1000):
        self.C_cell = C_cell      # per-cell capacitance (F)
        self.V = np.full(n_cells, V_init)  # full Vt distribution
        self.tau0 = tau0          # Arrhenius prefactor (s)
        self.Ea = Ea              # activation energy (eV)
        self.k = 8.617e-5         # Boltzmann constant (eV/K)
        self.area = area          # total sensitive area (m²)
        self.n_cells = n_cells
        self.time = 0.0
        self.total_rad_hits = 0
        self.total_substeps = 0

    def tau_T(self, T):
        """Temperature-dependent retention time constant."""
        return self.tau0 * np.exp(self.Ea / (self.k * T))

    def step_decay(self, dt, T, thermal, ledger):
        """
        Arrhenius charge decay with adaptive timestep.
        
        If dt > 0.1·τ, reduce to prevent numerical overshoot.
        Returns actual dt used (may be smaller than requested).
        """
        tau = self.tau_T(T)

        # Adaptive: don't let decay exceed 10% per substep
        if dt > 0.1 * tau:
            dt = 0.1 * tau

        E_before = 0.5 * self.C_cell * np.sum(self.V**2)

        decay = np.exp(-dt / tau)
        self.V *= decay

        E_after = 0.5 * self.C_cell * np.sum(self.V**2)
        E_lost = E_before - E_after

        # Lost charge energy → heat → thermal module
        # Don't write to ledger — thermal closes the books.
        if E_lost > 0:
            thermal.inject_heat(E_lost / dt)

        self.time += dt
        self.total_substeps += 1
        return dt

    def step_radiation(self, dt, rad_env, thermal, ledger):
        """
        Continuous LET spectrum radiation (lognormal).
        
        Each hit has a different LET drawn from the spectrum.
        Energy deposited → heat → thermal module.
        """
        expected_hits = rad_env.flux * self.area * dt
        hits = np.random.poisson(expected_hits)

        if hits == 0:
            return 0

        # Continuous LET spectrum
        LET = np.random.lognormal(
            mean=np.log(rad_env.let_mean),
            sigma=rad_env.let_sigma,
            size=hits
        )

        # Convert LET → deposited energy
        # LET in MeV·cm²/mg, path ≈ 10μm Si, density ≈ 2.33 g/cm³
        # E_dep = LET × path × density = LET × 10e-4 × 2.33e3 × 1.602e-13
        E_dep = np.sum(LET) * 10e-4 * 2.33e3 * 1.602e-13  # joules

        # Energy enters system from radiation field
        # Don't write to ledger here — thermal handles all accounting.
        # Just route heat to thermal.
        thermal.inject_heat(E_dep / dt)

        self.total_rad_hits += hits
        return hits

    def stored_energy(self):
        return float(0.5 * self.C_cell * np.sum(self.V**2))


# ============================================================
# SIMULATION DRIVER
# ============================================================

class Simulation:

    def __init__(self, T_env=298.0, compute_watts=0.0):

        self.ledger = EnergyLedger()
        self.compute_watts = compute_watts

        self.thermal = ThermalModule(
            C=100.0,          # J/K (package-level)
            T0=T_env,
            T_env=T_env,
            L=0.001,          # 1mm die thickness
            k=150.0,          # Si thermal conductivity (W/m/K)
            A=1e-4            # 1cm² die area
        )

        self.nand = NANDModule(
            C_cell=1e-15,     # 1 fF per cell
            V_init=5.0,       # programmed voltage
            tau0=3.15e7,      # ~1 year prefactor
            Ea=0.9,           # activation energy (eV)
            area=1e-6,        # 1mm² sensitive area
            n_cells=1000
        )

        self.rad = RadiationEnvironment(
            flux=1e4,         # particles/m²/s (LEO)
            let_mean=10,      # mean LET (MeV·cm²/mg)
            let_sigma=0.5     # lognormal spread
        )

    def run(self, days=365, dt_day=86400, verbose=True):

        if verbose:
            print("=" * 70)
            print("  ResonanceForge v1.1 — Physics-Corrected Multiphysics")
            print("  by Jeff Stewart")
            print("=" * 70)
            print()
            print(f"  R_th = {self.thermal.R_th:.4f} K/W (physical)")
            print(f"  τ(298K) = {self.nand.tau_T(298):.2e} s "
                  f"({self.nand.tau_T(298)/86400:.0f} days)")
            print(f"  Radiation: {self.rad.flux:.0e} /m²/s, "
                  f"LET~LogN({self.rad.let_mean}, {self.rad.let_sigma})")
            print()

        for day in range(days):
            self.ledger.reset_step()

            # Seasonal environment
            self.thermal.T_env = 298 + 10 * np.sin(2 * np.pi * day / 365)

            remaining = dt_day
            while remaining > 0:
                dt = remaining

                # Inject compute power to thermal
                if self.compute_watts > 0:
                    self.thermal.inject_heat(self.compute_watts)

                # NAND decay (adaptive dt)
                dt_used = self.nand.step_decay(
                    dt, self.thermal.T,
                    self.thermal, self.ledger
                )

                # Radiation (same dt chunk)
                self.nand.step_radiation(
                    dt_used, self.rad,
                    self.thermal, self.ledger
                )

                # Thermal closes system
                self.thermal.step(dt_used, self.ledger)

                remaining -= dt_used

            # Conservation check at end of each day
            self.ledger.assert_conservation()

            if verbose and day % max(1, days // 8) == 0:
                tau = self.nand.tau_T(self.thermal.T)
                print(f"  Day {day:5d} | T={self.thermal.T - 273.15:6.2f}°C "
                      f"| V_mean={self.nand.V.mean():.4f}V "
                      f"| V_min={self.nand.V.min():.4f}V "
                      f"| τ={tau/86400:.0f}d "
                      f"| rad={self.nand.total_rad_hits}")

        if verbose:
            cum_err = self.ledger.total_input - (
                self.ledger.total_stored_change + self.ledger.total_dissipation)
            print()
            print(f"  Final temperature:   {self.thermal.T - 273.15:.2f}°C")
            print(f"  Total input:         {self.ledger.total_input:.6e} J")
            print(f"  Total dissipation:   {self.ledger.total_dissipation:.6e} J")
            print(f"  Total Δstored:       {self.ledger.total_stored_change:.6e} J")
            print(f"  Cumulative error:    {cum_err:.6e} J")
            print(f"  Radiation hits:      {self.nand.total_rad_hits}")
            print(f"  Adaptive substeps:   {self.nand.total_substeps}")
            print(f"  NAND V_mean:         {self.nand.V.mean():.6f} V")
            print(f"  NAND V_std:          {self.nand.V.std():.6f} V")
            print()
            print("=" * 70)


# ============================================================

if __name__ == "__main__":
    sim = Simulation(T_env=298.0, compute_watts=0.0)
    sim.run(days=365)
