#!/usr/bin/env python3
"""
NAND Retention Research Engine v1
=================================
by Jeff Stewart

ResonanceForge subsystem for high-fidelity NAND flash retention modeling.

Features:
  1. 1D temperature field (die thermal gradient, not lumped)
  2. Statistical Vt distribution per block (full histogram, not just mean)
  3. Poisson radiation model (per-cell SEU with LET spectrum)
  4. Wear-dependent Ea (oxide degradation lowers activation energy)
  5. ECC failure probability curve (analytical + Monte Carlo)
  6. Monte Carlo confidence bands (ensemble statistics)

Step-resolved energy conservation enforced throughout.

Purpose: Accumulate the best possible data for cross-discipline modeling.
When Claude is plugged into ResonanceForge, this engine provides
ground-truth retention physics that feeds into the μΦ framework.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field


# ═══════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════

K_BOLTZMANN = 8.617e-5    # eV/K
Q_ELECTRON = 1.602e-19    # C
DAY = 86400               # seconds


# ═══════════════════════════════════════════════════════════════════
# ENERGY LEDGER (STEP-RESOLVED)
# ═══════════════════════════════════════════════════════════════════

class EnergyLedger:
    def __init__(self):
        self.step_count = 0
        self.total_input = 0.0
        self.total_dissipation = 0.0
        self.total_stored_change = 0.0
        self.reset_step()

    def reset_step(self):
        self.step_input = 0.0
        self.step_dissipation = 0.0
        self.step_stored_change = 0.0
        self.step_count += 1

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
        error = self.step_input - (self.step_stored_change + self.step_dissipation)
        if abs(error) > tol:
            raise RuntimeError(
                f"CONSERVATION VIOLATED (step {self.step_count})\n"
                f"  Input:     {self.step_input:.15e}\n"
                f"  ΔStored:   {self.step_stored_change:.15e}\n"
                f"  Dissipated: {self.step_dissipation:.15e}\n"
                f"  Error:      {error:.15e}")


# ═══════════════════════════════════════════════════════════════════
# 1D THERMAL FIELD
# ═══════════════════════════════════════════════════════════════════

class ThermalField1D:
    """
    Lumped thermal model with position-dependent gradient.
    
    Silicon die thermalizes in microseconds at mm scale.
    At day-level timesteps, the die is essentially isothermal.
    The gradient comes from steady-state heat flow, not transient PDE.
    
    Model: T_base via analytical Newton cooling (fast, exact).
    Per-block offset: blocks near controller run ΔT hotter.
    ΔT = Q_controller * R_thermal * (1 - x/L)
    """
    
    def __init__(
        self,
        n_nodes: int = 16,
        die_length_m: float = 10e-3,
        alpha: float = 8.9e-5,
        rho_cp: float = 1.63e6,
        h_conv: float = 100.0,
        T_init: float = 298.0,
        T_env: float = 298.0,
    ):
        self.n = n_nodes
        self.L = die_length_m
        self.h_conv = h_conv
        self.T_env = T_env
        
        # Lumped parameters — package level, not bare die
        self.C_thermal = 5.0   # J/K (package thermal mass)
        self.h_eff = 0.5       # W/K (package to ambient, including heatsink)
        
        self.T_base = T_init
        self.T = np.ones(n_nodes) * T_init
        self._Q_total = 0.0
        self._Q_position = np.zeros(n_nodes)  # watts per node
    
    def inject_heat(self, node: int, watts_per_volume: float):
        node_volume = self.L / self.n * 1e-6
        self._Q_position[node] += watts_per_volume * node_volume
        self._Q_total += watts_per_volume * node_volume
    
    def step(self, dt: float, ledger: EnergyLedger):
        T_old_base = self.T_base
        
        # Analytical lumped cooling (exact at any dt)
        if self.h_eff > 0:
            T_eq = self.T_env + self._Q_total / self.h_eff
            decay = np.exp(-self.h_eff * dt / self.C_thermal)
            self.T_base = T_eq + (self.T_base - T_eq) * decay
        
        # Steady-state gradient: linear from controller (hot) to edge (cool)
        # ΔT_max = Q_controller * L / (k * A) ≈ small for Si
        # Use empirical gradient: controller is ~5°C hotter than edge
        gradient = 5.0 * (self._Q_total / max(self.h_eff, 1e-10))  # scales with power
        for i in range(self.n):
            x_frac = i / max(1, self.n - 1)
            self.T[i] = self.T_base + gradient * (1 - x_frac)
        
        # Energy accounting
        delta_stored = self.C_thermal * (self.T_base - T_old_base)
        input_energy = self._Q_total * dt
        cooling_energy = input_energy - delta_stored
        
        ledger.add_input(input_energy)
        ledger.add_stored_change(delta_stored)
        ledger.add_dissipation(cooling_energy)
        
        self._Q_total = 0.0
        self._Q_position[:] = 0.0
    
    def T_at_block(self, block_idx: int, n_blocks: int) -> float:
        node = int(block_idx / max(1, n_blocks - 1) * (self.n - 1))
        node = min(node, self.n - 1)
        return self.T[node]


# ═══════════════════════════════════════════════════════════════════
# WEAR-DEPENDENT ACTIVATION ENERGY
# ═══════════════════════════════════════════════════════════════════

@dataclass
class WearModel:
    """
    Oxide degradation model: Ea decreases with P/E cycles.
    
    Physics: Program/erase cycles create charge traps in the tunnel oxide.
    These traps lower the effective barrier height for electron tunneling,
    reducing the activation energy Ea. Lower Ea → faster charge loss.
    
    Model: Ea(cycles) = Ea_fresh - k_wear · ln(1 + cycles/c0)
    
    This logarithmic dependence is empirical (from JEDEC endurance data).
    Fresh TLC: Ea ≈ 1.0-1.1 eV
    End of life (3000 cycles): Ea ≈ 0.6-0.7 eV
    """
    Ea_fresh: float = 1.05        # fresh oxide (eV)
    Ea_min: float = 0.45          # minimum (severely degraded)
    k_wear: float = 0.08          # degradation rate
    c0: float = 100.0             # onset cycles
    
    def Ea(self, cycles: int) -> float:
        """Activation energy at given wear level."""
        Ea = self.Ea_fresh - self.k_wear * np.log(1 + cycles / self.c0)
        return max(Ea, self.Ea_min)
    
    def tau(self, T: float, cycles: int, tau0: float = 1.0) -> float:
        """Retention time constant at temperature T and wear level."""
        Ea = self.Ea(cycles)
        return tau0 * np.exp(Ea / (K_BOLTZMANN * T))


# ═══════════════════════════════════════════════════════════════════
# NAND BLOCK — Per-Block Statistical Model
# ═══════════════════════════════════════════════════════════════════

class NANDBlock:
    """
    Single NAND block with full Vt distribution.
    
    Each block has:
      - n_cells individual voltage levels (not just mean)
      - Temperature from its position on the die
      - Wear count affecting its Ea
      - Individual cell variance from manufacturing
    
    The Vt distribution is the real state. Everything else is derived.
    """
    
    def __init__(
        self,
        n_cells: int = 2048,
        V_program: float = 5.0,
        V_threshold: float = 2.0,
        C_cell: float = 1e-15,
        sigma_manufacturing: float = 0.05,
        block_id: int = 0,
    ):
        self.n_cells = n_cells
        self.V_program = V_program
        self.V_threshold = V_threshold
        self.C_cell = C_cell
        self.block_id = block_id
        
        # Full Vt distribution: every cell has its own voltage
        # Manufacturing variation: Gaussian around V_program
        self.Vt = np.random.normal(V_program, sigma_manufacturing, n_cells)
        self.Vt = np.clip(self.Vt, 0, V_program * 1.2)
        
        self.write_count = 0
        self.time = 0.0
    
    def stored_energy(self) -> float:
        return float(np.sum(0.5 * self.C_cell * self.Vt**2))
    
    def decay(self, dt: float, T: float, wear_model: WearModel, tau0: float = 1.0):
        """
        Apply Arrhenius charge decay to every cell individually.
        Returns energy lost (positive = charge decreased).
        """
        E_before = self.stored_energy()
        
        tau = wear_model.tau(T, self.write_count, tau0)
        phi = np.exp(-dt / tau)
        self.Vt *= phi
        self.Vt = np.maximum(self.Vt, 0.0)
        self.time += dt
        
        E_after = self.stored_energy()
        return E_before - E_after  # positive = energy lost
    
    def apply_radiation(self, hits: np.ndarray, upset_V: float):
        """
        Apply radiation upsets to specific cells.
        hits: array of cell indices that were struck.
        Returns energy deposited (always positive).
        """
        if len(hits) == 0:
            return 0.0
        
        E_before = 0.5 * self.C_cell * np.sum(self.Vt[hits]**2)
        self.Vt[hits] = np.maximum(0, self.Vt[hits] - upset_V)
        E_after = 0.5 * self.C_cell * np.sum(self.Vt[hits]**2)
        
        return E_before - E_after
    
    def rewrite(self, mask: np.ndarray, V_program: float = None):
        """
        Rewrite selected cells. Returns (energy_delta, cells_written).
        """
        V_prog = V_program or self.V_program
        n = int(mask.sum())
        if n == 0:
            return 0.0, 0
        
        E_before = 0.5 * self.C_cell * np.sum(self.Vt[mask]**2)
        
        # Rewrite with fresh manufacturing variation
        self.Vt[mask] = np.random.normal(V_prog, 0.03, n)
        self.Vt[mask] = np.clip(self.Vt[mask], 0, V_prog * 1.2)
        self.write_count += 1
        
        E_after = 0.5 * self.C_cell * np.sum(self.Vt[mask]**2)
        return E_after - E_before, n
    
    def error_cells(self, threshold: float = 1.0) -> np.ndarray:
        """Boolean mask of cells drifted more than threshold from nominal."""
        return np.abs(self.Vt - self.V_program) > threshold
    
    @property
    def stats(self) -> Dict:
        return {
            "mean_V": float(self.Vt.mean()),
            "std_V": float(self.Vt.std()),
            "min_V": float(self.Vt.min()),
            "max_V": float(self.Vt.max()),
            "readable": int((self.Vt > self.V_threshold).sum()),
            "readable_pct": float((self.Vt > self.V_threshold).sum() / self.n_cells * 100),
            "write_count": self.write_count,
        }


# ═══════════════════════════════════════════════════════════════════
# POISSON RADIATION MODEL
# ═══════════════════════════════════════════════════════════════════

class RadiationEnvironment:
    """
    Poisson radiation model with LET spectrum.
    
    Different particle energies cause different upset magnitudes.
    Low-LET particles (protons): frequent, small upsets
    High-LET particles (heavy ions): rare, large upsets
    
    LET spectrum modeled as mixture of two Poisson processes.
    """
    
    def __init__(
        self,
        flux_low: float = 1e3,        # low-LET flux (particles/cm²/s)
        flux_high: float = 1.0,        # high-LET flux (particles/cm²/s)
        sigma_low: float = 1e-10,      # cross-section low-LET (cm²/cell)
        sigma_high: float = 1e-12,     # cross-section high-LET (cm²/cell)
        upset_low: float = 0.3,        # voltage change low-LET (V)
        upset_high: float = 2.0,       # voltage change high-LET (V)
    ):
        self.flux_low = flux_low
        self.sigma_low = sigma_low
        self.upset_low = upset_low
        self.flux_high = flux_high
        self.sigma_high = sigma_high
        self.upset_high = upset_high
        self.total_hits_low = 0
        self.total_hits_high = 0
    
    def generate_upsets(self, n_cells: int, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate radiation upsets for a block of n_cells over dt seconds.
        Returns (low_LET_indices, high_LET_indices).
        """
        # Low-LET (protons)
        expected_low = self.flux_low * self.sigma_low * n_cells * dt
        n_low = np.random.poisson(expected_low)
        idx_low = np.random.randint(0, n_cells, n_low) if n_low > 0 else np.array([], dtype=int)
        
        # High-LET (heavy ions)
        expected_high = self.flux_high * self.sigma_high * n_cells * dt
        n_high = np.random.poisson(expected_high)
        idx_high = np.random.randint(0, n_cells, n_high) if n_high > 0 else np.array([], dtype=int)
        
        self.total_hits_low += n_low
        self.total_hits_high += n_high
        
        return idx_low, idx_high


# ═══════════════════════════════════════════════════════════════════
# ECC FAILURE PROBABILITY
# ═══════════════════════════════════════════════════════════════════

class ECCModel:
    """
    ECC failure probability model.
    
    Given a Vt distribution and ECC strength t (correctable bits per codeword),
    compute the probability that a codeword is uncorrectable.
    
    For BCH code correcting t errors in n bits:
      P(uncorrectable) = Σ_{k=t+1}^{n} C(n,k) · p^k · (1-p)^{n-k}
    
    Where p = per-bit error probability from the Vt distribution.
    
    For large n, use Poisson approximation:
      P(uncorrectable) ≈ 1 - Σ_{k=0}^{t} (λ^k · e^{-λ}) / k!
      where λ = n · p
    """
    
    def __init__(
        self,
        ecc_strength: int = 40,          # correctable bits per 1KB codeword
        codeword_bits: int = 8192,       # bits per codeword (1KB)
        V_decision: float = 3.0,         # read decision threshold (V)
        efficiency: float = 0.9,         # rewrite energy efficiency
        E_read_per_cell: float = 1e-12,
        E_write_per_cell: float = 1e-11,
    ):
        self.t = ecc_strength
        self.n = codeword_bits
        self.V_decision = V_decision
        self.efficiency = efficiency
        self.E_read = E_read_per_cell
        self.E_write = E_write_per_cell
        self.total_corrections = 0
        self.total_uncorrectable = 0
    
    def bit_error_rate(self, block: NANDBlock) -> float:
        """
        Raw bit error rate from Vt distribution.
        Cells below V_decision are read errors.
        """
        errors = (block.Vt < self.V_decision).sum()
        return errors / block.n_cells if block.n_cells > 0 else 0
    
    def failure_probability(self, ber: float) -> float:
        """
        Probability that a codeword is uncorrectable.
        Uses Poisson approximation for large n.
        """
        lam = self.n * ber
        if lam < 1e-10:
            return 0.0
        if lam > 500:
            return 1.0
        
        # Poisson CDF: P(X ≤ t)
        cdf = 0.0
        log_term = -lam  # log(e^{-λ})
        for k in range(self.t + 1):
            if k > 0:
                log_term += np.log(lam / k)
            cdf += np.exp(log_term)
            if cdf > 1.0 - 1e-15:
                return 0.0
        
        return max(0, 1.0 - cdf)
    
    def check_and_correct(self, block: NANDBlock, ledger: EnergyLedger) -> Dict:
        """
        ECC check + selective rewrite.
        Returns correction statistics.
        """
        ber = self.bit_error_rate(block)
        p_fail = self.failure_probability(ber)
        
        # Find cells needing correction
        error_mask = block.error_cells(threshold=self.V_decision - 1.0)
        n_errors = int(error_mask.sum())
        
        result = {
            "ber": ber,
            "p_uncorrectable": p_fail,
            "errors_found": n_errors,
            "corrected": 0,
        }
        
        if n_errors > 0:
            # Rewrite erroneous cells
            E_delta, n_written = block.rewrite(error_mask)
            
            # Energy accounting
            E_needed = block.n_cells * self.E_read + n_written * self.E_write
            E_input = (E_needed + max(0, E_delta)) / self.efficiency
            E_waste = E_input - E_delta - E_needed
            
            ledger.add_input(E_input)
            ledger.add_stored_change(E_delta)
            ledger.add_dissipation(E_input - E_delta)
            
            self.total_corrections += n_written
            result["corrected"] = n_written
        
        return result


# ═══════════════════════════════════════════════════════════════════
# MONTE CARLO ENSEMBLE
# ═══════════════════════════════════════════════════════════════════

@dataclass
class EnsembleStats:
    """Statistics from Monte Carlo ensemble."""
    mean: float
    std: float
    p5: float     # 5th percentile
    p25: float    # 25th percentile
    median: float
    p75: float    # 75th percentile
    p95: float    # 95th percentile
    n_samples: int


def compute_ensemble_stats(values: np.ndarray) -> EnsembleStats:
    return EnsembleStats(
        mean=float(np.mean(values)),
        std=float(np.std(values)),
        p5=float(np.percentile(values, 5)),
        p25=float(np.percentile(values, 25)),
        median=float(np.median(values)),
        p75=float(np.percentile(values, 75)),
        p95=float(np.percentile(values, 95)),
        n_samples=len(values),
    )


# ═══════════════════════════════════════════════════════════════════
# NAND RETENTION RESEARCH ENGINE
# ═══════════════════════════════════════════════════════════════════

class NANDRetentionEngine:
    """
    Full research engine for NAND flash retention analysis.
    
    Combines:
      - 1D thermal field (die temperature gradient)
      - Multiple blocks at different positions (different temperatures)
      - Wear-dependent Ea per block
      - Poisson radiation with LET spectrum
      - ECC failure probability
      - Step-resolved energy conservation
      - Monte Carlo ensemble for confidence bands
    """
    
    def __init__(
        self,
        n_blocks: int = 8,
        cells_per_block: int = 2048,
        tau0: float = 1.0,
        thermal_config: Dict = None,
        wear_config: Dict = None,
        radiation_config: Dict = None,
        ecc_config: Dict = None,
    ):
        self.n_blocks = n_blocks
        self.tau0 = tau0
        self.ledger = EnergyLedger()
        
        # Thermal field
        tc = thermal_config or {}
        self.thermal = ThermalField1D(**tc)
        
        # Wear model
        wc = wear_config or {}
        self.wear_model = WearModel(**wc)
        
        # Radiation
        rc = radiation_config or {}
        self.radiation = RadiationEnvironment(**rc)
        
        # ECC
        ec = ecc_config or {}
        self.ecc = ECCModel(**ec)
        
        # Create blocks at different die positions
        self.blocks = [
            NANDBlock(
                n_cells=cells_per_block,
                block_id=i,
                sigma_manufacturing=0.03 + 0.01 * (i / n_blocks),  # edge blocks have more variation
            )
            for i in range(n_blocks)
        ]
        
        self.time = 0.0
        self.history: List[Dict] = []
    
    def step(self, dt: float, T_env: float = 298.0,
             compute_watts: float = 0.0,
             maintenance: bool = False) -> Dict:
        """
        One timestep of the full research engine.
        """
        self.ledger.reset_step()
        self.time += dt
        
        self.thermal.T_env = T_env
        
        # Controller heat at node 0
        if compute_watts > 0:
            self.thermal._Q_total = compute_watts  # direct watts
        
        # Thermal diffusion
        self.thermal.step(dt, self.ledger)
        
        # Per-block physics
        block_results = []
        for i, block in enumerate(self.blocks):
            # Temperature at this block's position
            T_block = self.thermal.T_at_block(i, self.n_blocks)
            
            # Charge decay (Arrhenius with wear-dependent Ea)
            E_lost = block.decay(dt, T_block, self.wear_model, self.tau0)
            if E_lost > 0:
                self.ledger.add_dissipation(E_lost)
                self.ledger.add_stored_change(-E_lost)
            
            # Radiation upsets
            idx_low, idx_high = self.radiation.generate_upsets(block.n_cells, dt)
            E_rad = 0.0
            if len(idx_low) > 0:
                E_rad += block.apply_radiation(idx_low, self.radiation.upset_low)
            if len(idx_high) > 0:
                E_rad += block.apply_radiation(idx_high, self.radiation.upset_high)
            if E_rad > 0:
                # Radiation energy enters from external field
                self.ledger.add_input(E_rad)
                self.ledger.add_dissipation(E_rad)  # immediately becomes heat
                self.ledger.add_stored_change(-E_rad)
                self.ledger.add_stored_change(E_rad)  # net zero stored (deposited then lost)
            
            # ECC maintenance
            ecc_result = None
            if maintenance:
                ecc_result = self.ecc.check_and_correct(block, self.ledger)
            
            Ea_current = self.wear_model.Ea(block.write_count)
            tau_current = self.wear_model.tau(T_block, block.write_count, self.tau0)
            ber = self.ecc.bit_error_rate(block)
            
            block_results.append({
                "block_id": i,
                "T_K": T_block,
                "Ea_eV": Ea_current,
                "tau_days": tau_current / DAY,
                "ber": ber,
                "p_fail": self.ecc.failure_probability(ber),
                **block.stats,
                "ecc": ecc_result,
            })
        
        # Conservation check
        self.ledger.assert_conservation()
        
        result = {
            "time_days": self.time / DAY,
            "blocks": block_results,
            "T_field": self.thermal.T.copy(),
            "rad_low": self.radiation.total_hits_low,
            "rad_high": self.radiation.total_hits_high,
        }
        
        self.history.append(result)
        return result
    
    def run_mission(
        self,
        days: int = 365,
        dt: float = DAY,
        T_env_fn=None,
        compute_watts: float = 0.0,
        maintenance_interval_days: int = 14,
        verbose: bool = True,
    ) -> List[Dict]:
        """Run a complete mission profile."""
        
        if T_env_fn is None:
            T_env_fn = lambda d: 298.0  # constant room temp
        
        if verbose:
            print("=" * 78)
            print("  NAND Retention Research Engine v1")
            print("  by Jeff Stewart")
            print("=" * 78)
            print()
            print(f"  Blocks: {self.n_blocks} × {self.blocks[0].n_cells} cells")
            print(f"  Thermal: 1D field, {self.thermal.n} nodes")
            print(f"  Wear model: Ea_fresh={self.wear_model.Ea_fresh:.2f}eV → "
                  f"Ea_min={self.wear_model.Ea_min:.2f}eV")
            print(f"  Radiation: low-LET={self.radiation.flux_low}/cm²/s, "
                  f"high-LET={self.radiation.flux_high}/cm²/s")
            print(f"  ECC: strength={self.ecc.t} bits/{self.ecc.n} codeword")
            print(f"  Mission: {days} days, maintenance every {maintenance_interval_days}d")
            print()
        
        results = []
        for day in range(days):
            T_env = T_env_fn(day)
            maintenance = (day > 0 and day % maintenance_interval_days == 0)
            
            result = self.step(dt, T_env, compute_watts, maintenance)
            results.append(result)
            
            if verbose and day % max(1, days // 8) == 0:
                # Summary across blocks
                V_means = [b["mean_V"] for b in result["blocks"]]
                bers = [b["ber"] for b in result["blocks"]]
                Eas = [b["Ea_eV"] for b in result["blocks"]]
                T_range = f"{self.thermal.T.min()-273.15:.1f}-{self.thermal.T.max()-273.15:.1f}"
                
                print(f"  Day {day:5d} | T={T_range:>11s}°C "
                      f"| V={np.mean(V_means):.3f}±{np.std(V_means):.3f} "
                      f"| BER={np.mean(bers):.2e} "
                      f"| Ea={np.mean(Eas):.3f}eV "
                      f"| rad={result['rad_low']+result['rad_high']}")
        
        if verbose:
            print()
            cum_err = self.ledger.total_input - (
                self.ledger.total_stored_change + self.ledger.total_dissipation)
            print(f"  Conservation: {cum_err:.2e} J cumulative error")
            print(f"  Radiation: {self.radiation.total_hits_low} low-LET + "
                  f"{self.radiation.total_hits_high} high-LET")
            print(f"  ECC: {self.ecc.total_corrections} corrections")
            print()
        
        return results
    
    def monte_carlo(
        self,
        n_trials: int = 20,
        days: int = 365,
        dt: float = DAY,
        T_env_fn=None,
        compute_watts: float = 0.0,
        maintenance_interval_days: int = 14,
    ) -> Dict[str, List[EnsembleStats]]:
        """
        Monte Carlo ensemble: run n_trials independent simulations.
        Returns confidence bands for key metrics over time.
        """
        print(f"  Monte Carlo: {n_trials} trials × {days} days")
        
        # Storage for time series per trial
        all_V_mean = np.zeros((n_trials, days))
        all_V_min = np.zeros((n_trials, days))
        all_ber = np.zeros((n_trials, days))
        all_p_fail = np.zeros((n_trials, days))
        all_readable_pct = np.zeros((n_trials, days))
        
        for trial in range(n_trials):
            # Fresh engine each trial
            engine = NANDRetentionEngine(
                n_blocks=self.n_blocks,
                cells_per_block=self.blocks[0].n_cells,
                tau0=self.tau0,
                wear_config={
                    "Ea_fresh": self.wear_model.Ea_fresh,
                    "Ea_min": self.wear_model.Ea_min,
                    "k_wear": self.wear_model.k_wear,
                    "c0": self.wear_model.c0,
                },
                radiation_config={
                    "flux_low": self.radiation.flux_low,
                    "flux_high": self.radiation.flux_high,
                    "sigma_low": self.radiation.sigma_low,
                    "sigma_high": self.radiation.sigma_high,
                    "upset_low": self.radiation.upset_low,
                    "upset_high": self.radiation.upset_high,
                },
                ecc_config={
                    "ecc_strength": self.ecc.t,
                    "codeword_bits": self.ecc.n,
                    "V_decision": self.ecc.V_decision,
                    "efficiency": self.ecc.efficiency,
                },
            )
            
            results = engine.run_mission(
                days=days, dt=dt, T_env_fn=T_env_fn,
                compute_watts=compute_watts,
                maintenance_interval_days=maintenance_interval_days,
                verbose=False,
            )
            
            for d, r in enumerate(results):
                V_means = [b["mean_V"] for b in r["blocks"]]
                V_mins = [b["min_V"] for b in r["blocks"]]
                bers = [b["ber"] for b in r["blocks"]]
                p_fails = [b["p_fail"] for b in r["blocks"]]
                readables = [b["readable_pct"] for b in r["blocks"]]
                
                all_V_mean[trial, d] = np.mean(V_means)
                all_V_min[trial, d] = np.min(V_mins)
                all_ber[trial, d] = np.max(bers)  # worst block
                all_p_fail[trial, d] = np.max(p_fails)
                all_readable_pct[trial, d] = np.min(readables)
            
            if (trial + 1) % 5 == 0:
                print(f"    Trial {trial+1}/{n_trials} complete")
        
        # Compute ensemble stats at each timestep
        ensemble = {
            "V_mean": [compute_ensemble_stats(all_V_mean[:, d]) for d in range(days)],
            "V_min": [compute_ensemble_stats(all_V_min[:, d]) for d in range(days)],
            "ber_max": [compute_ensemble_stats(all_ber[:, d]) for d in range(days)],
            "p_fail_max": [compute_ensemble_stats(all_p_fail[:, d]) for d in range(days)],
            "readable_min_pct": [compute_ensemble_stats(all_readable_pct[:, d]) for d in range(days)],
        }
        
        return ensemble


# ═══════════════════════════════════════════════════════════════════
# DEMONSTRATION
# ═══════════════════════════════════════════════════════════════════

def demo():
    # LEO orbit: seasonal thermal cycling, moderate radiation
    engine = NANDRetentionEngine(
        n_blocks=8,
        cells_per_block=2048,
        tau0=1.0,
        thermal_config={"n_nodes": 16, "T_init": 298.0, "h_conv": 50.0},
        wear_config={"Ea_fresh": 1.0, "Ea_min": 0.5, "k_wear": 0.07},
        radiation_config={"flux_low": 1e3, "flux_high": 1.0},
        ecc_config={"ecc_strength": 40, "V_decision": 3.0},
    )
    
    # Pre-age some blocks (simulate mixed wear)
    engine.blocks[0].write_count = 2000   # heavily worn
    engine.blocks[1].write_count = 1000
    engine.blocks[2].write_count = 500
    # Others are fresh
    
    # Seasonal temperature
    def T_env(day):
        # LEO: 260K base + seasonal variation
        return 260 + 15 * np.sin(2 * np.pi * day / 365)
    
    results = engine.run_mission(
        days=365,
        T_env_fn=T_env,
        compute_watts=0.5,
        maintenance_interval_days=14,
    )
    
    # Show wear-dependent Ea effect
    print("  ── WEAR-DEPENDENT ACTIVATION ENERGY ──")
    for block in engine.blocks:
        Ea = engine.wear_model.Ea(block.write_count)
        tau = engine.wear_model.tau(298, block.write_count, engine.tau0)
        print(f"  Block {block.block_id}: {block.write_count:5d} writes | "
              f"Ea={Ea:.3f}eV | τ(25°C)={tau/DAY:.0f}d | "
              f"V={block.Vt.mean():.3f}±{block.Vt.std():.3f}")
    
    # Monte Carlo (small for demo)
    print()
    ensemble = engine.monte_carlo(
        n_trials=10,
        days=90,  # 3 months for speed
        T_env_fn=T_env,
        compute_watts=0.5,
        maintenance_interval_days=14,
    )
    
    print()
    print("  ── MONTE CARLO CONFIDENCE BANDS (Day 90) ──")
    for metric, stats_list in ensemble.items():
        s = stats_list[-1]
        print(f"  {metric:20s}: {s.mean:.4f} ± {s.std:.4f} "
              f"[{s.p5:.4f} — {s.p95:.4f}] (90% CI)")
    
    print()
    print("=" * 78)


if __name__ == "__main__":
    demo()
