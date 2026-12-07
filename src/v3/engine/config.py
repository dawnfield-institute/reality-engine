"""SimulationConfig — all tuneable parameters in one place."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch

# Source constants from fracton (canonical), with local fallback
try:
    from fracton.constants import PHI as _PHI
    from fracton.constants.mathematical import XI_DISCRETE as _XI
except ImportError:
    _PHI = (1 + math.sqrt(5)) / 2
    _XI = 1 + math.pi / 55


@dataclass
class SimulationConfig:
    """Central configuration for a simulation run.

    Grid geometry, physical constants, operator toggles, and dashboard settings.
    """

    # --- grid geometry ---------------------------------------------------
    nu: int = 128
    nv: int = 32

    # --- physical constants (derived from DFT, not tuneable) -------------
    xi: float = _XI                 # Ξ — universal balance constant (1 + π/55)
    phi: float = _PHI               # φ — golden ratio
    alpha_pac: float = 0.964       # PAC memory coefficient
    lambda_freq: float = 0.020     # λ — universal frequency (Hz)

    # --- evolution parameters (adaptive can override) --------------------
    dt: float = 0.001              # Base time step
    gamma_damping: float = 0.01    # RBF damping coefficient (adaptive updates this)
    field_scale: float = 20.0      # Soft clamp boundary
    noise_scale: float = 0.01      # Thermal noise amplitude fraction
    t_min: float = 0.1             # Temperature floor
    t_max: float = 10.0            # Temperature ceiling

    # --- conservation ----------------------------------------------------
    # When True (default), NormalizationOperator forces the global total back to its
    # first-tick value whenever drift exceeds 1e-8. That correction fires on ~99.8% of
    # ticks, so the residual it removes is never observed.
    #
    # Set False to let PAC drift freely and measure it. This is the instrument for
    # POC-01 (v4): whether the residual saturates at a finite non-zero value (an
    # attractor) or scales toward zero under refinement (discretization error). Noether
    # motivates the question — the engine also exhibits running couplings, i.e.
    # time-varying law, which breaks the time-translation invariance exact conservation
    # would follow from.
    #
    # The default is True so that existing behaviour, and the 138-test suite, are
    # unchanged.
    enforce_pac: bool = True

    # --- memory dynamics -------------------------------------------------
    mass_gen_coeff: float = 0.63   # Mass generation coefficient
    quantum_pressure_coeff: float = 0.020  # retuned with de-actualization active
    mass_diffusion_coeff: float = 0.0005
    deactualization_rate: float = 0.025  # η — memory fading rate (PAC cycle completion, spike 04 optimal)

    # --- confluence ------------------------------------------------------
    confluence_weight: float = 0.3  # Blend factor for confluence step
    confluence_every: int = 1       # Apply confluence every N ticks

    # --- actualization (MAR-derived) ---------------------------------------
    enable_actualization: bool = True    # Use actualization gate vs raw Euler
    actualization_threshold: float = 0.05  # MAR threshold in field units
    actualization_tree_depth: int = 6      # PAC tree redistribution depth

    # --- refractory (dft M16 exp_01; RefractoryOperator, not in CANONICAL) --
    # damping: gate suppression per unit R, in field units. cap: R ceiling (inherited from
    # brain.py's QPL and registered as unjustified — see M16 exp_01 T4).
    refractory_damping: float = 0.0
    refractory_cap: float = 2.0
    # Global suppression budget (M19 exploration): when set, the field-wide excess
    # sum(R - 1) is held to at most refractory_budget * cells by rescaling every cell's
    # excess after growth, so a cell gaining suppression takes it from the whole.
    refractory_budget: Optional[float] = None
    # --- pruning by productivity (M19; PruningOperator, not in CANONICAL) ---
    # A collapse is productive when the reinjection it generates feeds new collapses
    # (a neighbour fires on the next tick). Memory where the productivity trace is
    # below the field mean is erased at pruning_rate * (1 - prod/mean), back to E+I.
    pruning_rate: float = 0.0
    pruning_window: int = 50
    # Cascade horizon in ticks: productivity counts descendant firings `pruning_horizon`
    # generations on (1 = a neighbour fires on the next tick).
    pruning_horizon: int = 1
    # How productivity is scaled before it is judged against the field mean: "raw" (counts),
    # or "log" (log1p), which keeps long horizons' heavy-tailed path counts from letting a
    # few cells set the mean.
    pruning_score: str = "raw"
    # Where the pruned memory goes back (M19 exp_09; the potential of pruned lineages is part of
    # the cycle). Spread: "local" (default, the erasing cell) or "tree" (the PAC tree that collapse
    # uses, depth actualization_tree_depth) or "hierarchy" (below). Form: "equal" (default, half to E and half to I, which
    # leaves E-I and so new imbalance unchanged) or "potential" (all to I, the potential side in the
    # SEC mapping, A = E, P = I). Defaults reproduce the original operator bit for bit.
    pruning_return_spread: str = "local"
    pruning_return_form: str = "equal"
    # Hierarchical return (M19 exp_10): spread "hierarchy" pools the pruned potential up a bounded
    # tree of scopes (cell -> block for each size in pruning_return_levels -> field). At each scope
    # 1/phi of the pool is placed among that scope's cells and 1/phi^2 passes up to the parent (the
    # per-hop attenuation confluent identity measured); the field places all of what reaches it.
    # Placement weight within a scope (pruning_return_weight): "uniform", "distinct" (|E-I minus
    # the scope's mean|, identity as complement), or "equilibrium" (1/(1 + |E-I|/mean|E-I|), cells
    # with least imbalance). Weighting by contribution would be the local return exactly, so it is
    # not offered. Form "amplify" adds the return to whichever of E, I is larger (grows |E-I|).
    pruning_return_levels: tuple = (4, 16)
    pruning_return_weight: str = "uniform"
    # How the engine's other erasure channels return memory (M19 exp_14): deactualization (memory
    # fading where disequilibrium resolves) and the hard M cap. "equal" (default): half to E and
    # half to I, which leaves E - I unchanged. "potential": all to I, the potential side, the same
    # law the pruning return uses. A sum-neutral shift, so E + I + M is exact either way.
    erasure_return_form: str = "equal"
    # Diagnosis (M19 exp_18): hold the reference the pruning score is judged against at a fixed value
    # instead of the live field mean. The live mean is the operator's one global term: a local event
    # shifts it and every cell's pruning moves at once. None (default) = live mean, bit-identical.
    pruning_mean_fixed: Optional[float] = None

    # --- operator toggles ------------------------------------------------
    enable_thermal_noise: bool = True
    enable_confluence: bool = True
    enable_adaptive: bool = True
    enable_normalization: bool = True

    # --- dashboard -------------------------------------------------------
    dashboard_port: int = 8050
    dashboard_update_every: int = 5  # Send state to dashboard every N ticks

    # --- device ----------------------------------------------------------
    device: Optional[torch.device] = None

    # --- randomness ------------------------------------------------------
    # When `seed` is set, the Engine gives itself a private torch.Generator (stored in
    # `rng`) and ThermalNoiseOperator draws from it. Engines then own their randomness:
    # two engines with the same seed stepped in lockstep stay identical, and a clone
    # carries the generator state. When `seed` is None (default) noise draws from the
    # global torch RNG exactly as before — bit-for-bit (tests/v3/
    # test_structural_memory_instruments.py enforces this).
    seed: Optional[int] = None
    rng: Optional[torch.Generator] = field(default=None, repr=False, compare=False)

    def get_device(self) -> torch.device:
        if self.device is not None:
            return self.device
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
