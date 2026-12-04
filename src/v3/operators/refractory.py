"""RefractoryOperator — accumulating local refractory (dft M16 exp_01, M19 Block A3).

brain.py's QPL, ported as registered in dawn-field-theory
milestone16/journals/2026-08-14_exp01_prereg_v2.md and its damping-range addendum
(milestone19/journals/2026-12-02_blockA_registration.md §5):

    R  initialised to 1.0, multiplied by Xi (XI_ANALYTIC, from fracton) at each
       actualization event, capped at config.refractory_cap
    n  per-cell actualization count (brain.py's `time`)
    the drive is suppressed by R * damping at the actualization gate on the next tick

Runs AFTER ActualizationOperator: it reads this tick's `actualize_mask`, updates R and n,
and publishes `refractory_offset` for the next tick's gate. The uniform baseline
suppression at R = 1 is part of the registered shape and is not corrected.

Not in CANONICAL. Declared in pipelines.UNUSED; experiments insert it explicitly.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from src.v3.engine.state import FieldState
from src.v3.engine.config import SimulationConfig
from src.v3.engine.event_bus import EventBus

try:
    from fracton.constants.mathematical import XI_ANALYTIC as _XI_ANALYTIC
except ImportError:  # same value, derived: Euler-Mascheroni gamma + ln(phi)
    _XI_ANALYTIC = 0.5772156649015329 + math.log((1 + math.sqrt(5)) / 2)

XI_GROWTH = _XI_ANALYTIC


class RefractoryOperator:

    @property
    def name(self) -> str:
        return "refractory"

    @torch.no_grad()
    def __call__(self, state: FieldState, config: SimulationConfig,
                 bus: Optional[EventBus] = None) -> FieldState:
        R = state.R if state.R is not None else torch.ones_like(state.E)
        n = state.n if state.n is not None else torch.zeros_like(state.E)

        mask = state.metrics.get("actualize_mask")
        if isinstance(mask, torch.Tensor):
            R = torch.where(mask, torch.clamp(R * XI_GROWTH, max=config.refractory_cap), R)
            n = n + mask.to(n.dtype)

        budget_scale = 1.0
        if config.refractory_budget is not None:
            # Global reconciliation (the PAC move, as in the v4 ledger's per-particle budget):
            # local growth is free; the field-wide excess is held to the budget by rescaling.
            excess = R - 1.0
            total = float(excess.sum())
            cap_total = config.refractory_budget * excess.numel()
            if total > cap_total > 0:
                budget_scale = cap_total / total
                R = 1.0 + excess * budget_scale

        metrics = dict(state.metrics)
        metrics.pop("actualize_mask", None)
        metrics["refractory_offset"] = R * config.refractory_damping
        metrics["refractory_at_cap_frac"] = float((R >= config.refractory_cap).float().mean())
        metrics["refractory_budget_scale"] = budget_scale
        n_mean = float(n.mean())
        metrics["refractory_event_cv"] = float(n.std() / n_mean) if n_mean > 0 else 0.0
        return state.replace(R=R, n=n, metrics=metrics)
