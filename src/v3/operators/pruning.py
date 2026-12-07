"""PruningOperator — memory survives by projecting into the future (dft M19, founding document §16.1).

Two phase transitions, one cycle. A collapse (actualization) creates a new certainty; through
Landauer it also reinjects entropy, which has to create more things to be selected. A collapse is
PRODUCTIVE when that reinjection feeds new collapses: a neighbour fires on the next tick. The
effect of the collapse, its memory, must push into the future that way. Memory that does not is
noise, and it is pruned: erased back to E + I, exactly as deactualization returns M (ledger exact).

  prod  per-cell productivity trace, an EMA (window `pruning_window`) of the cell's descendant
        cascade over `pruning_horizon` ticks: G_0 = fired_t, G_j = fired_{t-j} * N(G_{j-1}),
        credited to the cells that fired `pruning_horizon` ticks ago. Horizon 1 (default) is
        the number of neighbours that fire at t after the cell fired at t-1.
  prune dM = -pruning_rate * config.dt * M * clamp(1 - prod / mean(prod), 0, 1)

Productivity is judged against the field mean, a GLOBAL term: convergence is maintained by
productivity relative to the whole, not by a fixed local threshold (SEC local, PAC global).
Cells whose memory never projects (prod = 0) prune at the full rate.

Neighbourhood: 8 neighbours via periodic rolls on both axes. On the Moebius substrate the u-wrap
carries a v-flip; the roll ignores it, which affects only the two seam columns.

Runs right after ActualizationOperator (it reads this tick's `actualize_mask` and leaves it for a
RefractoryOperator that may follow). Not in CANONICAL; declared in pipelines.UNUSED.

Return (M19 exp_09). By default the erased memory returns to E and I equally at the erasing cell,
which leaves E - I unchanged: the freed potential creates no new imbalance and so nothing new to
be selected. `pruning_return_spread="tree"` spreads it through the PAC tree collapse uses;
`pruning_return_form="potential"` returns it to I, the potential side. Either keeps E + I + M exact.
"""

from __future__ import annotations

from typing import Optional

import torch

from src.v3.engine.config import SimulationConfig
from src.v3.engine.event_bus import EventBus
from src.v3.engine.state import FieldState
from src.v3.operators.actualization import pac_tree_redistribute
from src.v3.substrate.manifold import MobiusManifold


def _neighbour_count(mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(torch.float64) if mask.dtype == torch.bool else mask
    total = torch.zeros_like(m)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            if du == 0 and dv == 0:
                continue
            total = total + torch.roll(m, shifts=(du, dv), dims=(0, 1))
    return total


class PruningOperator:

    def __init__(self) -> None:
        self._manifold: Optional[MobiusManifold] = None

    def _get_manifold(self, state: FieldState) -> MobiusManifold:
        nu, nv = state.shape
        if self._manifold is None or self._manifold.nu != nu or self._manifold.nv != nv:
            self._manifold = MobiusManifold(nu, nv, device=state.device)
        return self._manifold

    @property
    def name(self) -> str:
        return "pruning"

    @torch.no_grad()
    def __call__(self, state: FieldState, config: SimulationConfig,
                 bus: Optional[EventBus] = None) -> FieldState:
        mask = state.metrics.get("actualize_mask")
        history = list(state.metrics.get("pruning_mask_history", []))
        horizon = max(1, int(config.pruning_horizon))
        prod = state.prod if state.prod is not None else torch.zeros_like(state.E)
        metrics = dict(state.metrics)
        if not isinstance(mask, torch.Tensor):
            metrics["pruning_erased"] = 0.0
            return state.replace(prod=prod, metrics=metrics)

        cur = mask.to(state.E.dtype)
        if len(history) >= horizon:
            # Descendant cascade over `horizon` ticks, credited to the cells that fired `horizon`
            # ticks ago: G_0 = fired_t; G_j = fired_{t-j} * N(G_{j-1}). horizon = 1 is
            # fired_{t-1} * N(fired_t), "a neighbour fires on the next tick".
            G = cur
            for past in reversed(history[-horizon:]):
                G = past.to(state.E.dtype) * _neighbour_count(G)
            alpha = 1.0 / max(1, config.pruning_window)
            prod = (1 - alpha) * prod + alpha * G
        history.append(mask.clone())
        metrics["pruning_mask_history"] = history[-horizon:]

        score = torch.log1p(prod) if config.pruning_score == "log" else prod
        mean = float(score.mean())
        if config.pruning_rate <= 0 or mean <= 0:
            metrics["pruning_erased"] = 0.0
            return state.replace(prod=prod, metrics=metrics)

        unproductive = torch.clamp(1.0 - score / mean, 0.0, 1.0)
        dM = torch.minimum(config.pruning_rate * config.dt * state.M * unproductive, state.M)
        # Landauer: erased memory returns to the ledger (E + I + M exact in every mode).
        spread, form = config.pruning_return_spread, config.pruning_return_form
        if spread not in ("local", "tree") or form not in ("equal", "potential"):
            raise ValueError(f"pruning_return_spread={spread!r} / pruning_return_form={form!r}")
        ret = dM
        if spread == "tree":
            ret = pac_tree_redistribute(dM, self._get_manifold(state), depth=config.actualization_tree_depth)
        if form == "equal":
            E = state.E + 0.5 * ret
            I = state.I + 0.5 * ret
        else:
            E = state.E
            I = state.I + ret
        M = state.M - dM
        metrics["pruning_erased"] = float(dM.sum())
        metrics["pruning_unproductive_frac"] = float((score < mean).float().mean())
        return state.replace(E=E, I=I, M=M, prod=prod, metrics=metrics)
