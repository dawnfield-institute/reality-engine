"""Engine — the tick loop that drives the simulation.

Holds a Pipeline, EventBus, and FieldState.
Each tick() pushes state through the pipeline and emits events.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import torch

from .event_bus import EventBus
from .state import FieldState
from .config import SimulationConfig


class Engine:
    """Reality Engine v3 — composable operator pipeline with event-driven observability.

    Usage::

        engine = Engine(config=SimulationConfig())
        engine.state = FieldState.big_bang(128, 32)
        engine.pipeline.add(RBFOperator())
        engine.pipeline.add(EulerIntegrator())

        for _ in range(1000):
            engine.tick()
    """

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        pipeline: Optional[object] = None,
        bus: Optional[EventBus] = None,
        state: Optional[FieldState] = None,
    ) -> None:
        from src.v3.operators.protocol import Pipeline

        self.config = config or SimulationConfig()
        self.pipeline = pipeline or Pipeline()
        self.bus = bus or EventBus()
        self._state: Optional[FieldState] = state
        if self.config.seed is not None and self.config.rng is None:
            gen = torch.Generator(device=self.config.get_device())
            gen.manual_seed(int(self.config.seed))
            self.config.rng = gen

    # -- snapshot / clone -------------------------------------------------
    #
    # History lives outside FieldState: PhiCascade's two-step rates, Normalization's
    # initial PAC, Adaptive's previous energy, SECTracking's entropy memory, Confluence's
    # tick counter, and the RNG. A field-only copy is therefore not a restore. A snapshot
    # deep-copies state, pipeline (every operator's instance state) and config (including
    # the engine-owned generator). Bus history is not carried.
    #
    # Exact clone continuation is guaranteed only when config.seed is set: with the
    # global RNG, a clone and its original stepped together would share one stream.

    def snapshot(self) -> "EngineSnapshot":
        return EngineSnapshot(
            state=copy.deepcopy(self.state),
            pipeline=copy.deepcopy(self.pipeline),
            config=copy.deepcopy(self.config),
            global_rng_state=torch.get_rng_state(),
        )

    def restore(self, snap: "EngineSnapshot", restore_global_rng: bool = False) -> None:
        self._state = copy.deepcopy(snap.state)
        self.pipeline = copy.deepcopy(snap.pipeline)
        self.config = copy.deepcopy(snap.config)
        if restore_global_rng:
            torch.set_rng_state(snap.global_rng_state)

    def clone(self) -> "Engine":
        """An independent engine at exactly this point in its history."""
        snap = self.snapshot()
        return Engine(
            config=snap.config, pipeline=snap.pipeline,
            bus=EventBus(), state=snap.state,
        )

    # -- state property ---------------------------------------------------

    @property
    def state(self) -> FieldState:
        if self._state is None:
            raise RuntimeError("Engine has no state. Set engine.state or call initialize().")
        return self._state

    @state.setter
    def state(self, value: FieldState) -> None:
        self._state = value

    @property
    def initialized(self) -> bool:
        return self._state is not None

    # -- lifecycle --------------------------------------------------------

    def initialize(self, mode: str = "big_bang", **kwargs) -> None:
        """Create initial field state.

        Args:
            mode: 'big_bang', 'zeros', 'entropy_dominated', or 'info_dominated'
        """
        device = self.config.get_device()
        if mode == "big_bang":
            self._state = FieldState.big_bang(
                self.config.nu, self.config.nv, device=device, **kwargs
            )
        elif mode == "entropy_dominated":
            self._state = FieldState.entropy_dominated(
                self.config.nu, self.config.nv, device=device, **kwargs
            )
        elif mode == "info_dominated":
            self._state = FieldState.info_dominated(
                self.config.nu, self.config.nv, device=device, **kwargs
            )
        elif mode == "zeros":
            self._state = FieldState.zeros(
                self.config.nu, self.config.nv, device=device
            )
        else:
            raise ValueError(f"Unknown init mode: {mode}")
        self.bus.emit("initialized", {"mode": mode, "shape": self._state.shape})

    def tick(self) -> FieldState:
        """Advance simulation by one tick.

        Returns:
            The new FieldState after all operators have run.
        """
        old = self.state
        new = self.pipeline(old, self.config, self.bus)

        # Advance bookkeeping
        new = new.replace(
            tick=old.tick + 1,
            dt=self.config.dt,
            time=old.time + self.config.dt,
        )
        self._state = new

        self.bus.emit("tick_complete", {
            "tick": new.tick,
            "time": new.time,
            "total_energy": new.total_energy,
            "pac_total": new.pac_total,
        })
        return new

    def run(self, n: int, callback: Optional[Callable[[FieldState], None]] = None) -> FieldState:
        """Run *n* ticks, optionally calling *callback* after each.

        Returns:
            Final FieldState.
        """
        for _ in range(n):
            state = self.tick()
            if callback is not None:
                callback(state)
        return self.state

    def run_until(
        self,
        predicate: Callable[[FieldState], bool],
        max_ticks: int = 100_000,
    ) -> FieldState:
        """Run until *predicate(state)* returns True or *max_ticks* reached."""
        for _ in range(max_ticks):
            state = self.tick()
            if predicate(state):
                return state
        return self.state


@dataclass
class EngineSnapshot:
    """Everything needed to resume an engine exactly: fields, operator history, config
    (with the engine-owned generator), and the global RNG state for unseeded engines."""
    state: FieldState
    pipeline: Any
    config: SimulationConfig
    global_rng_state: torch.Tensor
