"""Instruments for dawn-field-theory Milestone 19 (structural memory).

Spec: .spec/structural-memory-instruments.spec.md. Every check here is built so it can
fail: the clone test has a mutated twin that MUST diverge, and the reduction test
compares against the pre-change global-RNG path drawn independently.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.v3.engine.config import SimulationConfig
from src.v3.engine.engine import Engine
from src.v3.engine.pipelines import build_canonical_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "proof_of_concepts" / "v4"))
from harness import loop_area, make_engine, updown_sweep  # noqa: E402
from structure import coarse_grain, coarse_grain_stack, selftest_coarse  # noqa: E402

CPU = torch.device("cpu")
GRID = dict(nu=32, nv=8, device=CPU)


def _engine(seed=None, init_seed=7, **kw):
    torch.manual_seed(init_seed)
    eng = Engine(config=SimulationConfig(seed=seed, **GRID, **kw),
                 pipeline=build_canonical_pipeline())
    eng.initialize("big_bang")
    return eng


def _fields(eng):
    s = eng.state
    return torch.stack([s.E, s.I, s.M])


# -- reduction: seed=None is the old path, bit for bit ----------------------

def test_unseeded_noise_uses_global_rng_unchanged():
    """With seed=None the noise must come from the global RNG exactly as before."""
    from src.v3.operators.thermal_noise import ThermalNoiseOperator

    eng = _engine(seed=None)
    eng.run(3)
    state, cfg = eng.state, eng.config
    assert cfg.rng is None

    torch.manual_seed(123)
    out = ThermalNoiseOperator()(state, cfg)
    torch.manual_seed(123)
    amp = torch.sqrt(2.0 * state.T.mean() * cfg.dt + 1e-10)
    expected = cfg.noise_scale * amp * torch.randn_like(state.E)
    assert torch.equal(out.E, state.E + expected)
    assert torch.equal(out.I, state.I - expected)


# -- independence and determinism -------------------------------------------

def test_seeded_lockstep_twins_stay_identical_with_noise():
    a = make_engine(7, **GRID)
    b = make_engine(7, **GRID)
    assert a.config.enable_thermal_noise
    for _ in range(40):
        a.tick()
        b.tick()
    assert torch.equal(_fields(a), _fields(b))


def test_unseeded_lockstep_twins_diverge():
    """The defect the generator fixes — guards that the twin test above can fail."""
    a = make_engine(7, independent_rng=False, **GRID)
    b = make_engine(7, independent_rng=False, **GRID)
    for _ in range(40):
        a.tick()
        b.tick()
    assert not torch.equal(_fields(a), _fields(b))


def test_same_seed_same_trajectory_across_runs():
    runs = []
    for _ in range(2):
        eng = _engine(seed=11)
        eng.run(40)
        runs.append(_fields(eng))
    assert torch.equal(runs[0], runs[1])


def test_different_seed_different_trajectory():
    a, b = _engine(seed=11), _engine(seed=12)
    a.run(40)
    b.run(40)
    assert not torch.equal(_fields(a), _fields(b))


# -- clone continuation -----------------------------------------------------

def test_clone_continues_identically():
    eng = _engine(seed=5)
    eng.run(30)
    twin = eng.clone()
    eng.run(40)
    twin.run(40)
    assert torch.equal(_fields(eng), _fields(twin))


def test_clone_without_operator_history_diverges():
    """Mutation check: drop PhiCascade's two-step history from the clone. The engine's
    history lives in operators, so this MUST change the future — if it does not, the
    clone test above proves nothing about operator state."""
    eng = _engine(seed=5)
    eng.run(30)
    twin = eng.clone()
    for op in twin.pipeline:
        if op.name == "phi_cascade":
            op._rate_prev1 = None
            op._rate_prev2 = None
            break
    else:
        pytest.fail("phi_cascade not in canonical pipeline")
    eng.run(40)
    twin.run(40)
    assert not torch.equal(_fields(eng), _fields(twin))


def test_clone_is_independent_of_original():
    eng = _engine(seed=5)
    eng.run(10)
    twin = eng.clone()
    before = _fields(twin).clone()
    eng.run(20)
    assert torch.equal(_fields(twin), before)
    assert twin.config.rng is not eng.config.rng


def test_snapshot_restore_roundtrip():
    eng = _engine(seed=9)
    eng.run(15)
    snap = eng.snapshot()
    eng.run(25)
    after = _fields(eng).clone()
    eng.restore(snap)
    eng.run(25)
    assert torch.equal(_fields(eng), after)


# -- up/down sweep ----------------------------------------------------------

class _Relay:
    """Synthetic hysteretic system: a relay that switches on above 0.7, off below 0.3."""

    def __init__(self, memory=True):
        self.x, self.on, self.memory = 0.0, 0.0, memory

    def run(self, n):
        if self.memory:
            if self.x > 0.7:
                self.on = 1.0
            elif self.x < 0.3:
                self.on = 0.0
        else:
            self.on = 1.0 if self.x > 0.5 else 0.0


def test_updown_sweep_measures_known_loop_area():
    vals = [i / 10 for i in range(11)]
    sys_ = _Relay(memory=True)
    up, down = updown_sweep(sys_, lambda s, v: setattr(s, "x", v), vals,
                            settle=1, measure=lambda s: s.on)
    # up switches on at 0.8 (first x > 0.7); down stays on through 0.3 and switches
    # off at 0.2 (first x < 0.3). Branches differ at x = 0.3..0.7.
    assert up == [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]
    assert down == [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    # trapezoid of (up - down): half-steps at 0.2-0.3 and 0.7-0.8, four full steps between
    assert loop_area(vals, up, down) == pytest.approx(-0.5)


def test_updown_sweep_memoryless_has_zero_area():
    vals = [i / 10 for i in range(11)]
    up, down = updown_sweep(_Relay(memory=False), lambda s, v: setattr(s, "x", v), vals,
                            settle=1, measure=lambda s: s.on)
    assert up == down
    assert loop_area(vals, up, down) == 0.0


# -- coarse-graining --------------------------------------------------------

def test_coarse_grain_selftest():
    for name, (got, expect, tol) in selftest_coarse().items():
        assert abs(got - expect) <= tol, name


def test_coarse_grain_rejects_bad_input():
    with pytest.raises(ValueError):
        coarse_grain(np.ones(4))
    with pytest.raises(ValueError):
        coarse_grain(np.ones((4, 4)), rule="median")
    with pytest.raises(ValueError):
        coarse_grain(np.ones((1, 4)), block=2)


def test_coarse_grain_accepts_engine_tensor():
    eng = _engine(seed=3)
    eng.run(5)
    layers = coarse_grain_stack(eng.state.M, depth=3)
    assert [l.shape for l in layers] == [(32, 8), (16, 4), (8, 2), (4, 1)]
