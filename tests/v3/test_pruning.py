"""PruningOperator (dft M19, founding doc 16.1). Spec: .spec/pruning-operator.spec.md."""

from __future__ import annotations

import torch

from src.v3.engine.config import SimulationConfig
from src.v3.engine.engine import Engine
from src.v3.engine.pipelines import CANONICAL, UNUSED, build_canonical_pipeline, build_pruning_pipeline
from src.v3.operators.pruning import PruningOperator, _neighbour_count

CPU = torch.device("cpu")


def _engine(pipeline, **kw):
    torch.manual_seed(7)
    e = Engine(config=SimulationConfig(nu=32, nv=8, device=CPU, seed=7, **kw), pipeline=pipeline)
    e.initialize("big_bang")
    return e


def _fields(e):
    return torch.stack([e.state.E, e.state.I, e.state.M])


def test_declared_not_canonical():
    assert PruningOperator not in CANONICAL and PruningOperator in UNUSED
    names = build_pruning_pipeline(refractory=True).operator_names
    i = names.index("actualization")
    assert names[i + 1] == "pruning" and names[i + 2] == "refractory"


def test_zero_rate_reduces_to_canonical_exactly():
    a = _engine(build_canonical_pipeline())
    b = _engine(build_pruning_pipeline(), pruning_rate=0.0)
    a.run(80)
    b.run(80)
    assert torch.equal(_fields(a), _fields(b))


def test_live_rate_prunes_memory():
    a = _engine(build_pruning_pipeline(), pruning_rate=0.0)
    b = _engine(build_pruning_pipeline(), pruning_rate=5.0)
    a.run(150)
    b.run(150)
    assert float(b.state.prod.sum()) > 0
    assert float(b.state.M.sum()) < float(a.state.M.sum())


def test_pac_still_closes():
    e = _engine(build_pruning_pipeline(), pruning_rate=5.0)
    e.run(5)
    p0 = e.state.pac_total
    e.run(100)
    assert abs(e.state.pac_total - p0) < 1e-8 * max(1.0, abs(p0))


def test_neighbour_count_excludes_self():
    m = torch.zeros(5, 5, dtype=torch.bool)
    m[2, 2] = True
    c = _neighbour_count(m)
    assert float(c[2, 2]) == 0.0 and float(c.sum()) == 8.0


def test_clone_carries_productivity():
    e = _engine(build_pruning_pipeline(), pruning_rate=5.0)
    e.run(40)
    t = e.clone()
    e.run(30)
    t.run(30)
    assert torch.equal(e.state.prod, t.state.prod) and torch.equal(_fields(e), _fields(t))


def test_horizon_changes_productivity():
    a = _engine(build_pruning_pipeline(), pruning_rate=5.0, pruning_horizon=1)
    b = _engine(build_pruning_pipeline(), pruning_rate=5.0, pruning_horizon=3)
    a.run(120)
    b.run(120)
    assert float(b.state.prod.sum()) > 0
    assert not torch.equal(a.state.prod, b.state.prod)


def test_horizon_one_is_next_tick_neighbours():
    """horizon 1 credits fired_{t-1} * N(fired_t), the original definition."""
    e = _engine(build_pruning_pipeline(), pruning_rate=0.0001, pruning_window=1)
    e.run(30)
    prev = e.state.metrics["pruning_mask_history"][-1]
    e.tick()
    cur = e.state.metrics["pruning_mask_history"][-1]
    expected = prev.to(e.state.E.dtype) * _neighbour_count(cur.to(e.state.E.dtype))
    assert torch.equal(e.state.prod, expected)


def test_log_score_prunes_less_of_the_field_at_long_horizon():
    """A heavy-tailed raw score leaves most cells below the mean; log1p spreads the judgement."""
    a = _engine(build_pruning_pipeline(), pruning_rate=5.0, pruning_horizon=3, pruning_score="raw")
    b = _engine(build_pruning_pipeline(), pruning_rate=5.0, pruning_horizon=3, pruning_score="log")
    a.run(150)
    b.run(150)
    assert b.state.metrics["pruning_unproductive_frac"] < a.state.metrics["pruning_unproductive_frac"]
