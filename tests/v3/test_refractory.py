"""RefractoryOperator (dft M16 exp_01 / M19 Block A3). Spec: .spec/refractory-operator.spec.md."""

from __future__ import annotations

import math

import torch

from src.v3.engine.config import SimulationConfig
from src.v3.engine.engine import Engine
from src.v3.engine.pipelines import (CANONICAL, UNUSED, build_canonical_pipeline,
                                     build_refractory_pipeline)
from src.v3.operators.refractory import XI_GROWTH, RefractoryOperator

CPU = torch.device("cpu")


def _engine(pipeline, **kw):
    torch.manual_seed(7)
    e = Engine(config=SimulationConfig(nu=32, nv=8, device=CPU, seed=7, **kw), pipeline=pipeline)
    e.initialize("big_bang")
    return e


def _fields(e):
    return torch.stack([e.state.E, e.state.I, e.state.M])


def test_not_canonical_but_declared():
    assert RefractoryOperator not in CANONICAL
    assert RefractoryOperator in UNUSED
    names = build_refractory_pipeline().operator_names
    assert names[names.index("actualization") + 1] == "refractory"


def test_xi_is_analytic():
    assert abs(XI_GROWTH - (0.5772156649015329 + math.log((1 + 5 ** 0.5) / 2))) < 1e-12


def test_zero_damping_reduces_to_canonical_exactly():
    a = _engine(build_canonical_pipeline())
    b = _engine(build_refractory_pipeline(), refractory_damping=0.0)
    a.run(60)
    b.run(60)
    assert torch.equal(_fields(a), _fields(b))
    assert a.state.R is None and b.state.R is not None


def test_damping_changes_the_run():
    """M16 T1's inert-operator guard: a live refractory must change the trajectory."""
    a = _engine(build_refractory_pipeline(), refractory_damping=0.0)
    b = _engine(build_refractory_pipeline(), refractory_damping=0.05)
    a.run(60)
    b.run(60)
    assert not torch.equal(_fields(a), _fields(b))


def test_R_grows_by_xi_per_event_and_caps():
    e = _engine(build_refractory_pipeline(), refractory_damping=0.0)
    e.run(200)
    R, n = e.state.R, e.state.n
    assert float(n.sum()) > 0
    expected = torch.clamp(XI_GROWTH ** n, max=e.config.refractory_cap)
    assert torch.allclose(R, expected, rtol=1e-9, atol=0)
    assert float(R.max()) <= e.config.refractory_cap


def test_pac_still_closes():
    e = _engine(build_refractory_pipeline(), refractory_damping=0.05)
    e.run(5)
    p0 = e.state.pac_total
    e.run(100)
    assert abs(e.state.pac_total - p0) < 1e-8 * max(1.0, abs(p0))


def test_clone_carries_refractory_history():
    e = _engine(build_refractory_pipeline(), refractory_damping=0.05)
    e.run(40)
    t = e.clone()
    e.run(40)
    t.run(40)
    assert torch.equal(e.state.R, t.state.R) and torch.equal(e.state.n, t.state.n)


def test_global_budget_holds_total_excess():
    """M19 exploration: with a budget, sum(R - 1) never exceeds budget * cells."""
    e = _engine(build_refractory_pipeline(), refractory_damping=0.05, refractory_budget=0.25,
                refractory_cap=float("inf"))
    for _ in range(150):
        e.tick()
        assert float((e.state.R - 1.0).sum()) <= 0.25 * e.state.R.numel() * (1 + 1e-9)
    assert e.state.metrics["refractory_budget_scale"] < 1.0   # the budget actually binds


def test_budget_none_is_the_local_operator():
    a = _engine(build_refractory_pipeline(), refractory_damping=0.05)
    b = _engine(build_refractory_pipeline(), refractory_damping=0.05, refractory_budget=None)
    a.run(60)
    b.run(60)
    assert torch.equal(_fields(a), _fields(b))
