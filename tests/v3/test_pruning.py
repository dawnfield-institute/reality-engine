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


def _one_step(**kw):
    """One PruningOperator call on a seeded engine state with a live trace, for return-mode tests."""
    e = _engine(build_pruning_pipeline(), pruning_rate=5.0, **kw)
    e.run(60)
    s = e.state
    out = PruningOperator()(s, e.config)
    return s, out


def test_return_modes_keep_the_ledger_exact():
    for spread in ("local", "tree"):
        for form in ("equal", "potential"):
            e = _engine(build_pruning_pipeline(), pruning_rate=5.0,
                        pruning_return_spread=spread, pruning_return_form=form)
            e.run(5)
            p0 = e.state.pac_total
            e.run(100)
            assert abs(e.state.pac_total - p0) < 1e-8 * max(1.0, abs(p0)), (spread, form)


def test_potential_form_returns_to_I_only():
    s, out = _one_step(pruning_return_form="potential")
    dM = s.M - out.M
    assert float(dM.sum()) > 0
    assert torch.equal(out.E, s.E)
    assert torch.allclose(out.I - s.I, dM)


def test_tree_spread_moves_the_return_off_the_erasing_cells():
    s, out = _one_step(pruning_return_spread="tree")
    dM = s.M - out.M
    ret = (out.E - s.E) + (out.I - s.I)
    assert abs(float(ret.sum() - dM.sum())) < 1e-9 * max(1.0, float(dM.sum()))
    assert not torch.allclose(ret, dM)
    assert torch.allclose(out.E - s.E, out.I - s.I)   # equal form: E - I unchanged


def test_equal_local_return_leaves_imbalance_unchanged():
    s, out = _one_step()
    assert torch.allclose(out.E - out.I, s.E - s.I)


def test_unknown_return_mode_is_refused():
    import pytest
    s, _ = _one_step()
    cfg = SimulationConfig(nu=32, nv=8, device=CPU, seed=7, pruning_rate=5.0, pruning_return_spread="global")
    with pytest.raises(ValueError):
        PruningOperator()(s, cfg)


def test_hierarchy_places_phi_shares_exactly():
    from src.v3.operators.pruning import _hierarchy_return, _KEEP
    nu, nv = 32, 16
    dM = torch.zeros(nu, nv, dtype=torch.float64); dM[5, 6] = 1.0
    D = torch.randn(nu, nv, dtype=torch.float64)
    ret = _hierarchy_return(dM, D, (4, 16), "uniform")
    K = _KEEP
    assert abs(float(ret.sum()) - 1.0) < 1e-12
    expect_self = K + (1 - K) * K / 16 + (1 - K) ** 2 * K / 256 + (1 - K) ** 3 / (nu * nv)
    assert abs(float(ret[5, 6]) - expect_self) < 1e-12
    # a cell in another 16-block receives only the field share: the pool crosses scopes
    assert abs(float(ret[20, 6]) - (1 - K) ** 3 / (nu * nv)) < 1e-12


def test_hierarchy_distinct_weight_follows_the_complement():
    from src.v3.operators.pruning import _hierarchy_return
    nu, nv = 16, 16
    dM = torch.zeros(nu, nv, dtype=torch.float64); dM[0, 0] = 1.0
    D = torch.zeros(nu, nv, dtype=torch.float64); D[2, 2] = 5.0     # one distinct cell in block (0..3, 0..3)
    ret = _hierarchy_return(dM, D, (4,), "distinct")
    others = [float(ret[i, j]) for i in range(4) for j in range(4) if (i, j) not in ((0, 0), (2, 2))]
    assert float(ret[2, 2]) > max(others)
    assert abs(float(ret.sum()) - 1.0) < 1e-12


def test_hierarchy_and_amplify_keep_the_ledger_exact():
    for weight in ("uniform", "distinct", "equilibrium"):
        for form in ("potential", "amplify"):
            e = _engine(build_pruning_pipeline(), pruning_rate=5.0, pruning_return_spread="hierarchy",
                        pruning_return_levels=(4, 8), pruning_return_weight=weight, pruning_return_form=form)
            e.run(5)
            p0 = e.state.pac_total
            e.run(80)
            assert abs(e.state.pac_total - p0) < 1e-8 * max(1.0, abs(p0)), (weight, form)


def test_amplify_grows_imbalance():
    s, out = _one_step(pruning_return_form="amplify")
    assert bool(((out.E - out.I).abs() >= (s.E - s.I).abs() - 1e-15).all())
    assert float((out.E - out.I).abs().sum()) > float((s.E - s.I).abs().sum())


def test_hierarchy_levels_must_tile():
    import pytest
    from src.v3.operators.pruning import _hierarchy_return
    with pytest.raises(ValueError):
        _hierarchy_return(torch.zeros(30, 16), torch.zeros(30, 16), (4,), "uniform")


def test_mean_fixed_none_is_bit_identical():
    a = _engine(build_pruning_pipeline(), pruning_rate=5.0)
    b = _engine(build_pruning_pipeline(), pruning_rate=5.0, pruning_mean_fixed=None)
    a.run(60)
    b.run(60)
    assert torch.equal(_fields(a), _fields(b))


def test_mean_fixed_is_the_reference():
    """A huge reference judges every cell unproductive, a tiny one almost none (fails if the value is ignored)."""
    live = _one_step()[1].metrics["pruning_erased"]
    high = _one_step(pruning_mean_fixed=1e9)[1].metrics["pruning_erased"]
    low = _one_step(pruning_mean_fixed=1e-12)[1].metrics["pruning_erased"]
    assert high > live > low
