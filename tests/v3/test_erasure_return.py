"""erasure_return_form (dft M19 exp_14): deactualization and the M cap return memory to I only."""

from __future__ import annotations

import pytest
import torch

from src.v3.engine.config import SimulationConfig
from src.v3.engine.engine import Engine
from src.v3.engine.pipelines import build_canonical_pipeline, build_pruning_pipeline
from src.v3.operators.memory import MemoryOperator
from src.v3.operators.normalization import NormalizationOperator

CPU = torch.device("cpu")


def _engine(pipeline, **kw):
    torch.manual_seed(7)
    e = Engine(config=SimulationConfig(nu=32, nv=8, device=CPU, seed=7, **kw), pipeline=pipeline)
    e.initialize("big_bang")
    return e


def test_potential_form_keeps_the_ledger_exact():
    for pipe, kw in ((build_canonical_pipeline, {}), (build_pruning_pipeline, dict(pruning_rate=5.0, pruning_return_form="potential"))):
        e = _engine(pipe(), erasure_return_form="potential", **kw)
        e.run(5)
        p0 = e.state.pac_total
        e.run(100)
        assert abs(e.state.pac_total - p0) < 1e-8 * max(1.0, abs(p0))


def test_memory_potential_form_shifts_faded_memory_to_I():
    e = _engine(build_canonical_pipeline())
    e.run(60)
    s = e.state
    eq = MemoryOperator()(s, SimulationConfig(nu=32, nv=8, device=CPU, seed=7))
    pot = MemoryOperator()(s, SimulationConfig(nu=32, nv=8, device=CPU, seed=7, erasure_return_form="potential"))
    assert torch.equal(eq.M, pot.M)
    assert torch.allclose(eq.E + eq.I, pot.E + pot.I)
    shift = eq.E - pot.E
    assert float(shift.sum()) > 0                        # something faded, and its E half moved to I
    assert torch.allclose(pot.I - eq.I, shift)


def test_cap_potential_form_returns_to_I_only():
    e = _engine(build_canonical_pipeline())
    e.run(20)
    s = e.state
    cfg = SimulationConfig(nu=32, nv=8, device=CPU, seed=7, erasure_return_form="potential", enforce_pac=False)
    cap = cfg.field_scale / 5.0
    M = s.M.clone(); M[3, 3] = cap + 1.0
    s2 = s.replace(M=M)
    out_pot = NormalizationOperator()(s2, cfg)
    out_eq = NormalizationOperator()(s2, SimulationConfig(nu=32, nv=8, device=CPU, seed=7, enforce_pac=False))
    assert float(out_pot.M[3, 3]) <= cap + 1e-12
    assert float(out_pot.I[3, 3]) > float(out_eq.I[3, 3])     # all of the excess went to I
    assert float(out_pot.E[3, 3]) < float(out_eq.E[3, 3])


def test_unknown_form_is_refused():
    e = _engine(build_canonical_pipeline())
    e.run(5)
    with pytest.raises(ValueError):
        MemoryOperator()(e.state, SimulationConfig(nu=32, nv=8, device=CPU, seed=7, erasure_return_form="global"))
