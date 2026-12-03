# RefractoryOperator

**Status:** Implemented (2026-12-03)
**Serves:** dawn-field-theory M16 exp_01 (`milestone16/journals/2026-08-14_exp01_prereg_v2.md`),
run as M19 Block A3 with the damping range registered in
`milestone19/journals/2026-12-02_blockA_registration.md` §5.

## Contract

- **Fields.** Two optional `FieldState` fields: `R`, the suppression field, initialised to 1.0;
  and `n`, the per-cell actualization count. Both are `None` unless the operator runs, so the
  canonical pipeline is untouched.
- **Update.** Runs directly after `ActualizationOperator`. Where this tick's `actualize_mask`
  fired, R := min(R · Ξ, `refractory_cap`) and n += 1. Ξ is `XI_ANALYTIC` (γ + ln φ) from
  fracton, with a derived fallback, never a bare literal.
- **Gate.** It publishes `refractory_offset = R · refractory_damping`. On the next tick,
  Actualization requires |P| > threshold + offset. The drive is suppressed at the gate,
  not drained from P. That keeps the E+I+M(+P) ledger exact, which M16's secondary
  failure condition 1 requires. This is the disclosed mapping of brain.py's
  `val_info -= QPL * damping`.
- **Pipeline.** Not in `CANONICAL`; declared in `UNUSED`. Use `build_refractory_pipeline()`.
- **Metrics.** `refractory_at_cap_frac` and `refractory_event_cv` (M16 T1).

## Global budget (M19 exploration, 2026-12-03)

Optional `refractory_budget` (κ, default `None`). When set, after this tick's growth the
field-wide excess Σ(R − 1) is held to at most κ · cells by rescaling every cell's excess by
the same factor. Local growth stays free; the budget is global: a cell gaining suppression
takes it from the whole, the v4 PAC ledger's per-particle budget carried to the field. The
rescale factor is published as `refractory_budget_scale`. With `None`, the operator is the
local refractory above, bit for bit (tested).

## Reduction

With `refractory_damping = 0` the refractory pipeline reproduces the canonical trajectory
bit-for-bit (E, I, M). A test enforces this.

## Tests (`tests/v3/test_refractory.py`)

The tests cover:
- the reduction at zero damping;
- that a live damping changes the run (the inert-operator guard);
- R = min(Ξⁿ, cap) exactly;
- that PAC closes;
- that a clone carries R and n;
- that the operator is declared and not canonical.
