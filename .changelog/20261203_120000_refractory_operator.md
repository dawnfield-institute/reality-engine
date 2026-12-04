# RefractoryOperator (dft M16 exp_01 / M19 Block A3)

- `src/v3/operators/refractory.py`: per-cell suppression R, ×Ξ_analytic (fracton `XI_ANALYTIC`) per
  actualization event, capped; published as `refractory_offset = R · damping`, which Actualization
  adds to its threshold. The gate suppresses the drive without draining P, so E+I+M(+P) stays exact.
- `FieldState` gains optional `R`, `n`; config gains `refractory_damping` (default 0) and
  `refractory_cap` (2.0). Actualization exports `actualize_mask` when an offset is present.
- Not canonical: declared in `UNUSED`; `build_refractory_pipeline()` inserts it after Actualization.
- Spec `.spec/refractory-operator.spec.md`; 7 tests, including bit-for-bit reduction to canonical at
  damping 0 and an inert-operator guard. Suite: 172 passed.
