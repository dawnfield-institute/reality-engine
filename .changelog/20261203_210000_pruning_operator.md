# PruningOperator: memory survives by projecting into the future (M19)

Founding document §16.1 / imperfections item 6. A collapse is productive when its reinjection feeds new
collapses (neighbours fire next tick); memory below the field-mean productivity is erased back to E+I
(ledger exact). New optional `FieldState.prod`; config `pruning_rate` (0) / `pruning_window` (50); Actualization
exports its mask when pruning is on; `build_pruning_pipeline`. Spec `.spec/pruning-operator.spec.md`; 6 tests,
including bit-for-bit reduction at rate 0. Suite: 180 passed.
