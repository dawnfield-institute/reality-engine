# PruningOperator

**Status:** Implemented (2026-12-03)
**Serves:** dawn-field-theory M19 (founding document §16.1, "erasure prunes, retention propagates"; imperfections
item 6).

## Idea

Two phase transitions, one cycle: a collapse creates a new certainty, and through Landauer it reinjects entropy
that must create more things to be selected. The collapse's effect, its memory, has to push into the future. If
it does not, it is noise and is pruned. This joins SEC collapse and Landauer erasure into one rule.

## Contract

- **Field.** Optional `FieldState.prod`, the productivity trace (`None` unless the operator runs).
- **Productivity.** A cell's collapse at t−1 is productive in proportion to the neighbours (8, periodic rolls)
  that fire at t. `prod` is an EMA with window `pruning_window` (default 50).
- **Horizon.** `pruning_horizon` (default 1) extends productivity to the descendant cascade over k ticks:
  G_0 = fired_t, G_j = fired_{t−j} · N(G_{j−1}), credited to cells that fired k ticks ago (path counts, judged
  against the field mean). Horizon 1 is the original next-tick rule (tested).
- **Score.** `pruning_score` = "raw" (default) or "log" (log1p of the trace) before the mean-relative judgement, so a
  long horizon's heavy-tailed path counts do not let a few cells set the mean (tested).
- **Pruning.** dM = −`pruning_rate` · dt · M · clamp(1 − prod / mean(prod), 0, 1). Judged against the field
  mean (a global term). The erased M returns to E and I equally, as deactualization does, so E+I+M(+P) is exact.
- **Return.** Where the erased memory goes back (dft M19 exp_09: the potential of pruned lineages is part of the
  cycle). `pruning_return_spread` = "local" (default, the erasing cell) or "tree" (the PAC tree collapse uses,
  `pac_tree_redistribute`, depth `actualization_tree_depth`). `pruning_return_form` = "equal" (default, half to E
  and half to I, which leaves E − I unchanged, so the freed potential creates no new imbalance) or "potential"
  (all to I, the potential side in the SEC mapping A = E, P = I). Every mode keeps E + I + M exact; an unknown
  mode is refused (tested).
- **Mask.** Actualization exports `actualize_mask` when `pruning_rate > 0` (as it does for a refractory offset).
  The operator reads the mask and leaves it for a following RefractoryOperator.
- **Pipeline.** Not in `CANONICAL`; declared in `UNUSED`. `build_pruning_pipeline(refractory=False)`.
- **Metrics.** `pruning_erased`, `pruning_unproductive_frac`.

## Reduction

At `pruning_rate = 0` the pipeline reproduces canonical E, I, M bit for bit (tested).

## Tests (`tests/v3/test_pruning.py`)

The tests cover the reduction, that a live rate prunes, that PAC closes in every return mode, that the potential
form returns to I only, that the tree spread moves the return off the erasing cells (fails when the tree is
bypassed, mutation-checked), that the default return leaves E − I unchanged, that an unknown mode is refused, that the neighbour count excludes self,
that a clone carries `prod`, and that the operator is declared and not canonical.
