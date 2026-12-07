# PruningOperator: hierarchical return (M19 exp_10)

`pruning_return_spread="hierarchy"` returns pruned potential through a bounded tree of scopes (cell → blocks of
`pruning_return_levels`, default (4, 16) → field), placing 1/φ at each scope and passing 1/φ² up. It is the PAC
tree as scopes rather than proximity (dft M19 exp_09 found the proximity spread concentrates; M14: conservation is
algebraic, not metric). Placement weights `pruning_return_weight` = uniform | distinct | equilibrium; new form
`pruning_return_form="amplify"` (to the larger of E, I). Defaults unchanged: bit-identical to main (sha256
5d495b19…, 64×16, 400 ticks, seeded). 5 new tests (exact φ shares for a single pruned cell, distinct placement,
ledger in every mode, amplify, tiling); the pass-up mutation-checked.
