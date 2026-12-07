# Pruning: fixed-reference diagnosis switch (dft M19 exp_18)

`pruning_mean_fixed` (default None = live field mean, bit-identical) holds the reference the pruning score is
judged against at a given value. The live mean is the PruningOperator's one global term; dft M19 exp_18 uses the
fixed reference to measure whether that term carries a local disturbance across the whole field (the unpruned
engine's only distant carrier turned out to be the global dt clock). Spec and two tests (bit-identity; the fixed
value is the reference, mutation-checked).
