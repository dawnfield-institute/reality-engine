# Structural memory instruments (dawn-field-theory M19)

**Date:** 2026-12-02
**Spec:** `.spec/structural-memory-instruments.spec.md`
**Branch:** `feat/structural-memory-instruments`

## What changed

- **Per-engine noise generator.** `SimulationConfig.seed` / `.rng`. With `seed` set, the
  Engine owns a `torch.Generator` and `ThermalNoiseOperator` draws from it. With
  `seed=None`, behaviour is unchanged bit-for-bit, and a test enforces this; a mutation of the
  unseeded path was confirmed to fail it.
- **`Engine.snapshot()` / `restore()` / `clone()`**: deep-copies state, every operator's
  instance state (PhiCascade history, Normalization's initial PAC, Adaptive, SECTracking,
  Confluence) and config including the generator.
- **`harness.updown_sweep()` / `loop_area()`** for hysteresis.
- **`structure.coarse_grain()` / `coarse_grain_stack()` / `selftest_coarse()`** for
  obfuscation layers. Edge remainders are trimmed, never padded.
- 14 tests in `tests/v3/test_structural_memory_instruments.py`; suite 151 → 165 green.

## Defect found and fixed: lockstep twins were not twins

Before this change, thermal noise drew from the global torch RNG. `harness.durability()`
steps a reference engine and a perturbed twin in lockstep, so the two consumed alternate
draws and diverged **before** the perturbation. With seed 7 on a 64×16 grid, max|ΔM| ≈ 0.0096
and max|ΔE| ≈ 0.043 after 50 ticks (exactly 0 with noise off). `durability()` reports
`pre_impulse_gap` for this reason. Any POC durability number measured with noise on carries
RNG skew in its difference.

`make_engine()` now passes `seed` to the config, so twins are independent. Pass
`independent_rng=False` to reproduce pre-fix runs. Re-reading earlier POC durability
results against their recorded `pre_impulse_gap` is left as a follow-up; it was not done here.
