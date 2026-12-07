# Structural Memory Instruments

**Status:** Implemented (2026-12-02)
**Serves:** dawn-field-theory Milestone 19 — Structural Memory (the thread model), Blocks A–D
**Scope:** instruments only. No change to the physics of any operator.

## Why

M19 asks whether structure the engine has already written (the memory field M and the
operator-internal history) acts as a boundary condition on what happens next. Answering
that needs four things the engine did not have:

1. **Independent randomness per engine.** Thermal noise drew from the global torch RNG.
   Two engines stepped in lockstep (the `durability()` twin design) therefore consumed
   alternate draws and diverged before any perturbation: with seed 7 on a 64×16 grid,
   max|ΔM| ≈ 0.0096 and max|ΔE| ≈ 0.043 after 50 ticks, versus exactly 0 with noise off.
   Any twin difference measured with noise on mixed the perturbation with RNG skew.
2. **A true snapshot/clone.** History lives outside `FieldState`: PhiCascade's two-step
   rates, Normalization's initial PAC, Adaptive's previous energy, SECTracking's previous
   and peak entropy, Confluence's tick counter, and the RNG. A field-only copy is not a
   restore.
3. **An up/down sweep** for hysteresis.
4. **A coarse-graining stack** for obfuscation layers.

## Contract

### Per-engine generator
- `SimulationConfig.seed: Optional[int] = None`.
- When `seed` is set, `Engine.__init__` creates `self.rng = torch.Generator(device)` seeded with it, and
  `ThermalNoiseOperator` draws from it (passed as `config._rng`, set by the engine).
- When `seed` is None, behaviour is **bit-for-bit unchanged** (global RNG). This is the
  reduction guarantee; a test enforces it.
- `harness.make_engine(seed, ...)` passes `seed` through, so twins are independent.

### Snapshot / clone
- `Engine.snapshot() -> EngineSnapshot`: deep copy of state, pipeline (all operator
  instance state), config, and generator state. Bus history is not carried.
- `Engine.restore(snap)` / `Engine.clone() -> Engine`.
- Guarantee: a clone stepped N ticks equals the original stepped N ticks, exactly (CPU).

### Up/down sweep (`proof_of_concepts/v4/harness.py`)
- `updown_sweep(engine, set_param, values, *, settle, measure)`: ramps a control
  parameter up through `values` then back down on ONE engine (history carried), recording
  `measure(engine)` after `settle` ticks at each value. Returns `(up, down)` lists.
- `loop_area(values, up, down)`: trapezoid area between branches (signed, up − down).

### Coarse-graining (`proof_of_concepts/v4/structure.py`)
- `coarse_grain(field, block=2, rule="mean"|"majority")`: block-reduce a 2D field (edge
  remainder trimmed and recorded). `majority` operates on a field binarised at its median.
- `coarse_grain_stack(field, depth, block, rule)`: list of layers 0..depth (stops if a layer becomes
  smaller than one block).
- Both with `selftest()` coverage.

### Erasure return form (`erasure_return_form`, dft M19 exp_14)

Deactualization (MemoryOperator) and the hard M cap (NormalizationOperator) return erased memory to the ledger.
"equal" (default): half to E and half to I, which leaves E − I unchanged. "potential": all to I, the potential
side (the same law as `pruning_return_form="potential"`, M19 exp_09). In MemoryOperator it is a sum-neutral shift
of the faded memory's E half to I (faded = min(dt · deactualization, M)); in NormalizationOperator the capped excess
goes to I. E + I + M is exact either way; the default is bit-identical to main (sha256 5d495b19…). Tested in
`tests/v3/test_erasure_return.py` (ledger, the shift, the cap, refusal); both channels mutation-checked.

## Tests (`tests/v3/test_structural_memory_instruments.py`)
- Reduction: `seed=None` reproduces the global-RNG trajectory exactly.
- Twin independence: two engines with the same `seed` in lockstep stay identical (noise on).
- Determinism: same seed → identical trajectory across separate runs.
- Clone continuation: clone and original identical after N ticks; a mutated clone that
  drops PhiCascade's history MUST diverge (the check can fail).
- Up/down sweep and loop area on a synthetic hysteretic system with a known area, and zero area
  on a memoryless one.
- Coarse-graining known values.
