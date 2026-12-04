# RefractoryOperator: optional global suppression budget (M19 exploration)

- `refractory_budget` (κ, default None): Σ(R − 1) held to κ · cells by rescaling every cell's excess after
  growth. Local growth free, budget global, the v4 PAC ledger's move carried to the v3 field. Publishes
  `refractory_budget_scale`.
- Tests: the budget holds and binds (it fails without the budget: unbudgeted mean excess 0.43 > 0.25 at
  150 ticks); `None` is bit-identical to the local operator. Suite: 174 passed.
