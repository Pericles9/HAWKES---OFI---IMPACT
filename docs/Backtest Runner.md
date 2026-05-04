---
tags:
  - type/implementation
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/wip
created: 2026-04-04
last_reviewed: 2026-04-04
linked_code: "[[runner.py]]"
---

# backtest/runner.py

## Purpose
Phase E backtest runner. Wires all calibrated modules together — Setup Filter → EPG → Gate 3 → Entry → Exits — and replays the event catalog on a specified split. The canonical implementation against which all backtest results are validated. Online Hawkes refitting is mandatory; a constant `n_base` across trades is proof the runner is broken.

## Key Functions / Classes
| Name | Type | Description |
|------|------|-------------|
| `run_event(event, config)` | function | Processes a single event end-to-end; returns trade log |
| `run_batch(events, config)` | function | `ProcessPoolExecutor` parallel run over event list |
| `swap_params(hawkes_state, new_params)` | function | Hot-swaps refitted Hawkes params during replay |
| `compute_pnl(entry, exit_price, direction)` | function | Spread-adjusted PnL in bps |

## Inputs / Outputs
**Inputs:** Event catalog (filtered split), `config/hawkes_params.json`, `config/lee_ready_thresholds.json`, `config/q_bar_tiers.json`

**Outputs:** `results/phase_e_v6/backtest_{split}_trades.json` — per-trade log with entry/exit prices, PnL, exit reason, signal values at entry, refitted params

## Dependencies
- `data/loaders/trades.py`, `data/loaders/quotes.py`
- `core/hawkes/engine.py`, `core/hawkes/forgetting.py`
- `core/ofi/trade_ofi.py`
- `core/events/event_anchor.py`, `core/events/participation_gate.py`
- `core/features/volume_acceleration.py`
- `core/filters/setup_filter.py`

## Usage Example
```bash
python hawkes-ofi-impact/backtest/runner.py --split val --n-events 100
python hawkes-ofi-impact/backtest/runner.py --split test
```

## Notes
- **Online refitting is mandatory.** `swap_params()` must be called during every run. Verify `n_base` varies across trades within an event before trusting any result. See `hawkes-ofi-impact/CLAUDE.md` Backtest Runner Standards section.
- Exit hierarchy: EXIT 1 (hard stop 75 bps) → EXIT 2 (E decayed, threshold 1.2) → EXIT 3 (vol_accel, degenerate with K=1) → EXIT 4 (90s time stop)
- `DEFAULT_OFI_NORM_THRESHOLD = 0.0` — calibrated in Phase E OFI gate
- EPG params are hardcoded to Phase R results: `k=5`, `tau=300s`, `p=0.65`

## Related
- [[Scanner-Hawkes-OFI Impact]] — full gate/exit spec
- [[Signal Charts]] — interactive diagnostic charts for backtest output
- [[hawkes-ofi-impact/docs/Phase E v6 Test Run Results.md]] — Phase E results
