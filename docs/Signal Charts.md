---
tags:
  - type/implementation
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/complete
created: 2026-04-04
last_reviewed: 2026-04-04
linked_code: "[[signal_charts.py]]"
---

# backtest/signal_charts.py

## Purpose
Generates multi-panel interactive Plotly HTML charts for Phase E backtest diagnostic analysis. Replays selected events and renders all six signal time series alongside entry/exit markers, allowing visual inspection of gate firing, EPG state, and exit logic.

## Key Functions / Classes
| Name | Type | Description |
|------|------|-------------|
| `build_candles(t_sec, prices, sizes, bar_sec)` | function | Builds OHLCV arrays from raw trades at `bar_sec` resolution |
| `make_chart(event, trades_log)` | function | Produces a 6-panel Plotly figure for a single event |
| `main()` | function | Reads backtest JSON, selects events, writes HTML charts |

## Inputs / Outputs
**Reads:** `results/phase_e_v6/backtest_val_trades.json` (or equivalent run output)

**Writes:** `results/phase_e_v6/signal_charts/{event_id}.html` — one interactive HTML file per event

## Chart Panels
| Panel | Content |
|-------|---------|
| 1 | 10s candlesticks + entry/exit markers + spread band |
| 2 | `lambda_hat` (Hawkes intensity) + `T_event` threshold |
| 3 | `E(t)` + `E_min`; `Edot(t)` on secondary y-axis + `theta_slope` |
| 4 | `lambda_V` (EPG) + peak + threshold + state coloring |
| 5 | `delta_mid_5s` + Gate 3 threshold (`±K*spread`) |
| 6 | `vol_accel` + zero line |

## Dependencies
- `json`, `math`, `pathlib`, `numpy`
- `plotly` (Plotly Express / graph_objects)
- `data/loaders/trades.py`, `data/loaders/quotes.py`
- `core/hawkes/engine.py`, `core/ofi/trade_ofi.py`
- `core/events/event_anchor.py`, `core/events/participation_gate.py`
- `core/features/volume_acceleration.py`

## Usage Example
```bash
python hawkes-ofi-impact/backtest/signal_charts.py
# Charts written to results/phase_e_v6/signal_charts/
```

## Notes
- Reads the full backtest JSON to replay — does not re-run the runner, it re-simulates signal series for visualization
- Bar resolution is `CANDLE_BAR_SEC = 10` seconds; charts are fully interactive (zoom, hover)

## Related
- [[Backtest Runner]] — produces the input trade log this script reads
- [[Scanner-Hawkes-OFI Impact]] — signal definitions and thresholds
