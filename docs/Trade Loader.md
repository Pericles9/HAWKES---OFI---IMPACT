---
tags:
  - type/implementation
  - domain/data
  - project/hawkes-ofi-impact
  - status/complete
created: 2026-04-04
last_reviewed: 2026-04-04
linked_code: "[[trades.py]]"
---

# data/loaders/trades.py

## Purpose
Trade data loader for the filtered event catalog. Loads `trades.parquet`, provides session-filtered numpy arrays for downstream processing, and computes per-event baseline arrival rates (`lambda_ref`) from T-3 to T-1 prior trading days. Also provides the prior daily close price lookup.

## Key Functions / Classes
| Name | Type | Description |
|------|------|-------------|
| `load_trades(ticker, date, mom_pct, session_filter)` | function | Returns `TradeData` dataclass for one event |
| `list_events(min_mom, require_date)` | function | Lists all valid events in the filtered catalog |
| `compute_lambda_ref_per_event(ticker, event_date)` | function | Baseline arrival rate from T-3 to T-1 prior events (trades/sec) |
| `compute_lambda_ref(ticker, date, mom_pct)` | function | Baseline rate for a single session |
| `get_prev_close(ticker, event_date)` | function | Most recent daily close before event_date |
| `parse_event_dir(name)` | function | Parses `{TICKER}_{DATE}_{MOM}` directory name |
| `TradeData` | dataclass | Sorted trade arrays: timestamps, prices, sizes, t_sec, n_trades |
| `_session_ns_bounds(date_str)` | function | Returns (start_ns, end_ns) for 4:00 AM–8:00 PM ET |

## Inputs / Outputs
- Reads from `data/filtered/{TICKER}_{DATE}_{MOM}/trades.parquet`
- `load_trades` returns `TradeData` with all arrays sorted by timestamp, optionally filtered to session hours
- `compute_lambda_ref_per_event` returns `float` (trades/sec); `NaN` if no prior data

## Dependencies
- `numpy`, `pyarrow.parquet`
- `data/schemas/mom_db.py` (for `FILTERED_DIR`, `DATA_ROOT`, `NS_PER_SECOND`)

## Usage Example
```python
from data.loaders.trades import load_trades, list_events, compute_lambda_ref_per_event

# List all events ≥50% gap
events = list_events(min_mom=50.0)

# Load one event
td = load_trades("AAPL", "2024-01-15", 52.3, session_filter=True)
print(td.n_trades, td.t_sec[-1])  # count, session duration in seconds

# Baseline rate for lambda_ref
lam_ref = compute_lambda_ref_per_event("AAPL", "2024-01-15")
```

## Notes
- `_session_ns_bounds` uses a simplified DST rule (no pytz dependency); handles EDT/EST correctly for US equities.
- If no event directory exactly matches `{ticker}_{date}_{mom_pct}`, the loader falls back to `glob(f"{ticker}_{date}_*")` — picks the first match.
- `SESSION_SECONDS = 57_600` (16-hour extended session) is used to normalize `compute_lambda_ref_per_event`.
- `get_prev_close` requires `data/daily/{TICKER}_daily.parquet` to exist; returns `NaN` otherwise.

## Related
- [[Quote Loader]] — parallel loader for quotes.parquet
- [[Data Client]] — lower-level DuckDB-based reader
- [[data/Schema.md]] — column definitions for trades.parquet
