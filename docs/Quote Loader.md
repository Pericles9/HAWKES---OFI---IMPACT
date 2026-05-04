---
tags:
  - type/implementation
  - domain/data
  - project/hawkes-ofi-impact
  - status/complete
created: 2026-04-04
last_reviewed: 2026-04-04
linked_code: "[[quotes.py]]"
---

# data/loaders/quotes.py

## Purpose
Quote data loader for the filtered event catalog. Loads `quotes.parquet`, sorts and session-filters the data, and provides the `QuoteData` dataclass for spread computation and quote-based OFI. Companion to `data/loaders/trades.py`.

## Key Functions / Classes
| Name | Type | Description |
|------|------|-------------|
| `load_quotes(ticker, date, mom_pct, session_filter)` | function | Returns `QuoteData` dataclass for one event |
| `compute_spread_bps(qd)` | function | Computes bid-ask spread in basis points at each quote update |
| `QuoteData` | dataclass | Sorted quote arrays: timestamps, bid/ask prices, bid/ask sizes, t_sec |

## Inputs / Outputs
- Reads from `data/filtered/{TICKER}_{DATE}_{MOM}/quotes.parquet`
- `load_quotes` returns `QuoteData` with all arrays sorted by timestamp, optionally filtered to session hours (4:00 AM–8:00 PM ET via `_session_ns_bounds` from `trades.py`)
- `compute_spread_bps` returns `np.ndarray` of float64; `NaN` where midpoint ≤ 0

## Dependencies
- `numpy`, `pyarrow.parquet`
- `data/schemas/mom_db.py` (for `FILTERED_DIR`, `NS_PER_SECOND`)
- `data/loaders/trades._session_ns_bounds` — shared session filter logic

## Usage Example
```python
from data.loaders.quotes import load_quotes, compute_spread_bps

qd = load_quotes("AAPL", "2024-01-15", 52.3, session_filter=True)
spread = compute_spread_bps(qd)
print(f"Median spread: {np.nanmedian(spread):.1f} bps")
```

## Notes
- Session bounds are borrowed from `trades.py._session_ns_bounds` to ensure both loaders use identical time filtering.
- Same directory fallback logic as `load_trades`: if exact name not found, tries `glob(f"{ticker}_{date}_*")`.
- `t_sec` is relative to the first quote in the filtered session.

## Related
- [[Trade Loader]] — parallel loader for trades.parquet; shares session filter logic
- [[data/Schema.md]] — column definitions for quotes.parquet
- [[Data Client]] — lower-level DuckDB-based reader
