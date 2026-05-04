---
name: duckdb
description: DuckDB query patterns, configuration, and performance rules for the hawkes-ofi-impact data layer. Load when writing or modifying any file in data/ or calibration/ that issues DuckDB queries.
globs: ["data/**/*.py", "calibration/**/*.py"]
---

# DuckDB Skill — hawkes-ofi-impact

DuckDB is the data access layer for all historical queries against mom_db. It handles partition pruning, vectorized column scans, and multi-threaded I/O automatically — but only if queries are written correctly. The most common mistakes (SELECT *, missing predicate pushdown, wrong timestamp handling) each cause 10–100× slowdowns on large scans.

---

## Startup Configuration — Always Use This Exactly

Set this at the top of every script or module that opens a DuckDB connection:

```python
import duckdb

def get_connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads = 10")                    # leave 2 for OS and Python GC
    con.execute("SET memory_limit = '24GB'")           # leave headroom for Python
    con.execute("SET temp_directory = '/tmp/duckdb'")  # spill path for large joins
    con.execute("PRAGMA enable_progress_bar")
    return con
```

**Why 10 threads, not 12:** The Ryzen 5 3600 has 12 logical CPUs. Leaving 2 free prevents contention with the OS scheduler and Python's garbage collector, which can cause stalls in DuckDB's internal thread pool. Using all 12 causes measurable latency spikes on scans.

**Why 24GB, not 32GB:** Python, Numba's compiled code cache, and the numpy arrays holding loaded data also consume RAM. Setting DuckDB's limit to 24GB ensures it spills to disk before starving Python, rather than triggering the OOM killer.

**Use a context manager for scripts that open and close connections:**

```python
with duckdb.connect() as con:
    con.execute("SET threads = 10")
    con.execute("SET memory_limit = '24GB'")
    result = con.execute(query).fetchnumpy()
```

**Never open multiple connections to the same database file simultaneously from the same process.** DuckDB's default mode is single-writer. For multi-process calibration runs, each worker process opens its own connection.

---

## Never SELECT *

Always name the columns you need. DuckDB uses columnar storage — scanning columns you don't need wastes I/O and memory.

```python
# WRONG — reads all columns including ones you will never use:
df = con.execute("SELECT * FROM read_parquet('trades.parquet')").df()

# CORRECT — reads only what the phase needs:
result = con.execute("""
    SELECT timestamp, price, size, side
    FROM read_parquet('filtered/**/*.parquet')
    WHERE ticker = 'AAPL'
      AND session_date = '2025-06-15'
""").fetchnumpy()
```

**Column requirements by phase:**

| Phase | Trades columns needed | Quotes columns needed |
|-------|-----------------------|-----------------------|
| Setup filter | timestamp, open, high, low, close, volume, vwap | — |
| Hawkes replay | timestamp, price, size, side | — |
| OFI computation | timestamp, price, size, side | timestamp, bid, ask, bid_sz, ask_sz |
| Impact bridge | timestamp, price, size, side | timestamp, bid, ask, bid_sz, ask_sz |
| lambda_ref calibration | timestamp, size | — |

Check `data/schema.md` for exact column names — do not guess.

---

## Predicate Pushdown — Push Filters Into the Query

DuckDB reads Parquet files using row group filtering. When a WHERE clause references a column that Parquet has stored statistics for (min/max per row group), DuckDB skips entire row groups without reading them. This only works if the filter is inside the SQL query — not applied post-fetch in Python.

```python
# WRONG — DuckDB reads everything, Python filters afterward:
result = con.execute("""
    SELECT timestamp, price, size, side
    FROM read_parquet('filtered/**/*.parquet')
""").fetchnumpy()
mask = (result['timestamp'] >= start_ns) & (result['timestamp'] <= end_ns)
timestamps = result['timestamp'][mask]

# CORRECT — DuckDB skips row groups outside the time range:
result = con.execute(f"""
    SELECT timestamp, price, size, side
    FROM read_parquet('filtered/**/*.parquet')
    WHERE ticker = '{ticker}'
      AND session_date = '{date}'
      AND timestamp BETWEEN {start_ns} AND {end_ns}
""").fetchnumpy()
```

**Timestamp filters must use integer nanoseconds** — not string timestamps, not Python datetime objects. DuckDB can parse string timestamps but the predicate pushdown is less reliable. Always convert to unix nanoseconds before building the query.

```python
import pandas as pd

def session_bounds_ns(date_str: str) -> tuple[int, int]:
    """Return 4:00 AM and 8:00 PM ET as unix nanoseconds for a given date."""
    start = pd.Timestamp(f"{date_str} 04:00:00", tz="America/New_York")
    end   = pd.Timestamp(f"{date_str} 20:00:00", tz="America/New_York")
    return int(start.value), int(end.value)   # .value is unix ns as int64

start_ns, end_ns = session_bounds_ns("2025-06-15")
```

---

## Partition Structure and Partition Pruning

mom_db is partitioned by ticker and date:

```
mom_db/
  filtered/
    {TICKER}_{DATE}_{MOM}/
      trades.parquet
      quotes.parquet
```

DuckDB prunes partitions before reading any data when the WHERE clause references the partition keys. A query for a single symbol over 60 trading days should touch zero files outside that symbol's folder.

```python
# CORRECT — DuckDB reads only AAPL's partition:
query = f"""
    SELECT timestamp, price, size, side
    FROM read_parquet('{mom_db_path}/filtered/AAPL_*/*.parquet')
    WHERE session_date = '{date}'
      AND timestamp BETWEEN {start_ns} AND {end_ns}
"""

# Also correct — glob across all symbols, but ticker filter pushes down:
query = f"""
    SELECT timestamp, price, size, side
    FROM read_parquet('{mom_db_path}/filtered/**/*.parquet',
                      hive_partitioning = true)
    WHERE ticker = '{ticker}'
      AND session_date = '{date}'
"""
```

**Enable hive_partitioning** when using the `**` glob if partition directories encode the ticker and date — DuckDB will use directory names as filter predicates without reading file metadata. Check `data/schema.md` for whether the partition directories are hive-formatted.

---

## Fetching Data — Always Use fetchnumpy()

Never fetch results into a DataFrame for downstream Numba consumption. `fetchnumpy()` returns a dict of numpy arrays with zero copy. DataFrames add object overhead and require an extra copy step before Numba can use them.

```python
result = con.execute(query).fetchnumpy()

# result is a dict: {'timestamp': np.ndarray, 'price': np.ndarray, ...}
timestamps = result['timestamp']   # np.int64
prices     = result['price']       # np.float64
sizes      = result['size']        # np.float32
sides      = result['side']        # np.int8
```

**What fetchnumpy() returns by Parquet type:**

| Parquet type | numpy dtype | Notes |
|-------------|-------------|-------|
| INT64 | np.int64 | Timestamps come back as int64 — correct |
| DOUBLE / FLOAT64 | np.float64 | Prices |
| FLOAT / FLOAT32 | np.float32 | Sizes |
| INT8 | np.int8 | Sides |
| BOOLEAN | np.bool_ | |

Always verify dtypes after the first load of a new table. DuckDB may upcast INT8 to INT32 depending on how the Parquet was written. If dtypes don't match expectations, cast explicitly:

```python
sides = result['side'].astype(np.int8)
```

---

## Row Group Size

When writing Parquet files (e.g., during preprocessing or any step that writes intermediate results), target ~100k rows per row group. Smaller row groups make predicate pushdown on timestamp ranges more effective — DuckDB can skip more granularly.

```python
import pyarrow as pa
import pyarrow.parquet as pq

pq.write_table(
    table,
    output_path,
    row_group_size=100_000
)
```

Do not use the default row group size (typically 1M rows) for time-series data with timestamp range queries.

---

## Profiling a Slow Query

Before assuming a query is inherently slow, profile it to find the actual bottleneck:

```python
con.execute("PRAGMA enable_profiling")
con.execute("PRAGMA profiling_output = '/tmp/duckdb_profile.json'")

con.execute(your_query)

con.execute("PRAGMA disable_profiling")
```

Then read `/tmp/duckdb_profile.json`. Look for:
- `TABLE_SCAN` nodes with high `elapsed` — this is I/O. Check if partition pruning is working.
- `FILTER` nodes appearing after `TABLE_SCAN` — this means the filter was applied post-read, not pushed down. Move it into the WHERE clause.
- High `rows_scanned` relative to `rows_output` — predicate pushdown is not working.

**Quick check for partition pruning:**

```python
# This should run in milliseconds for a single symbol/date — not seconds
con.execute("EXPLAIN ANALYZE " + your_query).df()
# Look for 'Filters:' in the scan node — if present, pushdown is active
```

---

## Building Queries Safely

Use f-strings for query construction but never interpolate raw user input or untrusted data. Ticker symbols and dates are safe to interpolate directly — they come from the internal event catalog, not external input.

```python
def build_trades_query(ticker: str, date: str, start_ns: int, end_ns: int,
                        mom_db_path: str) -> str:
    return f"""
        SELECT timestamp, price, size, side
        FROM read_parquet('{mom_db_path}/filtered/{ticker}_{date}_*/*.parquet')
        WHERE timestamp BETWEEN {start_ns} AND {end_ns}
        ORDER BY timestamp ASC
    """
```

Always `ORDER BY timestamp ASC` on trade and quote data. The Hawkes replay loop requires strictly chronological order and will produce wrong results otherwise. Do not rely on Parquet file order.

---

## Reconstructing 1-Minute Bars from Tick Data

The setup filter runs on 1-minute OHLCV bars. These are reconstructed from tick data — they are not stored directly. Use DuckDB's time_bucket or manual binning:

```python
query = f"""
    SELECT
        time_bucket(INTERVAL '1 minute',
                    to_timestamp(timestamp / 1e9)) AS bar_time,
        FIRST(price ORDER BY timestamp) AS open,
        MAX(price)                       AS high,
        MIN(price)                       AS low,
        LAST(price ORDER BY timestamp)   AS close,
        SUM(size)                        AS volume,
        SUM(price * size) / SUM(size)    AS vwap,
        SUM(price * size)                AS dollar_volume
    FROM read_parquet('{mom_db_path}/filtered/{ticker}_{date}_*/trades.parquet')
    WHERE timestamp BETWEEN {start_ns} AND {end_ns}
    GROUP BY bar_time
    ORDER BY bar_time ASC
"""
```

`dollar_volume = SUM(price * size)` per bar — this is the denominator for the thinness signal. Verify this column is computed correctly before running the setup filter.

---

## Common Mistakes

**1. Forgetting ORDER BY timestamp.**
fetchnumpy() does not guarantee row order. Parquet files may not be sorted. Always ORDER BY timestamp ASC.

**2. Using Python datetime in WHERE clauses.**
```python
# WRONG — unreliable pushdown, type mismatch risk:
WHERE timestamp > '2025-06-15 04:00:00'

# CORRECT — integer nanoseconds:
WHERE timestamp > 1749992400000000000
```

**3. Opening a new connection per symbol in a multi-process run.**
Each worker should open exactly one connection at startup and reuse it for all queries in that worker. Repeated connect/disconnect adds overhead.

**4. Using .df() then converting to numpy.**
```python
# WRONG — unnecessary DataFrame allocation:
df = con.execute(query).df()
timestamps = df['timestamp'].values

# CORRECT:
result = con.execute(query).fetchnumpy()
timestamps = result['timestamp']
```

**5. Not verifying dtypes after first load.**
Always print `{col: arr.dtype for col, arr in result.items()}` on first use of any new table. Silent dtype mismatches cause wrong Numba specializations and subtle computation errors.

**6. Glob patterns that read too many files.**
`filtered/**/*.parquet` reads every file in every partition. Always scope to the specific ticker directory when querying a single symbol. Reserve the broad glob for catalog-wide scans where you explicitly want all symbols.
