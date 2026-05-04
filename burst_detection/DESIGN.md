# Phase N — Oracle Burst Labeler: Design Plan

## File Tree

```
burst_detection/
    DESIGN.md              # This file
    __init__.py             # Package init, re-exports public API
    data.py                 # Trade/quote loaders (glob-based path resolution)
    bars.py                 # Time-bar reconstruction with Lee-Ready signed volume
    zscore.py               # Global (oracle) z-score computation
    detect.py               # Per-L burst detection + cross-L deduplication
    viz.py                  # Plotly full-event chart with burst bands
    output/                 # Saved HTML charts (gitignored)

notebooks/
    burst_detection_sandbox.ipynb   # Interactive param-tuning notebook
```

---

## Public Function Signatures

### `data.py`

```python
def load_trades(ticker: str, date: str) -> pd.DataFrame:
    """Load trades.parquet for a single event.

    Path resolution: globs filtered/{TICKER}_{DATE}_* and takes the single
    match. Raises FileNotFoundError listing near-miss dirs if zero or
    multiple matches.

    Returns DataFrame with columns:
        timestamp : datetime64[ns, UTC]
        price     : float64
        size      : int64
    Sorted by timestamp ascending.
    """

def load_quotes(ticker: str, date: str) -> pd.DataFrame:
    """Load quotes.parquet for a single event.

    Same glob resolution as load_trades.

    Returns DataFrame with columns:
        timestamp  : datetime64[ns, UTC]
        bid_price  : float64
        ask_price  : float64
        bid_size   : int64
        ask_size   : int64
    Sorted by timestamp ascending.
    """
```

### `bars.py`

```python
def build_time_bars(
    trades: pd.DataFrame,
    quotes: pd.DataFrame,
    L_seconds: int,
) -> pd.DataFrame:
    """Construct fixed-width time bars with Lee-Ready signed volume.

    Spans from first trade timestamp to last trade timestamp. Empty bars
    (no trades in window) are preserved with trade_count=0, volume=0,
    signed_volume=0, and NaN in OHLC columns.

    Lee-Ready classification: each trade is matched to the most recent
    quote (as-of join on timestamp). Sign = +1 if price > mid (buy),
    -1 if price < mid (sell), 0 if price == mid (unsigned).

    Returns DataFrame with columns:
        bar_start     : datetime64[ns, UTC]   left edge (inclusive)
        bar_end       : datetime64[ns, UTC]   right edge (exclusive)
        open          : float64               NaN if empty bar
        high          : float64               NaN if empty bar
        low           : float64               NaN if empty bar
        close         : float64               NaN if empty bar
        volume        : int64                 0 if empty bar
        trade_count   : int64                 0 if empty bar
        signed_volume : int64                 net signed volume (buy - sell)
    Sorted by bar_start ascending.
    """
```

### `zscore.py`

```python
def compute_global_zscores(
    bars: pd.DataFrame,
    metrics: list[str],
) -> pd.DataFrame:
    """Compute global (oracle) z-scores for each metric column.

    For each metric in `metrics`, computes:
        z = (x - mean) / std
    using the FULL event distribution (all bars). This is intentional
    look-ahead for oracle labeling. Do not replace with rolling window.

    Bars with trade_count == 0 or NaN in the metric column are excluded
    from mean/std computation but still receive a z-score against the
    active-bar distribution. If std == 0 for any metric, raises ValueError
    (escalation criterion).

    Input: bars DataFrame from build_time_bars, plus metric columns.
    Output: copy of bars with additional columns '{metric}_z' per metric.
    """
```

### `detect.py`

```python
@dataclass
class BurstRecord:
    """A single detected burst window."""
    T_onset: pd.Timestamp       # bar_start of the first qualifying bar
    T_end: pd.Timestamp         # bar_end of the last qualifying bar
    L: int                      # window length in seconds that produced this burst
    price_z: float              # max price metric z-score in the burst
    tape_z: float               # max tape metric z-score in the burst
    price_move_pct: float       # (close - open) / open * 100 across burst span
    L_set: list[int]            # all L values this burst fired at (post-dedup)
    bar_count: int              # number of qualifying bars in the burst


def detect_bursts_at_L(
    bars_z: pd.DataFrame,
    z_thresh: float,
    price_metric_col: str,
    tape_metric_col: str,
    L_seconds: int,
) -> list[BurstRecord]:
    """Detect bursts at a single window length L.

    A bar qualifies if:
        1. price_metric_z > z_thresh
        2. tape_metric_z > z_thresh
        3. price move is positive (close > open for the bar, or
           close > prior close for first bar)

    Consecutive qualifying bars are grouped into a single burst.
    Non-qualifying bars break the burst.

    Returns list of BurstRecord, each with L_set = [L_seconds].
    """


def scan_all_L(
    trades: pd.DataFrame,
    quotes: pd.DataFrame,
    L_set: list[int],
    params: dict,
) -> list[BurstRecord]:
    """Run burst detection at every L in L_set.

    For each L:
        1. build_time_bars(trades, quotes, L)
        2. Compute derived metric columns (price_move, tape_accel)
        3. compute_global_zscores(bars, [price_metric, tape_metric])
        4. detect_bursts_at_L(bars_z, params['z_thresh'], ...)

    Returns flat list of all BurstRecords across all L values.

    params dict keys used:
        z_thresh          : float   — z-score threshold for both metrics
        price_metric_col  : str     — column name for price metric (before '_z')
        tape_metric_col   : str     — column name for tape metric (before '_z')
    """


def deduplicate_bursts(records: list[BurstRecord]) -> list[BurstRecord]:
    """Collapse overlapping bursts across L values.

    Two bursts overlap if their [T_onset, T_end] intervals intersect.
    Collapse rule: keep the burst with the earliest T_onset. On tie,
    keep the largest L. The surviving record's L_set is updated to
    include all L values from collapsed bursts.

    Returns deduplicated list sorted by T_onset.
    """
```

### `viz.py`

```python
def plot_event_with_bursts(
    trades: pd.DataFrame,
    bursts: list[BurstRecord],
    output_path: str,
    ticker: str,
    date: str,
    params: dict,
) -> go.Figure:
    """Plot full-event price line with burst bands overlaid.

    Single chart (no subplots):
        - X axis: time, spanning first trade to last trade
        - Y axis: price
        - Main trace: last-trade price line (full event)
        - Burst bands: colored vertical shaded regions (vrect) from
          T_onset to T_end, colored by L value, opacity ~0.25
        - Legend: one entry per L value with seconds label
        - Hover on band: L, price_z, tape_z, price_move_pct,
          T_onset, T_end, L_set

    Title: "{ticker} {date} | {n_bursts} bursts | {params_summary}"

    Saves HTML to output_path. Returns the Figure object for inline
    notebook display via fig.show().
    """
```

---

## Schemas

### BurstRecord Dataclass

| Field | Type | Unit | Description |
|-------|------|------|-------------|
| `T_onset` | `pd.Timestamp` | UTC | Start of burst (bar_start of first qualifying bar) |
| `T_end` | `pd.Timestamp` | UTC | End of burst (bar_end of last qualifying bar) |
| `L` | `int` | seconds | Window length that produced this burst |
| `price_z` | `float` | unitless | Peak price-metric z-score in burst |
| `tape_z` | `float` | unitless | Peak tape-metric z-score in burst |
| `price_move_pct` | `float` | percent | Price change across burst span |
| `L_set` | `list[int]` | seconds | All L values this burst fired at (post-dedup) |
| `bar_count` | `int` | count | Number of qualifying bars in burst |

### Params Dict (notebook cell 4)

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `L_set` | `list[int]` | `[5, 10, 30, 60]` | Window lengths to scan (seconds) |
| `z_thresh` | `float` | `1.5` | Z-score threshold for both price and tape metrics |
| `price_metric_col` | `str` | `"price_move"` | Column name for price metric (bar-over-bar pct change) |
| `tape_metric_col` | `str` | `"signed_volume"` | Column name for tape acceleration metric |

### Derived Metric Columns (computed in `scan_all_L` before z-scoring)

| Column | Formula | Description |
|--------|---------|-------------|
| `price_move` | `(close - open) / open * 100` | Per-bar price change in percent. NaN for empty bars. |
| `signed_volume` | raw from `build_time_bars` | Net signed volume per bar (already computed). |

---

## Plotly Chart Layout

**Single figure, no subplots.**

| Element | Trace type | Details |
|---------|-----------|---------|
| Price line | `go.Scatter` (mode='lines') | x=trade timestamps (sampled to ~5k points for perf), y=price. Line color: dark blue or black. |
| Burst bands | `fig.add_vrect()` per burst | x0=T_onset, x1=T_end. Fill color mapped by L value (discrete colormap, one color per unique L). Opacity=0.25. |
| Burst hover | `annotation` or invisible scatter | One invisible marker per burst at midpoint. Hover text: L, price_z, tape_z, price_move_pct, T_onset (ET), T_end (ET), L_set. |
| Legend | Automatic from traces | One legend entry per L value: "L={N}s". Plus one entry for "Price". |
| Title | `fig.update_layout(title=...)` | `"{ticker} {date} | {n_bursts} bursts | z>{z_thresh} L={L_set}"` |
| X axis | Time (ET display) | Full event span. Rangeslider enabled for zoom. |
| Y axis | Price ($) | Auto-ranged. |

**Performance note:** For events with >100k trades, the price line is downsampled using
LTTB (largest-triangle-three-buckets) or simple stride to ~5,000 points. This keeps the
HTML file under 5 MB and the notebook responsive.

---

## Path Resolution Detail

```
FILTERED_DIR = D:\Trading Research\data\filtered\

load_trades("ACON", "2024-01-08")
  -> glob: filtered/ACON_2024-01-08_*
  -> match: ACON_2024-01-08_69.30/   (single hit)
  -> read:  ACON_2024-01-08_69.30/trades.parquet

load_trades("ACON", "2024-01-99")
  -> glob: filtered/ACON_2024-01-99_*
  -> 0 matches -> FileNotFoundError with near-miss listing
```

The `{MOM}` suffix is never required as input. The glob discovers it.
