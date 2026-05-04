"""Trade and quote loaders for the burst detection sandbox.

Glob-based path resolution: the caller provides (ticker, date) and the
loader discovers the {MOM} suffix automatically by globbing
filtered/{TICKER}_{DATE}_*.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

# Same root as the main project loaders
_DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
_FILTERED_DIR = _DATA_ROOT / "filtered"


def _resolve_event_dir(ticker: str, date: str) -> Path:
    """Find the single event directory for ticker + date.

    Raises FileNotFoundError with near-miss listing on zero or multiple matches.
    """
    pattern = f"{ticker}_{date}_*"
    candidates = sorted(_FILTERED_DIR.glob(pattern))

    if len(candidates) == 1:
        return candidates[0]

    # Build a diagnostic message
    if len(candidates) == 0:
        # Show near-miss dirs (same ticker, any date)
        near = sorted(
            d.name for d in _FILTERED_DIR.iterdir()
            if d.is_dir() and d.name.startswith(f"{ticker}_")
        )[:10]
        near_str = "\n  ".join(near) if near else "(none)"
        raise FileNotFoundError(
            f"No event directory matching {pattern} in {_FILTERED_DIR}\n"
            f"Near-miss directories for {ticker}:\n  {near_str}"
        )

    # Multiple matches
    names = "\n  ".join(c.name for c in candidates)
    raise FileNotFoundError(
        f"Multiple directories match {pattern}:\n  {names}\n"
        f"Expected exactly one match."
    )


def load_trades(ticker: str, date: str) -> pd.DataFrame:
    """Load trades.parquet for a single event.

    Returns DataFrame with columns:
        timestamp : datetime64[ns, UTC]
        price     : float64
        size      : int64
    Sorted by timestamp ascending.
    """
    event_dir = _resolve_event_dir(ticker, date)
    path = event_dir / "trades.parquet"
    if not path.exists():
        raise FileNotFoundError(f"trades.parquet not found in {event_dir}")

    table = pq.read_table(str(path), columns=["sip_timestamp", "price", "size"])

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(table.column("sip_timestamp").to_numpy(), unit="ns", utc=True),
        "price": table.column("price").to_numpy().astype("float64"),
        "size": table.column("size").to_numpy().astype("int64"),
    })

    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def load_quotes(ticker: str, date: str) -> pd.DataFrame:
    """Load quotes.parquet for a single event.

    Returns DataFrame with columns:
        timestamp  : datetime64[ns, UTC]
        bid_price  : float64
        ask_price  : float64
        bid_size   : int64
        ask_size   : int64
    Sorted by timestamp ascending.
    """
    event_dir = _resolve_event_dir(ticker, date)
    path = event_dir / "quotes.parquet"
    if not path.exists():
        raise FileNotFoundError(f"quotes.parquet not found in {event_dir}")

    table = pq.read_table(
        str(path),
        columns=["sip_timestamp", "bid_price", "ask_price", "bid_size", "ask_size"],
    )

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(table.column("sip_timestamp").to_numpy(), unit="ns", utc=True),
        "bid_price": table.column("bid_price").to_numpy().astype("float64"),
        "ask_price": table.column("ask_price").to_numpy().astype("float64"),
        "bid_size": table.column("bid_size").to_numpy().astype("int64"),
        "ask_size": table.column("ask_size").to_numpy().astype("int64"),
    })

    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df
