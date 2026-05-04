"""Time-bar reconstruction with Lee-Ready signed volume.

Builds fixed-width time bars from tick data. Each trade is classified
as buy (+1), sell (-1), or unsigned (0) using the Lee-Ready rule
against the most recent prevailing quote (as-of merge on timestamp).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _classify_lee_ready(
    trade_prices: np.ndarray,
    mid_prices: np.ndarray,
) -> np.ndarray:
    """Classify trades as buy/sell using Lee-Ready (price vs. mid).

    Returns int8 array: +1 = buy, -1 = sell, 0 = at mid (unsigned).
    """
    signs = np.zeros(len(trade_prices), dtype=np.int8)
    signs[trade_prices > mid_prices] = 1
    signs[trade_prices < mid_prices] = -1
    return signs


def build_time_bars(
    trades: pd.DataFrame,
    quotes: pd.DataFrame,
    L_seconds: int,
) -> pd.DataFrame:
    """Construct fixed-width time bars with Lee-Ready signed volume.

    Parameters
    ----------
    trades : DataFrame with columns [timestamp, price, size]
    quotes : DataFrame with columns [timestamp, bid_price, ask_price, bid_size, ask_size]
    L_seconds : bar width in seconds

    Returns
    -------
    DataFrame with columns:
        bar_start, bar_end, open, high, low, close,
        volume, trade_count, signed_volume
    Empty bars preserved with zeros in count/volume and NaN in OHLC.
    """
    if trades.empty:
        return pd.DataFrame(columns=[
            "bar_start", "bar_end", "open", "high", "low", "close",
            "volume", "trade_count", "signed_volume",
        ])

    # -- As-of merge: attach most recent quote to each trade --
    trades_s = trades.sort_values("timestamp").copy()
    quotes_s = quotes.sort_values("timestamp").copy()

    merged = pd.merge_asof(
        trades_s,
        quotes_s[["timestamp", "bid_price", "ask_price"]],
        on="timestamp",
        direction="backward",
        suffixes=("", "_q"),
    )

    # Mid price from matched quote
    merged["mid"] = (merged["bid_price"] + merged["ask_price"]) / 2.0

    # Lee-Ready classification
    valid_quote = merged["mid"].notna() & (merged["mid"] > 0)
    signs = np.zeros(len(merged), dtype=np.int8)
    if valid_quote.any():
        signs[valid_quote.values] = _classify_lee_ready(
            merged.loc[valid_quote, "price"].values,
            merged.loc[valid_quote, "mid"].values,
        )
    merged["sign"] = signs
    merged["signed_vol"] = merged["sign"].astype(np.int64) * merged["size"]

    # -- Build bar grid from first trade to last trade --
    t_min = trades_s["timestamp"].iloc[0]
    t_max = trades_s["timestamp"].iloc[-1]
    freq = pd.Timedelta(seconds=L_seconds)

    # Floor t_min to the bar boundary
    bar_starts = pd.date_range(start=t_min.floor(freq), end=t_max, freq=freq)
    if len(bar_starts) == 0:
        bar_starts = pd.DatetimeIndex([t_min.floor(freq)])

    bar_ends = bar_starts + freq

    # -- Assign each trade to a bar --
    merged["bar_idx"] = np.searchsorted(bar_starts.values, merged["timestamp"].values, side="right") - 1
    # Clamp to valid range
    merged["bar_idx"] = merged["bar_idx"].clip(0, len(bar_starts) - 1)

    # -- Aggregate per bar --
    grouped = merged.groupby("bar_idx")
    agg = grouped.agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("size", "sum"),
        trade_count=("size", "count"),
        signed_volume=("signed_vol", "sum"),
    )

    # -- Build full bar frame (including empty bars) --
    result = pd.DataFrame({
        "bar_start": bar_starts,
        "bar_end": bar_ends,
    })
    result.index = range(len(result))

    for col in ["open", "high", "low", "close"]:
        result[col] = np.nan
    for col in ["volume", "trade_count", "signed_volume"]:
        result[col] = 0

    # Fill from aggregation
    for col in ["open", "high", "low", "close", "volume", "trade_count", "signed_volume"]:
        result.loc[agg.index, col] = agg[col].values

    result["volume"] = result["volume"].astype(np.int64)
    result["trade_count"] = result["trade_count"].astype(np.int64)
    result["signed_volume"] = result["signed_volume"].astype(np.int64)

    return result
