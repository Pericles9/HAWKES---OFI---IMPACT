"""Burst detection at multiple window lengths with cross-L deduplication."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from burst_detection.bars import build_time_bars
from burst_detection.zscore import compute_global_zscores


@dataclass
class BurstRecord:
    """A single detected burst window."""
    T_onset: pd.Timestamp        # bar_start of the first qualifying bar
    T_end: pd.Timestamp          # bar_end of the last qualifying bar
    L: int                       # window length in seconds that produced this burst
    price_z: float               # max price metric z-score in the burst
    tape_z: float                # max tape metric z-score in the burst
    price_move_pct: float        # price change across burst span (%)
    L_set: list[int] = field(default_factory=list)  # all L values (post-dedup)
    bar_count: int = 0           # number of qualifying bars in the burst

    def to_dict(self) -> dict:
        return {
            "T_onset": str(self.T_onset),
            "T_end": str(self.T_end),
            "L": self.L,
            "price_z": round(self.price_z, 3),
            "tape_z": round(self.tape_z, 3),
            "price_move_pct": round(self.price_move_pct, 3),
            "L_set": self.L_set,
            "bar_count": self.bar_count,
        }


def detect_bursts_at_L(
    bars_z: pd.DataFrame,
    z_thresh: float,
    price_metric_col: str,
    tape_metric_col: str,
    L_seconds: int,
) -> list[BurstRecord]:
    """Detect bursts at a single window length L.

    A bar qualifies if:
        1. {price_metric_col}_z > z_thresh
        2. {tape_metric_col}_z > z_thresh
        3. price moved up: close > open (or close > prior close for bars
           where open == close)

    Consecutive qualifying bars are grouped into a single burst.
    """
    price_z_col = f"{price_metric_col}_z"
    tape_z_col = f"{tape_metric_col}_z"

    price_z = bars_z[price_z_col].values.astype(np.float64)
    tape_z = bars_z[tape_z_col].values.astype(np.float64)
    opens = bars_z["open"].values.astype(np.float64)
    closes = bars_z["close"].values.astype(np.float64)
    bar_starts = bars_z["bar_start"].values
    bar_ends = bars_z["bar_end"].values

    # Qualifying condition
    price_up = closes > opens
    qualifies = (
        (price_z > z_thresh)
        & (tape_z > z_thresh)
        & price_up
        & ~np.isnan(opens)
        & ~np.isnan(closes)
    )

    # Group consecutive qualifying bars into bursts
    bursts: list[BurstRecord] = []
    i = 0
    n = len(bars_z)

    while i < n:
        if not qualifies[i]:
            i += 1
            continue

        # Start of a burst
        start_idx = i
        while i < n and qualifies[i]:
            i += 1
        end_idx = i - 1  # inclusive

        # Compute burst-level metrics
        burst_price_z = float(np.nanmax(price_z[start_idx:end_idx + 1]))
        burst_tape_z = float(np.nanmax(tape_z[start_idx:end_idx + 1]))

        open_price = opens[start_idx]
        close_price = closes[end_idx]
        if open_price > 0:
            move_pct = (close_price - open_price) / open_price * 100.0
        else:
            move_pct = 0.0

        bursts.append(BurstRecord(
            T_onset=pd.Timestamp(bar_starts[start_idx]),
            T_end=pd.Timestamp(bar_ends[end_idx]),
            L=L_seconds,
            price_z=burst_price_z,
            tape_z=burst_tape_z,
            price_move_pct=move_pct,
            L_set=[L_seconds],
            bar_count=end_idx - start_idx + 1,
        ))

    return bursts


def scan_all_L(
    trades: pd.DataFrame,
    quotes: pd.DataFrame,
    L_set: list[int],
    params: dict,
) -> list[BurstRecord]:
    """Run burst detection at every L in L_set.

    params keys:
        z_thresh          : float
        price_metric_col  : str  (column name before '_z')
        tape_metric_col   : str  (column name before '_z')
    """
    z_thresh = params["z_thresh"]
    price_col = params["price_metric_col"]
    tape_col = params["tape_metric_col"]

    all_bursts: list[BurstRecord] = []

    for L in sorted(L_set):
        # Build bars at this window length
        bars = build_time_bars(trades, quotes, L)

        if bars.empty:
            continue

        # Compute derived metrics
        opens = bars["open"].values.astype(np.float64)
        closes = bars["close"].values.astype(np.float64)
        bars["price_move"] = np.where(
            (opens > 0) & ~np.isnan(opens) & ~np.isnan(closes),
            (closes - opens) / opens * 100.0,
            np.nan,
        )

        # Z-score the requested metrics
        metrics_to_z = []
        if price_col not in bars.columns:
            raise ValueError(f"price_metric_col '{price_col}' not in bar columns: {list(bars.columns)}")
        metrics_to_z.append(price_col)

        if tape_col not in bars.columns:
            raise ValueError(f"tape_metric_col '{tape_col}' not in bar columns: {list(bars.columns)}")
        if tape_col != price_col:
            metrics_to_z.append(tape_col)

        bars_z = compute_global_zscores(bars, metrics_to_z)

        # Detect at this L
        bursts = detect_bursts_at_L(bars_z, z_thresh, price_col, tape_col, L)
        all_bursts.extend(bursts)

    return all_bursts


def deduplicate_bursts(records: list[BurstRecord]) -> list[BurstRecord]:
    """Collapse overlapping bursts across L values.

    Two bursts overlap if their [T_onset, T_end] intervals intersect.
    Collapse rule: keep the burst with the earliest T_onset. On tie,
    keep the largest L. The surviving record's L_set includes all L
    values from collapsed bursts.

    Returns deduplicated list sorted by T_onset.
    """
    if not records:
        return []

    # Sort by T_onset, then by -L (largest L first on tie)
    sorted_records = sorted(records, key=lambda r: (r.T_onset, -r.L))

    merged: list[BurstRecord] = []

    for rec in sorted_records:
        if merged and rec.T_onset < merged[-1].T_end:
            # Overlaps with the last merged burst — absorb
            survivor = merged[-1]
            # Extend T_end if this burst goes further
            if rec.T_end > survivor.T_end:
                survivor.T_end = rec.T_end
            # Merge L_set
            if rec.L not in survivor.L_set:
                survivor.L_set.append(rec.L)
            # Keep the higher z-scores
            survivor.price_z = max(survivor.price_z, rec.price_z)
            survivor.tape_z = max(survivor.tape_z, rec.tape_z)
            # Update price_move_pct to reflect the full span
            # (we don't recompute from tick data; keep the larger move)
            if abs(rec.price_move_pct) > abs(survivor.price_move_pct):
                survivor.price_move_pct = rec.price_move_pct
            survivor.bar_count = max(survivor.bar_count, rec.bar_count)
        else:
            # No overlap — start a new group
            merged.append(BurstRecord(
                T_onset=rec.T_onset,
                T_end=rec.T_end,
                L=rec.L,
                price_z=rec.price_z,
                tape_z=rec.tape_z,
                price_move_pct=rec.price_move_pct,
                L_set=list(rec.L_set),
                bar_count=rec.bar_count,
            ))

    # Sort L_set within each survivor
    for b in merged:
        b.L_set.sort()

    return merged
