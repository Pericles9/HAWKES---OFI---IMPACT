"""Oracle Burst Labeler — sandbox burst detection for momentum events."""

from burst_detection.data import load_trades, load_quotes
from burst_detection.bars import build_time_bars
from burst_detection.zscore import compute_global_zscores
from burst_detection.detect import BurstRecord, detect_bursts_at_L, scan_all_L, deduplicate_bursts
from burst_detection.viz import plot_event_with_bursts

__all__ = [
    "load_trades",
    "load_quotes",
    "build_time_bars",
    "compute_global_zscores",
    "BurstRecord",
    "detect_bursts_at_L",
    "scan_all_L",
    "deduplicate_bursts",
    "plot_event_with_bursts",
]
