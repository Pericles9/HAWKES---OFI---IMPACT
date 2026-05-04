"""Unit tests for data.loaders.prev_close.

Five known-good (ticker, date, prev_close) tuples sourced from the
data/daily/*.parquet files via direct inspection on 2026-04-26. If the
underlying daily catalog changes, regenerate the expected values:

    python -c "from data.loaders.prev_close import get_prev_close; \
        print(get_prev_close('ACON', '2024-01-26'))"
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders.prev_close import get_prev_close


KNOWN_GOOD = [
    ("ACON", "2024-01-26", 3.48),
    ("AAL",  "2024-12-05", 14.88),
    ("ABVC", "2024-01-03", 1.77),
    ("ADIL", "2024-02-29", 1.58),
    ("AEHL", "2024-02-13", 0.49),
]


@pytest.mark.parametrize("ticker, date, expected", KNOWN_GOOD)
def test_prev_close_known_events(ticker: str, date: str, expected: float):
    """Each known event resolves to the expected prev_close."""
    result = get_prev_close(ticker, date)
    assert result is not None, f"{ticker} {date} returned None"
    assert abs(result - expected) < 1e-6, (
        f"{ticker} {date}: expected {expected}, got {result}"
    )


def test_prev_close_unknown_ticker_returns_none():
    """A ticker with no daily data and no prior event-day data returns None."""
    result = get_prev_close("ZZZZNOTREAL", "2024-01-15")
    assert result is None
