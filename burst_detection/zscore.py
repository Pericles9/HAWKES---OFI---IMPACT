"""Global (oracle) z-score computation for burst labeling.

IMPORTANT: The z-scores computed here use the FULL event distribution
(all bars, all timestamps). This is intentional look-ahead for oracle
labeling. Do NOT replace with a rolling or trailing window. The purpose
of this module is to identify which bars were extreme relative to the
entire event -- a retrospective, non-causal computation used only for
sandbox labeling, never for live signals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_global_zscores(
    bars: pd.DataFrame,
    metrics: list[str],
) -> pd.DataFrame:
    """Compute global z-scores for each metric column.

    For each metric, z = (x - mean) / std using the full event
    distribution. Bars with trade_count == 0 or NaN in the metric
    are excluded from mean/std but still receive a z-score.

    Raises ValueError if std == 0 for any metric (escalation criterion).

    Returns a copy of bars with additional '{metric}_z' columns.
    """
    result = bars.copy()

    for metric in metrics:
        if metric not in result.columns:
            raise ValueError(f"Metric column '{metric}' not found in bars DataFrame")

        values = result[metric].values.astype(np.float64)

        # Active bars: trade_count > 0 and metric is not NaN
        active = (result["trade_count"].values > 0) & ~np.isnan(values)

        if active.sum() < 2:
            raise ValueError(
                f"Fewer than 2 active bars for metric '{metric}' "
                f"(got {active.sum()}). Cannot compute z-scores."
            )

        active_vals = values[active]
        mu = np.mean(active_vals)
        sigma = np.std(active_vals, ddof=0)

        if sigma == 0.0:
            raise ValueError(
                f"Standard deviation is 0 for metric '{metric}' "
                f"(n_active={active.sum()}, mean={mu}). "
                f"All active bars have identical values."
            )

        z = (values - mu) / sigma
        result[f"{metric}_z"] = z

    return result
