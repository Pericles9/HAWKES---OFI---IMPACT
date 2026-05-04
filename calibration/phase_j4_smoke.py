#!/usr/bin/env python3
"""
Phase J4 smoke test -- verify EXIT_5 fires correctly on a single event.
Checks all 5 required conditions.
"""
from __future__ import annotations
import json, math, logging, sys
from pathlib import Path

logging.disable(logging.CRITICAL)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders.trades import list_events
from data.schemas.mom_db import CONFIG_DIR
from backtest.runner import _process_event

with open(CONFIG_DIR / "holdout_boundary.json") as f:
    boundary = json.load(f)
val_start = boundary["val_split_start_date"]
test_start = boundary["test_split_start_date"]

all_events = list_events(min_mom=50.0, require_date=True)
val_events = [e for e in all_events if val_start <= e["date"] < test_start]

# Use SNGX 2024-07-09 (large event, many trades)
target = next((e for e in val_events if e["ticker"] == "SNGX" and e["date"] == "2024-07-09"), None)
if target is None:
    # Fallback: first val event
    target = val_events[0]

print(f"Smoke test event: {target['ticker']} {target['date']} (mom={target['mom_pct']})")

with open(CONFIG_DIR / "hawkes_params.json") as f:
    hp = json.load(f)
with open(CONFIG_DIR / "q_bar_tiers.json") as f:
    qbar = json.load(f)

args = {
    "ticker": target["ticker"], "date": target["date"], "mom_pct": target["mom_pct"],
    "event_idx": 0, "hawkes_params": hp, "rho_E": 0.99, "rho": 0.99,
    "q_bar_cfg": qbar, "gate3_k": 0.25, "exit1_stop_bps": 75.0,
    "max_hold_sec": 90.0, "p_exit3": 0.70, "exit2_threshold": 1.2,
    "ofi_norm_threshold": 0.0, "min_price": 0.0, "use_setup_filter": True,
    "session_filter": "none", "stop_gamma": 1.5, "stop_min_pct": 0.003,
    "exit2_floor_sec": 5.0, "sizer_equity": 10000.0, "sizer_cap": 3000.0,
    "sizer_half_kelly": 0.079, "sizer_quarter_kelly": 0.040,
    "sell_ratio_threshold": 0.525,
    "exit5_enabled": True, "exit5_min_hold_sec": 2.0,
    "exit5_max_hold_sec": 5.0, "exit5_ofi_threshold": 0.20,
}

results = _process_event(args)
trades = [r for r in results if r.get("status") == "trade"]
exit5 = [r for r in trades if r.get("exit_type") == "EXIT_5"]

print(f"Total trades: {len(trades)}")
print(f"EXIT_5 fires: {len(exit5)}")
print(f"Exit breakdown: { {k: sum(1 for r in trades if r.get('exit_type')==k) for k in ['EXIT_1','EXIT_2','EXIT_3','EXIT_4','EXIT_5']} }")

# Condition 1: EXIT_5 fires at least once
c1 = len(exit5) > 0
print(f"\nCondition 1 (EXIT_5 fires >= 1): {'PASS' if c1 else 'FAIL'} ({len(exit5)} fires)")

# Condition 2: all EXIT_5 fires within [2s, 5s]
bad_holds = [r["hold_time_sec"] for r in exit5 if not (2.0 <= r["hold_time_sec"] <= 5.0)]
c2 = len(bad_holds) == 0
print(f"Condition 2 (hold in [2s,5s]): {'PASS' if c2 else 'FAIL'}", end="")
if exit5:
    holds = [r["hold_time_sec"] for r in exit5]
    print(f" (min={min(holds):.3f}s max={max(holds):.3f}s)", end="")
print()

# Condition 3: post_entry_ofi_norm is not None for all EXIT_5
c3 = all(r.get("post_entry_ofi_norm") is not None for r in exit5)
print(f"Condition 3 (no NaN OFI at fire): {'PASS' if c3 else 'FAIL'}")

# Condition 4: OFI < -0.20 at fire
bad_ofi = [r["post_entry_ofi_norm"] for r in exit5 if r.get("post_entry_ofi_norm", 0) >= -0.20]
c4 = len(bad_ofi) == 0
print(f"Condition 4 (OFI < -0.20 at fire): {'PASS' if c4 else 'FAIL'}", end="")
if exit5:
    ofis = [r["post_entry_ofi_norm"] for r in exit5]
    print(f" (min={min(ofis):.4f} max={max(ofis):.4f})", end="")
print()

# Condition 5: trade record has exit_type='EXIT_5' and post_entry_ofi_norm field
c5 = (all("post_entry_ofi_norm" in r for r in exit5) and
      all(r["exit_type"] == "EXIT_5" for r in exit5))
print(f"Condition 5 (record fields correct): {'PASS' if c5 else 'FAIL'}")

all_pass = c1 and c2 and c3 and c4 and c5
print(f"\nSMOKE TEST: {'PASS' if all_pass else 'FAIL'}")
sys.exit(0 if all_pass else 1)
