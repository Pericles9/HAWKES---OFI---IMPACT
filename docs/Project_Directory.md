---
tags:
  - type/reference
  - project/hawkes-ofi-impact
  - status/wip
created: 2026-04-04
---
# Project Directory

> **Principle:** Every module is self-contained and has no hard dependency on any other module in this project. Core signal modules (`hawkes`, `ofi`, `impact`, `filters`, `features`) can be dropped into a future project with no changes. Calibration scripts and the backtest runner wire them together — but the modules themselves don't know about the runner.

---

## Directory Tree

```
hawkes-ofi-impact/
│
├── config/                              # Persisted parameters — written by calibration, read by live
│   ├── holdout_boundary.json            # Test split boundary date — locked after Phase 0.5
│   ├── lee_ready_thresholds.json        # Two-step classifier thresholds per session hour
│   ├── price_impact_bridge_params.json  # K_tier, V_min, perm_frac per spread tier (Gate 3 thresholds)
│   ├── exit2_subcritical_threshold.json # Burst exhaustion E(t) threshold from Phase C Stage 1
│   ├── gate3_premarket_multiplier.json  # Higher OFI_norm threshold for pre-market Gate 3 if R² < 50%
│   ├── hawkes_params.json              # Fitted α, β_base, μ, ρ, K per symbol/session
│   ├── epg_params.json                # EPG: k_multiplier, half_life, peak_threshold_p — BUILT (Phase I)
│   ├── ofi_gate_params.json           # OFI_norm directional gate threshold — BUILT (Phase E)
│   ├── stop_params.json               # Spread-scaled stop: gamma=1.5, min_stop_pct=0.003 — BUILT (Phase H1)
│   ├── sizing_params.json             # Position sizer: equity=$10K, cap=$3K, half_kelly=0.079 — BUILT (Phase H2)
│   ├── sell_ratio_params.json         # Sell ratio gate threshold=0.525 — BUILT (Phase J2)
│   ├── exit_params.json               # EXIT_2 floor=5.0s, EXIT_5 threshold=0.30, enabled=true — BUILT (Phase H2/J4)
│   └── phase_u.json                   # EXIT_D + LULD + gap gate params: theta=0.75, tau_min=8s, proximity=2.0% — BUILT (Phase U)
│
├── core/                                # Signal modules — modular, no cross-dependencies
│   │
│   ├── hawkes/                          # Hawkes process engine
│   │   ├── __init__.py
│   │   ├── engine.py                    # HawkesEngine — BUILT (Phase A)
│   │   ├── ekf.py                       # KalmanIntensityEstimator + SnyderFilter — BUILT (Phase A)
│   │   ├── regime.py                    # RegimeStateMachine — BUILT (Phase A)
│   │   └── forgetting.py               # Exponential forgetting MLE — BUILT (Phase A)
│   │
│   ├── ofi/                             # Order flow imbalance
│   │   ├── __init__.py
│   │   ├── trade_ofi.py                 # Trade OFI + two-step classifier — BUILT (Phase B)
│   │   └── quote_ofi.py                 # Microprice + quote imbalance — BUILT (Phase B)
│   │
│   ├── impact/                          # Price impact bridge
│   │   ├── __init__.py
│   │   └── price_impact_bridge.py       # PriceImpactBridge — BUILT (Phase C iter 2)
│   │
│   ├── filters/                         # Universe filters
│   │   ├── __init__.py
│   │   └── setup_filter.py              # SetupFilter — BUILT (Phase 0)
│   │
│   ├── events/                          # Event-level gates
│   │   ├── __init__.py
│   │   ├── event_anchor.py              # EventAnchor — T_event detector — BUILT (Phase I)
│   │   └── participation_gate.py        # ParticipationGate — dollar volume intensity gate — BUILT (Phase I)
│   │
│   ├── features/                        # Derived features
│   │   ├── __init__.py
│   │   └── volume_acceleration.py       # compute_vol_accel — BUILT (Phase D)
│   │
│   ├── sizing/                          # Position sizing
│   │   ├── __init__.py
│   │   └── position_sizer.py            # PositionSizer — S-score, Kelly sizing — BUILT (Phase G4)
│   │
│   └── exits/                           # Exit signal modules
│       ├── __init__.py
│       └── luld_proximity.py            # LuldProximityExit — RTH Tier 2 LULD band proximity — BUILT (Phase T)
│
├── data/                                # Data access layer — wraps DuckDB queries
│   ├── __init__.py
│   ├── client.py                        # DuckDB connection + config — NEEDS TO BE BUILT
│   ├── loaders/
│   │   ├── __init__.py
│   │   ├── trades.py                    # Load trades.parquet; compute lambda_ref — BUILT (Phase 0)
│   │   ├── quotes.py                    # Load quotes.parquet — BUILT (Phase 0)
│   │   └── prev_close.py                # Prior-day close lookup w/ daily_bars + parquet fallback chain — BUILT (Phase S)
│   └── schemas/
│       ├── __init__.py
│       └── mom_db.py                    # Column names, types, paths for mom_db — BUILT (Phase 0)
│
├── calibration/                         # One script per calibration phase — runs once, writes config/
│   ├── phase_0_gate_rates.py            # Phase 0: triple-AND pass rate analysis — BUILT
│   ├── phase_0_5_split.py              # Phase 0.5: write holdout_boundary.json — BUILT
│   ├── phase_f0_filter_validation.py    # Phase F0: setup filter validation — NEEDS TO BE BUILT
│   ├── phase_a_hawkes.py               # Phase A: MLE fit, kernel count comparison — BUILT
│   ├── phase_b_ofi.py                  # Phase B: OFI calibration (Q_bar, ambiguity rates) — BUILT (Phase B)
│   ├── phase_b_visuals.py              # Phase B: visual deliverables — BUILT (Phase B)
│   ├── phase_c_impact.py               # Phase C: burst magnitude gate, perm_frac, EXIT 2 — BUILT (Phase C iter 2)
│   ├── phase_d_vol_accel.py            # Phase D: volume acceleration validation — BUILT (Phase D)
│   ├── phase_r_epg.py                 # Phase R: EPG research (R1-R5) — BUILT (Phase R)
│   ├── phase_e_ofi_gate.py            # Phase E: OFI_norm directional gate calibration — BUILT (Phase E)
│   ├── phase_f_excursion.py           # Phase F: MFE/MAE excursion analysis — BUILT (Phase F)
│   ├── phase_f_charts.py              # Phase F: excursion visualization charts — BUILT (Phase F)
│   ├── phase_f_v2_analysis.py         # Phase F v2: feature correlation & 50-chart report — BUILT (Phase F v2)
│   ├── phase_g1_charts.py             # Phase G1: RTH filter charts (escalation halted run) — BUILT (Phase G)
│   ├── phase_g2_features.py           # Phase G2: 7 new trade features — BUILT (Phase G)
│   ├── phase_g3_correlations.py       # Phase G3: feature correlations + 10 charts — BUILT (Phase G)
│   ├── phase_h1_stop_sweep.py         # Phase H1: 6×4 gamma/min_stop grid sweep — BUILT (Phase H)
│   ├── phase_h3_charts.py             # Phase H3: 100-event re-baseline charts — BUILT (Phase H)
│   ├── phase_h4_charts.py             # Phase H4: full val charts — BUILT (Phase H)
│   ├── phase_h4_event_charts.py       # Phase H4: per-event signal charts — BUILT (Phase H)
│   ├── phase_h4_event_charts_pct.py   # Phase H4: per-event pct charts variant — BUILT (Phase H)
│   ├── phase_h4_signal_charts.py      # Phase H4: signal diagnostics — BUILT (Phase H)
│   ├── phase_j2_sell_ratio.py         # Phase J2: sell ratio gate sweep — BUILT (Phase J)
│   ├── phase_j3_post_entry_ofi.py     # Phase J3: post-entry OFI empirical analysis — BUILT (Phase J)
│   ├── phase_j4_smoke.py              # Phase J4: EXIT_5 smoke test — BUILT (Phase J)
│   ├── phase_j4_val.py                # Phase J4: EXIT_5 val comparison — BUILT (Phase J)
│   ├── phase_j4_exit5_sweep.py        # Phase J4: single-pass EXIT_5 threshold sweep — BUILT (Phase J)
│   ├── phase_k_entry_edge.py          # Phase K: forward return edge validation — BUILT (Phase K)
│   ├── phase_k2_inflection.py         # Phase K2: structural break analysis at entries — BUILT (Phase K2)
│   ├── phase_l_features.py            # Phase L: momentum exhaustion & burstiness features — BUILT (Phase L)
│   ├── phase_l_v2_ofi_autocorr.py     # Phase L v2: 5s-binned OFI autocorr across EPG PASS windows — BUILT (Phase L v2)
│   ├── phase_l3_opportunity_set.py    # Phase L3: raw opportunity set (2162 train events, 5s samples in EPG PASS) — BUILT (Phase L3)
│   ├── phase_l3_model.py              # Phase L3: GBT GroupKFold + feature importances + partial dependence — BUILT (Phase L3)
│   ├── phase_m_burst_trajectory.py    # Phase M: burst trajectory + VolumeProfile + Layer 1/3 Spearman — BUILT (Phase M)
│   └── utils/
│       ├── __init__.py
│       ├── splits.py                    # Load/enforce train-val-test splits — NEEDS TO BE BUILT
│       └── bootstrap.py                 # Bootstrap CI utilities — NEEDS TO BE BUILT
│
├── backtest/                            # Backtest runner and walk-forward validation
│   ├── __init__.py
│   ├── runner.py                        # Full replay — spread-scaled stop, sell ratio gate, EXIT_5 — BUILT (Phase E, G, H, J)
│   ├── runner_screening_only.py         # Phase U: setup filter + EPG + gap gate + EXIT_D + LULD — BUILT (Phase S, Phase U)
│   ├── phase_s_charts.py                # Phase S: 6 standalone plotly charts — BUILT (Phase S)
│   ├── signal_charts.py                 # Per-event signal visualization — BUILT (Phase E)
│   ├── run_phase_u_sensitivity.py       # Phase U: EXIT_D sensitivity sweep (7theta x 7tau = 49 combos) — BUILT (Phase U)
│   ├── charts_phase_u.py                # Phase U: 7 aggregate Plotly charts (T11) — BUILT (Phase U)
│   ├── charts_phase_u_events.py         # Phase U: per-event charts with EXIT_D + LULD markers (T12) — BUILT (Phase U)
│   └── walk_forward.py                  # Rolling 12m calibration / 3m test with bootstrap CIs — NEEDS TO BE BUILT
│
├── tools/                               # Research and tuning utilities (not in live path)
│   └── exit_d_tuning/                   # EXIT_D parameter sweep toolkit — BUILT (Phase T)
│       ├── __init__.py
│       ├── replay.py                    # replay_event_with_intensity — Hawkes+EPG replay with disk cache
│       └── simulate.py                  # simulate_exit_d — replay EXIT_D for arbitrary theta/tau combos
│
├── live/                                # Live trading path
│   ├── feed/
│   │   ├── __init__.py
│   │   └── stream.py                    # WebSocket feed parser; pushes to event queue — NEEDS TO BE BUILT
│   ├── signal/
│   │   ├── __init__.py
│   │   └── pipeline.py                  # Single-threaded signal loop; calls core modules per event — NEEDS TO BE BUILT
│   └── execution/
│       ├── __init__.py
│       └── order_manager.py             # Entry/exit order routing; no signal logic here — NEEDS TO BE BUILT
│
└── utils/                               # Shared utilities — no business logic
    ├── __init__.py
    ├── halt_detection.py                # LULD halt window detection from tick gaps — NEEDS TO BE BUILT
    └── slippage.py                      # Transaction cost model; EXIT 1 bps calibration — NEEDS TO BE BUILT
```

---

## Module Specifications

### `core/hawkes/engine.py` — `HawkesEngine`

**Purpose:** Bivariate clock-time Hawkes process with K=1, free beta, adaptive β scaling, and atomic parameter swap for online refitting. Self-contained — takes raw timestamps and sides as input, emits intensity and excitation state.

**Required interface:**
```
HawkesEngine(beta_mle, alpha_self_buy, alpha_cross_buy, alpha_self_sell, alpha_cross_sell,
             mu_buy, mu_sell, lambda_ref, rho_E=0.98, Q_scale=0.01, c_R=0.1)
  .update(t, side) -> HawkesState
  .update_edot(t_i, e_new) -> float
  .compute_excitation_ratio() -> float
  .branching_ratio_base() -> float     # 2×2 spectral radius, β_mle (regime gate)
  .branching_ratio_eff() -> float      # 2×2 spectral radius, β_eff — diagnostics only
  .swap_params(alpha_self_buy, alpha_cross_buy, alpha_self_sell, alpha_cross_sell,
               mu_buy, mu_sell, beta)  # atomic update via threading lock
  .freeze()
  .resume(halt_duration_sec)
  .reset()

HawkesState:
  lambda_buy, lambda_sell, lambda_total
  E, Edot
  n_base, n_eff
  R_buy, R_sell       # scalar (K=1)
  lambda_hat          # from Snyder filter
```

**Dependencies:** `core/hawkes/ekf.py`. Nothing else.

**HPC note:** Inner update loop must be Numba-compiled. K=1 uses scalar operations (no array dot products). See `HPC_Data_Processing.md` for full implementation guidance including warm path refit pattern.

---

### `core/hawkes/ekf.py` — `KalmanIntensityEstimator`, `SnyderFilter`

**Purpose:** Estimate arrival intensity λ̂(t) from inter-arrival times. Log-state EKF ensures positivity without clipping. Snyder filter is implemented alongside EKF for Phase A benchmark.

**Required interface:**
```
KalmanIntensityEstimator(lambda_ref, Q_scale=0.01, c_R=0.1)
  .update(dt) -> float           # returns lambda_hat
  .on_halt_resume(halt_sec)
  .lambda_hat  -> float          # property
  .reset()

SnyderFilter(lambda_ref)
  .update(dt) -> float
  .lambda_hat -> float
```

**Dependencies:** None.

---

### `core/hawkes/regime.py` — `RegimeStateMachine`

**Purpose:** Four-state regime machine (BASELINE → BUILDING → SUPERCRITICAL → COLLAPSE). Stateful — carries lockout counter, entry peak, and halt flag.

**Required interface:**
```
RegimeStateMachine(E_min, n_thresh, E_collapse, p_exit3)
  .update(E, n_base, lambda_hat, vol_accel) -> RegimeSignal
  .on_entry(lambda_hat, E)       # called at trade entry; resets e_peak_entry
  .check_hard_stop(time_since_entry_sec) -> bool    # EXIT 4; checked first
  .freeze()
  .resume(halt_sec)
  .state  -> RegimeState (enum)

RegimeSignal:
  state: RegimeState
  exit_signal: ExitSignal | None   # EXIT_1 through EXIT_4 or EXIT_AT_LIFT
```

**States:** `BASELINE`, `BUILDING`, `SUPERCRITICAL`, `COLLAPSE`

**Exit signals:** `EXIT_1` (price stop — emitted by caller, not here), `EXIT_2_SUBCRITICAL`, `EXIT_2_SUPERCRITICAL`, `EXIT_3`, `EXIT_4`, `EXIT_AT_LIFT`

**Post-collapse lockout:** ≥50 events required before BASELINE → BUILDING can re-fire.

**Dependencies:** None. EXIT 4 threshold loaded from constructor argument.

---

### `core/hawkes/forgetting.py` — exponential forgetting MLE

**Purpose:** Fit Hawkes parameters (α, μ, β) from a historical event sequence using exponential forgetting. K=1 with free beta. Memory is indexed by event count, not timestamp. Includes `fit_online()` entry point for warm-path refitting.

**Required interface:**
```
fit_hawkes_forgetting(
    timestamps, sides,
    rho, lambda_ref,
    T=None, init_params=None,
    symmetric=False, n_restarts=5,
    beta_bounds=(1.0, 500.0)
) -> HawkesParams

fit_online(
    event_buffer, rho, prev_params
) -> HawkesParams
    # Uses prev_params as warm start for optimizer

HawkesParams:
  alpha_buy_self: float      # scalar (K=1)
  alpha_buy_cross: float
  alpha_sell_self: float
  alpha_sell_cross: float
  mu_buy, mu_sell
  beta: float                # fitted decay rate
  log_likelihood
  n_events_used
```

**Dependencies:** `core/hawkes/engine.py` (for LL computation). Numba-compiled inner loop.

---

### `core/ofi/trade_ofi.py`

**Purpose:** Trade-based OFI using the two-step microprice classifier. Self-contained — can be called on any trade stream, not just mom_db.

**Required interface:**
```
classify_trade(price, bid, ask, bid_sz, ask_sz, ambiguity_thresh) -> int  # +1, -1, 0 (AMBIGUOUS)

compute_trade_ofi(
    timestamps, prices, bids, asks, bid_szs, ask_szs,
    window_sec=10,
    ambiguity_thresh=None,     # loaded from config if None
    session_hour=None
) -> OFIResult

OFIResult:
  ofi_gate           # raw signed volume sum
  ofi_norm           # spread-normalized
  q_bar              # rolling mean trade size
  ambiguity_rate     # final (after both steps), per 60s
  step2_activation   # fraction classified by Step 2
```

**Q_bar guard:** ≥50 trades required. Falls back to per-tier median from training catalog if below threshold.

**Dependencies:** None. Config loaded from `config/lee_ready_thresholds.json`.

---

### `core/ofi/quote_ofi.py`

**Purpose:** Quote-based OFI signals. Vectorized; no state.

**Required interface:**
```
compute_microprice(bid_px, ask_px, bid_sz, ask_sz) -> float
compute_quote_imbalance(bid_sz, ask_sz) -> float
apply_persistence_filter(qi_series, min_consecutive=3) -> np.ndarray
```

**Dependencies:** None.

---

### `core/impact/price_impact_bridge.py` — `PriceImpactBridge`

**Purpose:** Burst magnitude gate (Gate 3) and persistence bridge for exit timing. Stratified by spread tier. Persists all fitted parameters to `config/price_impact_bridge_params.json`. Reformulated 2026-03-21: OFI impact prediction replaced with burst magnitude + activity qualifier after R^2 < 0.001 finding.

**Required interface:**
```
PriceImpactBridge(config_path='config/price_impact_bridge_params.json')
  .calibrate(per_event_results) -> CalibrationResult
  .check_gate3(delta_mid_5s, spread, dollar_vol, tier) -> bool
  .spread_widening_flag(quotes, t, window_sec=10) -> bool
  .recalibrate(lookback_days=90)

CalibrationResult:
  k_tier                     # spread multiplier per tier for Gate 3
  v_min                      # minimum dollar volume (activity qualifier)
  perm_frac_by_tier          # OLS slope Cov(dm60,dm5)/Var(dm5) — exit timing signal
  pass_rate_by_tier          # fraction passing Gate 3 per tier
  same_dir_rate_by_tier      # same-direction continuation rate per tier
  amplification_rate_by_tier # pf > 1 rate per tier
```

**Dependencies:** None at runtime (check_gate3 is a simple threshold check). Calibration uses `core/hawkes/engine.py` for E(t) replay and `core/ofi/trade_ofi.py` for OFI computation. — BUILT (Phase C iter 2)

---

### `core/filters/setup_filter.py` — `SetupFilter`

**Purpose:** Composite illiquidity filter. Runs on 1-minute OHLCV bars. Self-calibrating via exponential forgetting. See [[Tradeable Setup Filter]] for full spec.

**Required interface:**
```
SetupFilter(rho_slow=0.985, rho_fast=0.90, composite_thresh=0.65)
  .update(bar: OHLCVBar) -> FilterState
  .reset()
  .is_qualified() -> bool
  .provisional_qualified(high_thresh=0.75) -> bool   # before 65-bar warm-up
  .freeze()                                          # LULD halt
  .resume()

FilterState:
  range_score, vol_score, thin_score, body_score
  composite_q
  smoothed_q
  bars_elapsed
  is_warmed_up

OHLCVBar:
  open, high, low, close, volume, dollar_volume, timestamp
```

**Dependencies:** None. Fully self-contained.

---

### `core/features/volume_acceleration.py`

**Purpose:** Tick-level volume acceleration for EXIT 3 still-in-play confirmation.

**Required interface:**
```
compute_vol_accel(
    timestamps, sizes,
    window_sec=5,
    min_trades=10
) -> float   # NaN if min_trades not met in window — no-signal, not a veto
```

**Additional interface (calibration/visualization):**
```
compute_vol_accel_series(
    timestamps, sizes,
    window_sec=5,
    min_trades=10
) -> np.ndarray   # vol_accel at every trade timestamp
```

**Dependencies:** None. Numba JIT-compiled. — BUILT (Phase D)

---

### `data/client.py` — DuckDB connection

**Purpose:** Single point of entry for all DuckDB queries. Enforces column pruning, predicate pushdown, and thread settings.

**Required interface:**
```
get_connection() -> duckdb.DuckDBPyConnection
  # threads=10, memory_limit='24GB', temp_directory='/tmp/duckdb'

# Context manager usage:
with get_connection() as con:
    result = con.execute(query).fetchnumpy()
```

**Dependencies:** None outside of `duckdb`.

---

### `data/loaders/trades.py`

**Purpose:** Load trades.parquet for a given symbol + date. Reconstructs 1-minute bars for setup filter. Computes lambda_ref per session.

**Required interface:**
```
load_trades(ticker, date, session_start='04:00', session_end='20:00') -> TradeArrays
  # Returns struct-of-arrays: timestamps (int64 ns), prices, sizes, sides

load_bars_1m(ticker, date) -> BarArrays
  # Reconstructed 1m OHLCV from tick data; dollar_volume = sum(price × size)

compute_lambda_ref(ticker, lookback_days=3) -> float
  # Baseline arrival rate from T-3 to T-1 days in the 7-day event window
```

**Dependencies:** `data/client.py`, `data/schemas/mom_db.py`.

---

### `data/loaders/quotes.py`

**Purpose:** Load quotes.parquet for a given symbol + date.

**Required interface:**
```
load_quotes(ticker, date, session_start='04:00', session_end='20:00') -> QuoteArrays
  # Returns struct-of-arrays: timestamps (int64 ns), bids, asks, bid_szs, ask_szs
```

**Dependencies:** `data/client.py`, `data/schemas/mom_db.py`.

---

### `utils/halt_detection.py`

**Purpose:** Identify LULD halt windows from tick gaps. A halt is any period ≥ N seconds with no trades during an otherwise active session. Returns a list of (start, end) intervals in unix nanoseconds.

**Required interface:**
```
detect_halts(
    timestamps,                  # int64 unix ns
    session_start_ns,
    session_end_ns,
    min_gap_sec=30
) -> list[tuple[int, int]]       # [(halt_start_ns, halt_end_ns), ...]

is_in_halt(t_ns, halt_windows) -> bool
```

**Dependencies:** None.

---

### `utils/slippage.py`

**Purpose:** Transaction cost model. Provides EXIT 1 bps calibration and expected fill cost estimates.

**Required interface:**
```
calibrate_adverse_fill_bps(
    spread_tier,
    training_events_df
) -> float   # EXIT 1 hard stop in bps (50–75 range for 1–3% spread names)

estimate_slippage(size, spread, tier) -> float   # expected round-trip cost
```

**Dependencies:** None.

---

### `backtest/runner.py`

**Purpose:** Replay a historical event catalog end-to-end. Wires all core modules together. One entry per event; no pyramiding. All calibration consumed from `config/`. Does not modify any config.

**Wire-up order:**
1. Load split masks from `calibration/utils/splits.py`
2. Assert event dates ≤ holdout boundary (enforcement guard)
3. For each event: load trades + quotes via `data/loaders/`
4. Reconstruct bars → run `SetupFilter`
5. Replay tick stream → `HawkesEngine` + `KalmanIntensityEstimator` + `RegimeStateMachine`
6. Per-trade: `compute_trade_ofi` + `compute_microprice` + `compute_quote_imbalance`
7. `PriceImpactBridge.predict_permanent()` for Gate 3
8. `compute_vol_accel` for EXIT 3
9. `halt_detection` for state freeze/resume
10. Entry gate (AND or scoring); exit stack in order EXIT 4 → EXIT 1 → EXIT 2 → EXIT 3 → EXIT_AT_LIFT

**Dependencies:** All `core/` modules, `data/loaders/`, `utils/`.

**MANDATORY VERIFICATION -- Online Refitting**
Before any backtest run is accepted as valid:
1. Run a single-event trace and confirm [REFIT] log lines appear (or n_base transitions in output)
2. Confirm n_base varies across trades (not constant)
3. Confirm lambda_ref is per-event (not global)
A run where n_base is constant across all trades has a defective runner and must not be used for analysis.

---

### `live/signal/pipeline.py`

**Purpose:** Single-threaded signal loop for live trading. Stateful — holds all module instances across events. Called by feed thread via event queue. Must never do I/O.

**Design:**
- All module instances loaded at startup; parameters read from `config/` once
- `process_trade_event(t, price, size, bid, ask, bid_sz, ask_sz)` called per trade
- `process_quote_event(t, bid, ask, bid_sz, ask_sz)` called per quote update
- Returns `SignalState` (current gate status + any exit signal)
- Halt windows injected via `on_halt_start()` / `on_halt_end()`

**Dependencies:** All `core/` modules, `utils/halt_detection.py`, `utils/slippage.py`.

---

## Module Dependency Graph

```
data/client.py
     │
     ├── data/loaders/trades.py ──► data/schemas/mom_db.py
     └── data/loaders/quotes.py ──► data/schemas/mom_db.py

core/hawkes/ekf.py          (no deps)
core/hawkes/forgetting.py ──► core/hawkes/engine.py
core/hawkes/regime.py       (no deps)
core/hawkes/engine.py ──────► core/hawkes/ekf.py

core/ofi/trade_ofi.py       (no deps; reads config/)
core/ofi/quote_ofi.py       (no deps)

core/impact/price_impact_bridge.py ──► core/ofi/trade_ofi.py
                                   ──► core/hawkes/engine.py

core/filters/setup_filter.py     (no deps)
core/features/volume_acceleration.py  (no deps)

utils/halt_detection.py     (no deps)
utils/slippage.py           (no deps)

calibration/*.py ──► core/*, data/*, utils/*
backtest/runner.py ──► core/*, data/*, utils/, calibration/utils/
live/signal/pipeline.py ──► core/*, utils/
live/execution/order_manager.py  (no core deps; I/O only)
```

---

## Config File Schemas

### `config/holdout_boundary.json`
```json
{
  "boundary_date": "YYYY-MM-DD",
  "train_event_count": 0,
  "validation_event_count": 0,
  "test_event_count": 0,
  "locked": true
}
```

### `config/lee_ready_thresholds.json`
```json
{
  "pre_market": { "step1_ambiguity_thresh": 0.10, "step2_margin": 0.5, "veto_rate_pct": 85 },
  "regular_hours": { "step1_ambiguity_thresh": 0.10, "step2_margin": 0.5, "veto_rate_pct": 85 },
  "post_market": { "step1_ambiguity_thresh": 0.10, "step2_margin": 0.5, "veto_rate_pct": 85 }
}
```

### `config/price_impact_bridge_params.json`
```json
{
  "gate3": {
    "k_tier": { "tight": 1.0, "medium": 1.0, "wide": 0.5 },
    "v_min": 100000.0
  },
  "perm_frac": {
    "tight": { "slope": 0.0, "r2": 0.0, "n_events": 0 },
    "medium": { "slope": 0.0, "r2": 0.0, "n_events": 0 },
    "wide":  { "slope": 0.0, "r2": 0.0, "n_events": 0 }
  },
  "calibration_date": "2026-03-21",
  "notes": "Gate 3 reformulated: burst magnitude + activity qualifier"
}
```

### `config/hawkes_params.json`
```json
{
  "K": 1,
  "beta": 50.0,
  "alpha_self_buy": 0.0,
  "alpha_cross_buy": 0.0,
  "alpha_self_sell": 0.0,
  "alpha_cross_sell": 0.0,
  "mu_buy": 0.0,
  "mu_sell": 0.0,
  "rho": 0.9999,
  "refit_interval_events": 50,
  "n_thresh": 0.0,
  "fit_date": "YYYY-MM-DD"
}
```

### `config/ofi_gate_params.json`

```json
{
  "ofi_norm_threshold": 0.0,
  "calibrated_on": "train_epg_pass",
  "n_gate_fires": 185978277,
  "pass_rate_at_threshold": 0.5306,
  "fraction_positive": 0.5306
}
```

---

## Build Order

Follow this sequence. Each step has blocking conditions defined in [[Scanner-Hawkes-OFI Impact]] and [[Tradeable Setup Filter]].

1. `data/` layer — loaders, client, schemas
2. `utils/halt_detection.py`, `utils/slippage.py`
3. `core/filters/setup_filter.py` → Phase F0 validation
4. `calibration/phase_0_gate_rates.py` → Phase 0 (blocking)
5. `calibration/phase_0_5_split.py` → Phase 0.5 (blocking)
6. `core/hawkes/ekf.py`, `core/hawkes/forgetting.py`, `core/hawkes/engine.py`, `core/hawkes/regime.py` → Phase A
7. `core/ofi/trade_ofi.py`, `core/ofi/quote_ofi.py` → Phase B
8. `core/impact/price_impact_bridge.py` → Phase C
9. `core/features/volume_acceleration.py` → Phase D
10. `backtest/runner.py`, `backtest/walk_forward.py` → Phase E
11. `live/` layer — after Phase E success criteria are met
