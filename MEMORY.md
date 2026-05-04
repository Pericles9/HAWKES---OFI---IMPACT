# MEMORY.md -- hawkes-ofi-impact

## Active State

**Phase U -- EXIT_D + LULD Integration -- PENDING APPROVAL (2026-05-01).**

- 3 changes to runner_screening_only.py: (1) gap gate queued wait-and-enter, (2) EXIT_D timer exit, (3) LULD proximity exit.
- Config: config/phase_u.json (theta=0.75, tau_min=8s, proximity_pct=2.0, gap=0.30).
- Results (100-event val seed=42): PF=1.0962 (vs Phase S PF=1.2709), 385 trades (vs 345).
- EXIT_D: 113 fires, PF=1.79, mean +1.67%. Improves 55.8% of intercepted trades vs natural exit.
- LULD: 16 fires, PF≈0, mean -5.97%. All RTH. Risk protection but costly on this sample.
- EPG window close: 256 trades, PF=0.79. Selection effect -- EXIT_D cherry-picks best trades, remaining EPG lower quality.
- Pre-market REGRESSED: PF 1.73→0.90 (104 trades). RTH stable: PF 1.1587→1.1566 (280 trades).
- Gap gate queued: 40 entries from wait-and-enter logic (new, not in Phase S). All entries have intraday>=30%.
- Key architectural note: LULD pre-computed in Stage 5 (before main loop) to avoid stateful re-entry.
- Entry state machine: entry only fires on rising PASS edges (prev_state in INACTIVE/WARMUP/FAIL -> PASS). After exit mid-PASS window, no re-entry until next rising edge -- one trade per PASS window maximum.
- T10 sensitivity sweep complete (2026-05-02): 49 combos. Best: theta=0.65, tau=4s, PF=1.3848 (exceeds Phase S 1.2709). All top-9 combos use theta<=0.70. Phase U default (theta=0.75) is suboptimal -- no out-of-sample confirmation yet.
- T11: 7 aggregate charts in results/phase_u/100_val_seed42/charts/. T12: 51/81 per-event charts in event_charts/.
- OPEN QUESTIONS for owner: (1) LULD threshold tightening (2% -> 1%?), (2) EXIT_D pre-market gate (RTH only?), (3) queued entry quality filter, (4) re-run at theta=0.65/tau=4s before test split.

**Phase T -- Halt Proximity + EXIT_D Tuning -- PENDING APPROVAL (2026-05-01).**

- Part A: `core/exits/luld_proximity.py` (LuldProximityExit, Tier 2 bands, RTH only). Tests: 9/9 pass.
- Part B: `tools/exit_d_tuning/` package -- CLI sweep, disk-cached replay. ANGH 2023-11-21, 20 combos. Top: theta=0.75, tau_min=8s, sum_delta=+17.9%.
- Full writeup: docs/Phase_T_Results.md.

**Phase S -- Screening-Only Baseline -- PENDING APPROVAL (2026-04-27).**

- 100-event val seed=42 random sample (year-stratified, same method as Phase E v6 / Phase J).
- 81 events produced trades; 19 dropped out: 9 setup_filter_fail, 8 missing_prev_close, 1 insufficient_trades, 1 errored (ATLN 2024-06-26 -- quotes.parquet missing on disk).
- **Escalation #1 TRIGGERED:** 8 of 100 missing_prev_close > 5% threshold. Owner approved continuation with the 81-event subset.
- Headline: PF=1.2709, n_trades=345, win=43.48%, mean_pnl=+0.3767%, total_pnl=+129.96%, mean_hold=312s, median_hold=25.9s.
- Closest available baseline (no 100-event seed=42 file on disk): full-val Phase J PF=1.7291. The two columns differ in event count and composition.
- Pre-market PF=1.7338 (n=91, win 35.16%) > regular_hours PF=1.1587 (n=253, win 46.64%). Post-market only 1 trade.
- 100% of trades exit by `epg_window_close`. No `session_end` exits.
- Gap gate: 64.47% of 971 PASS edges blocked. Intraday %-up at entry: median 58.64%, p25 41.88%, max 2093.62%.
- Per-event PnL not concentrated: top event = OMH 2024-02-13 = 8.35% of total |abs PnL|.
- **DuckDB has zero tables** -- the prev_close priority-1 lookup (`daily_bars` table) is functionally unavailable. Chain effectively runs daily/*.parquet then prior trades parquet.
- New code: `backtest/runner_screening_only.py`, `backtest/phase_s_charts.py`, `data/loaders/prev_close.py`, `tests/test_prev_close.py` (6/6 pass).
- Outputs: results/phase_s/100_val_seed42/{per_trade.parquet, per_event_summary.json, run_summary.json, skipped_events.json, charts/01-06.html}
- Full writeup: `Phase_S_Results.md` (project root, per spec).

**Phase N -- Oracle Burst Labeler (sandbox) -- FLAGGED FOR REVISIT (2026-04-22).**

- Package built: burst_detection/{data, bars, zscore, detect, viz}.py + notebooks/burst_detection_sandbox.ipynb
- T8 single-event run on ACON 2024-01-26: 88 post-dedup bursts, Lee-Ready 100% coverage (90.7% signed), no escalation triggered
- **FLAW:** filtered/{TICKER}_{DATE}_*/trades.parquet contains 7-trading-day window (T-3..T+3, ~247k trades for ACON). Loaders return all 7 days. Global z-scores then normalize against the 7-day distribution, not the event-day distribution. Heavy-tailed distribution (max z=25-30) means z_thresh=1.5 is too loose. Single-bar bursts dominate.
- **NOT APPROVED.** Labels are not faithful to the oracle definition until loaders are scoped to event-day session (4 AM - 8 PM ET on event date only).
- Open issues for revisit: (1) loader scoping fix [critical], (2) empirically calibrate z_thresh, (3) minimum-duration floor for bursts, (4) burst-level (not per-bar) directional check, (5) ET display in JSON output, (6) bucket-boundary alignment at L=60s.
- Full writeup: docs/Phase N Results.md

**Phase M -- Burst Trajectory Research -- COMPLETE, APPROVED (2026-04-21).**

- 3,971 events processed (10 errors: missing quotes.parquet, 0.25%). 31,739 burst windows, 2,690,494 LVN entry samples. All hard stops passed.
- Layer 1 (burst-level Spearman, n~24k-28k): prior_burst_mfe_mean rho=+0.531***, prior_burst_success_rate +0.493***, epg_flip_count +0.223***, epg_pass_fraction +0.112***, n_base_vs_event_mean +0.115***, cvd_slope_T0 +0.100***, poc_distance_pct +0.079***, n_base_trend -0.086***, price_retention +0.036***. profile_shape_encoded rho=+0.002 (p=0.80, NOT significant -- drop this feature).
- Layer 3 (LVN clearance, n=2.69M): rho=+0.1053, p=0.0, CI=[+0.104,+0.107], cap=30.5 ticks (99th pct).
- Maturity: mature bursts (>=500 trades AND >=600s, 77.1%) have mean MFE +0.049 vs immature +0.020 (2.5x). Null outcome rates nearly identical -- maturity amplifies signal, not noise.
- COLD_START_EXEMPT features (prior_burst_mfe_mean, prior_burst_success_rate): structurally null for first 1-2 bursts per event; exempt from T3 40% hard stop check.
- Outputs: results/phase_m/{burst_windows.parquet, burst_profile_states.parquet, burst_features_layer1.parquet, entry_lvn_features.parquet, layer1_spearman.json, layer3_lvn_spearman.json, burst_maturity_breakdown.json, charts/01_layer1_rho_bar.html, charts/02_lvn_clearance_scatter.html}
- Script: calibration/phase_m_burst_trajectory.py (~1,344 lines). Full run: ~14 hours, 5 workers. T6 Spearman on 2.69M records alone: ~13 min.

**Phase L3 -- Entry Gate Stack Research -- L3-F2 COMPLETE, PENDING APPROVAL (2026-04-17).**

- L3-F1 complete (2026-04-16): 3,179,112 samples, 3,683 events with data, 10 errors (0.25%). MFE null 6.00%, ofi_bin_consistency null 2.90%.
- L3-F2 complete (2026-04-17): GBT GroupKFold k=5, log1p target, n=2,943,250.
- **CV Spearman rho = 0.3307 ± 0.005** -- strongly PASS (threshold 0.10). Tight std signals consistent generalization across event groups.
- Top feature importances: hawkes_ll_50 (25.7%), hawkes_ll_100 (20.4%), E_margin (15.5%) -- LL windows 50+100 alone = 46.1%.
- Strongest event-level correlations: trade_arrival_rate_10s (rho=+0.762), hawkes_ll_25/50 (+0.750/+0.744), e_peak_ratio (-0.511), spread_pct (-0.458).
- All 7 escalation checks: PASS. hawkes_ll_50 rank=1 (threshold: top 5). PD peaks ~98th pct (shape classifier artifact -- visual verification recommended).
- ofi_norm_10s and burst_age_sec are ns at event level (p=0.18, p=0.34) despite significant entry-level. Low GBT importance (1.1%, 2.7%).
- Output: results/phase_l3/{gbt_summary.json, correlation_summary.json, charts/} -- 22 HTML charts in charts/ subdir.
- Docs updated: docs/Phase_L3_Results.md

**Phase L v2 -- Mid-Structure OFI Autocorrelation -- PENDING APPROVAL (2026-04-13).**

- 1,088 events, ~2 min runtime (6 workers). Zero null values for ofi_autocorr_5s.
- ofi_autocorr_5s (5s-binned signed vol, EPG PASS windows): rho=+0.3148, p=1.89e-26, CI=[+0.263,+0.369] -- SIGNIFICANT (2.4x vs Phase L tick-level)
- ofi_autocorr_10s (10s bins): rho=+0.2014, p=2.04e-11, CI=[+0.144,+0.259] -- SIGNIFICANT
- pass_window_ac_std: rho=+0.021, p=0.494 -- ns
- sell_ratio_cv: rho=-0.0786, p=0.010 (**) -- confirmed from Phase L
- burstiness_fano: rho=-0.0901, p=0.003 (**) -- confirmed from Phase L
- cvd_slope, cvd_div, burstiness_cv, spread_slope: all ns
- EPG: median 10.0 PASS windows, 3732s total PASS per event
- Results: results/phase_l_v2/

**Phase L -- Momentum Exhaustion & Burstiness -- SUPERSEDED by Phase L v2 (tick-level ofi_autocorr misspecified).**

- ofi_autocorr tick-level rho=+0.129 (p=5.6e-05) -- measures sub-second HFT, not strategy timescale
- sell_ratio_cv rho=-0.0786, burstiness_fano rho=-0.0901 -- carried forward to v2 unchanged
- Results: results/phase_l/

**Phase K2 -- Entry Inflection Analysis -- PENDING APPROVAL (2026-04-12).**

- 161,192 entries (deduped), 1,088 events, matched baseline timestamps
- arrival_delta: mean +0.253 entry vs -0.080 baseline (p=0.010, r=-0.006). Event rho=+0.106 (p=4.5e-04).
- ofi_delta: mean -0.044 entry vs -0.026 baseline (p=4.4e-68, r=+0.037). Entry MORE negative than baseline -- entries during momentary sell OFI dips. Event rho=+0.128 (p=2.1e-05).
- rv_ratio: mean 3.12 entry vs 366.5 baseline (p=3.4e-11, r=-0.015). Event rho=+0.022 (p=0.46, ns).
- Results: results/phase_k2/

**Phase K -- Entry Edge Validation -- ESCALATION K4a (2026-04-12).**

- K4a hard stop: mean cost-adj return t+10s = -0.000389 (threshold: must be > 0)
- Median = +0.000823 (positive); 52% positive entries; mean dragged by fat left tail
- t+5s and t+10s computed; t+30s/t+60s/t+90s not run (hard stop after t+10s)
- Awaiting owner direction before proceeding

**Phase J4 EXIT_5 -- APPROVED (2026-04-11).**

- EXIT_5: cut position when post_entry_ofi_norm < -0.30 in [2s, 5s] window after entry
- Full val: PF=1.7291, EXIT_1%=25.4%, EXIT_5%=20.0%, WF 5th pct 100%>1.0 (min=1.653)
- Config: exit_params.json exit5_enabled=true, exit5_ofi_threshold=0.30

**Phase R (Event Participation Gate Research) -- approved (2026-03-22):**

- R1: 100% crossing rate at all k values (3,5,10,20). Median crossing times: k=3->11.6s, k=5->30.3s, k=10->53.2s, k=20->74.0s
- R2 (causal running peak): First fail at 65% threshold: tau=120s->473s, tau=300s->1001s, tau=600s->1812s. Pass fraction: tau=300s p=0.65 -> 11% of session. 0% events never fail.
- R3 ESCALATION: Pooled correlation lambda_V vs price move = 0.0117 (below 0.3 threshold). Per-event median 0.3189. Lambda_V is a reasonable activity filter but weak price movement predictor.
- R4: 415 continuation pairs, 65-71% cross within 60s
- R5: 100% crossing at all k for both pre-market and regular hours
- **Key bug caught by owner:** Initial R2 used global session max (look-ahead bias). Fixed to causal running peak.

**Phase A (approved, iteration 7):**

- Architecture: K=1, univariate (self-excitation only), beta_fixed=0.1 (half-life 6.93s), rho=0.99
- 4 fitted params: alpha_self_buy, alpha_self_sell, mu_buy, mu_sell
- Cross-excitation dropped: collapsed to 1e-8 across all 2,162 events in iter 6 (Lee-Ready noise at 7s timescale)
- Beta fixed at regime timescale: MLE-optimal beta ~1352 made E(t) degenerate for regime detection
- Rho inverted from iter 5: rho=0.99 best (LL=-1,085) vs rho=0.9999 worst (LL=-8,666). Slow beta means stale R — lower rho discards faster.
- 50-event calibration: n_base median 0.154, 0% alpha saturation, median refit 27ms
- Config: config/hawkes_params.json (iteration 7)

**Phase B (approved):**

- Modules built: core/ofi/trade_ofi.py (two-step classifier, OFI_gate, OFI_norm), core/ofi/quote_ofi.py (microprice, QI, persistence filter)
- Calibration: 2160/2162 events processed, 2 skipped (no quotes), 0 errors, 0 sanity flags
- Q_bar by tier: tight median=242 p95=742, medium median=285 p95=867, wide median=193 p95=529
- Ambiguity rate: pre_market median=9.4%, regular_hours median=9.5% (no structural difference)
- Step 2 activation: median 7.7% (well under 30% warning threshold)
- Per-60s-window amb rate p85: 18% pre_market, 18.2% regular_hours -- veto_rate_pct clamped to 50% (minimum)
- Configs written: config/lee_ready_thresholds.json, config/q_bar_tiers.json
- 6 visual deliverables in results/phase_b/
- Blocking: Step 2 threshold calibration requires manual labeling of 50+ midpoint prints (deferred)
- Windows atomic rename: Path.rename() fails on Windows when target exists. Use os.replace() instead.

**Phase C (approved):** Gate 3 reformulated as burst magnitude gate (|dm5| > K*spread), K=0.25 all tiers, V_min=0. OFI->delta_mid R^2 < 0.001 — OFI demoted to direction confirmation. See docs/Phase C Results.md.

**Phase D (approved):** Vol accel module built, 22/22 tests. EXIT 3 degenerate (beta=1352 sub-ms kernel; E(t)~1.0 between every trade). See docs/Phase D Results.md.

## Open Questions for Owner

- **Phase K escalation (K4a):** Mean cost-adj return at t+10s is negative. Owner direction needed before proceeding further on K-series or Phase L.
- Step 2 classifier calibration: deferred per owner decision (Phase B).
- Phase C K=0.25: gate is very permissive (~60-77% pass) — accepted as-is.

## Discovered Facts

**mom_db catalog has grown since Phase 0.5 (2026-04-15):** holdout_boundary.json records 2,162 training events but list_events(min_mom=50.0) now returns 3,981 pre-val-boundary events. Full counts: 3,981 train / 1,228 val / 1,186 test. Owner approved using all 3,981 for Phase L3. All downstream phases (val/test split evaluation) should use the boundary dates, not the original event counts.

**Python environment:** Default Python is 3.14 but duckdb/scipy/numba only in project venv. Always use:
`../.venv/Scripts/python.exe` (from hawkes-ofi-impact/) or `-m` module invocations from that directory.
Absolute path: `D:\Trading Research\.venv\Scripts\python.exe`

**Numba caching:** After modifying Numba-compiled functions, clear `__pycache__` directories to force recompilation. Stale caches can cause subtle bugs where old compiled code runs instead of new code.

**Hawkes MLE identifiability:** The bivariate Hawkes MLE has a degenerate solution at mu->0, n_base->1 (pure branching). The mu lower bound max(lambda_ref * 0.05, 0.1) and two-layer branching-ratio penalty are both necessary to avoid it.

**Beta scale decision history (2026-03-17 to 2026-03-25):** MLE-optimal beta ~1352 (1/median_dt scale). This was correct for next-arrival prediction but made E(t) degenerate. Iter 6 fixed beta=0.1 (regime timescale). Iter 7 confirmed univariate + rho=0.99 at this timescale. Alpha bounds now 0.09 (= 0.9 * beta_fixed).

**Windows encoding:** Greek characters (rho, beta, mu, alpha, lambda) in log output cause cp1252 encoding errors on Windows. Use ASCII equivalents in logging/print statements.

**External Hawkes libraries on Windows:** tick, hawkeslib, and pyhawkes all fail to build or use incompatible kernel models. pyhawkes uses logistic-normal impulse response, not exponential decay — cannot directly cross-validate LL values. Use hand-computed analytical tests and O(N^2) brute-force for LL validation instead.

## Bugs Fixed

**Look-ahead bias in R2 retracement analysis (2026-03-22):** Initial R2 implementation computed retracement as price / global session max. This uses future information -- the session max is not known at time t. Owner caught this. Fixed to use causal running peak: max(price[0:t]) at each time step. The corrected results showed significantly different (and more realistic) retracement behavior.

**Self-inclusion in log-sum (2026-03-16):** The Hawkes LL computed intensity AFTER adding the current event to R, including the event's own self-excitation in log(lambda). The correct Hawkes conditional intensity uses the left-limit lambda(t_i^-) which excludes event i. This overestimated log(lambda) by alpha_self at every event, biasing the MLE toward large alpha, fast kernels, and suppressed mu. Fixed by swapping: compute intensity BEFORE adding event to R in all 6 affected functions. Validated with 3 analytical test cases matching hand-computed values to 1e-6, plus 8 O(N^2) brute-force cross-validation tests matching to 1e-10.

**Adaptive-beta in MLE causing degenerate equilibrium (2026-03-16):** Adaptive beta during MLE creates circular optimization where fastest kernel exploits low compensator cost. Fixed by Option A (fixed beta in MLE).

**Compensator two-pass divergence (2026-03-15):** The original hawkes_log_likelihood() used separate loops for log-sum and compensator, each maintaining independent EKF states. Fixed by merging into a single-pass loop.

**Stale lam_hat in forgetting.py (2026-03-15):** _weighted_log_likelihood() updated ekf_x but never set lam_hat = exp(ekf_x). Fixed in the single-pass rewrite.

**ET hour conversion sign error (2026-03-19):** `_timestamp_to_et_hour()` originally added et_offset instead of subtracting it. Since `_et_offset_ns` returns the ET-to-UTC offset (UTC = ET + offset), converting UTC back to ET requires subtraction (ET = UTC - offset). The wrong sign caused all events to classify as post_market instead of pre_market. Fixed in phase_b_ofi.py.

**Windows atomic file rename (2026-03-19):** Python's Path.rename() fails on Windows when the target file already exists (FileExistsError). Use os.replace() instead, which atomically overwrites on all platforms.
