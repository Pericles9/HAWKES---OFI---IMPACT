# CLAUDE.md — hawkes-ofi-impact

## What This Is

Algorithmic trading strategy for extended-hours momentum stocks. Single entry, defined exits, no pyramiding.

Before doing anything else, read the source documents below. They are the authoritative specs — not this file. Also read `MEMORY.md` at session start — it contains discoveries and state from prior sessions that are not in the spec docs.

---

## Non-Negotiable Standards

These apply to every task, every phase, every session. There are no exceptions.

**Implement everything as specified.** The strategy documents define exact mathematical formulations, guard conditions, fallback behaviors, and calibration procedures. All of it gets built. If a spec says "compute the 2×2 spectral radius," compute the 2×2 spectral radius — do not approximate with average row sum because it's simpler. If a spec says "require ≥50 trades before using OFI_norm and fall back to per-tier median from the training catalog," build the fallback. Partial implementations that skip edge cases are not acceptable.

**Do not take shortcuts for simplicity.** The complexity in the spec exists because simpler approaches were considered and rejected. The design decisions log in `docs/Scanner-Hawkes-OFI Impact.md` documents why. If something feels overengineered, read the rationale before simplifying it.

**Test as you go.** Every module gets tested before the next one is built. Do not write a full calibration pipeline and then test it end-to-end. Test each function as it is written: unit tests for mathematical correctness, integration tests against known outputs where they exist, and smoke tests against real data before declaring a module complete. If a test reveals a problem, fix it before moving on.

**Checkpoint all long-running work.** Any calibration script that runs longer than a few minutes must write checkpoints as it goes — keyed by event or symbol index so a failed run can resume without restarting. Phase A took 13.7 hours. Losing that to an unhandled exception at hour 11 is unacceptable. No long-running script ships without checkpointing.

**Stop on blocking conditions.** When the spec defines a blocking condition (e.g., fewer than 300 PASS events after Phase F0, fewer than 75 triple-AND fires in Phase 0), stop and report the result clearly. Do not work around it, substitute a proxy, or proceed hoping it resolves downstream. Blocking conditions exist because proceeding on bad inputs produces misleading results, not just suboptimal ones.

**Raise problems immediately.** If the spec is ambiguous, contradictory, or appears to have an error — stop and flag it before writing any code. If something unexpected happens mid-session (a data anomaly, a result that looks wrong, a spec ambiguity that blocks further implementation) — surface it immediately. Do not hold it until the phase completion summary. Document the issue, the options, and a recommended resolution.

**Do not modify the test split.** `config/holdout_boundary.json` is locked after Phase 0.5. No calibration code touches test-split data. Every calibration script must assert this at startup.

**Commit before and after.** Commit the working state before starting any long calibration run. Commit again after a phase completes, including all results files and any config outputs. If config files will be overwritten during a revision, they must be committed first — that is the backup. Do not rely on manual copying as the only safeguard.

---

## Phase Completion

**A phase is not done until explicitly approved by the project owner.**

When you believe a phase is complete, stop and present a summary covering:

- What was built or run
- Key results and whether they are within expected ranges (see sanity checks below)
- All visual deliverables produced (listed per phase in `docs/Scanner-Hawkes-OFI Impact.md`)
- Any open issues, anomalies, or results that look surprising
- The output files written and their locations

Then wait. Do not proceed to the next phase, do not begin cleanup work, do not start any follow-on tasks. Approval must be explicit before the phase is considered closed.

If blocking conditions were hit during the phase, report those clearly rather than presenting a phase completion summary. The decision to investigate, revise, or stop belongs to the project owner.

---

## Current Project State

Update this section at the end of each approved phase.

| Phase | Status | Notes |
|-------|--------|-------|
| Phase 0 — Gate pass rate analysis | Complete | |
| Phase 0.5 — Train/val/test split | Complete | |
| Phase F0 — Filter validation | Not started | |
| Phase A — Hawkes engine | **Complete (Approved)** | Iter 7: K=1 univariate, beta_fixed=0.1, rho=0.99; 4 params (2 self-alphas + 2 mus); n_base median 0.154 |
| Phase B — OFI features | **Complete (Approved)** | 2160/2162 events; Q_bar: tight=242, medium=285, wide=193; amb rate median 9.4%; Step 2 activation 7.7% |
| Phase C — Price impact bridge | **Complete (Approved)** | Gate 3 reformulated: burst magnitude + activity. K=0.25, V_min=0. OFI demoted to direction confirmation. |
| Phase D — Volume acceleration | **Complete (Approved)** | Module built+tested. EXIT 3 degenerate: E(t) condition is no-op with K=1 beta=1352. |
| Phase R — EPG Research | **Complete (Approved)** | 3911 events. k=5, tau=300s, p=0.65. First fail median 1001s. R3 escalation: pooled corr 0.0117. |
| Phase I — EPG Implementation | **Complete (Approved)** | EventAnchor + ParticipationGate built and tested (18/18 tests). Config saved. |
| EPG Retroactive Audit | **Complete (Approved)** | 29.7% EPG pass rate at burst. PnL 60s: 49%→60.1% positive. OFI_norm median 0→0.80. |
| Phase E — Backtest runner | **Complete (Approved)** | Full val (EXIT_5 enabled): PF=1.7291, 161,193 trades, 1,088 events. WF 5th pct min=1.503. |
| Phase F — MFE/MAE Excursion | **Complete (Approved)** | Stop width is dead end; entry quality is the lever. 51.6% EXIT_1 immediately adverse. |
| Phase F v2 — Feature Correlation | **Invalidated** | n_base constant (0.145) — runner computed from config, not refitted params. Superseded by v2.1. |
| Runner Audit | **Complete (Approved)** | n_base bug found and fixed. Refitting was executing; only n_base capture was wrong. |
| Phase F v2.1 — Feature Correlation | **Superseded** | n_base varies [0,1.8], rho=+0.063 vs pnl_pct. Superseded by v2.2 (EPG lambda_ref fix). |
| Phase F v2.2 — Clean Baseline | **Complete (Approved)** | EPG lambda_ref fix: now mu_buy+mu_sell per event (not global constant). PF=1.5313, 14,898 trades. |
| Phase G — Feature Analysis + Sizer | **Complete (Approved)** | G1: RTH escalation (72% trade drop). G2: 7 features added. G3: sell_ratio rho=-0.072. G4: PositionSizer 9/9 tests. |
| Phase H — Dynamic Stop + Full Val | **Complete (Approved)** | H1: gamma=1.5, min_stop_pct=0.003. H3 escalation (PF -1.2%, pre-existing). H4: PF=1.5297, 160,710 trades. |
| Phase J — Runner Improvements | **Complete (Approved)** | J1: EXIT_2 floor→5s. J2: sell_ratio gate 0.525. J3: post-entry OFI empirical (9.6pp separation). J4: EXIT_5 threshold=0.30, PF→1.7291. |
| Phase K — Entry Edge Validation | **Escalation (K4a)** | Mean cost-adj return t+10s = -0.000389 ≤ 0. Median positive (+0.000823). Awaiting owner direction. |
| Phase K2 — Entry Inflection Analysis | **Pending approval** | arrival_delta: mean +0.25 vs -0.08 baseline. ofi_delta rho=+0.128 (p=2.1e-5). rv_ratio entries 3.1 vs baseline 366.5. |
| Phase L — Momentum Exhaustion & Burstiness | **Pending approval** | 1,088 events, 44.1s. ofi_autocorr rho=+0.129 (p=5.6e-05, ***). sell_ratio_cv rho=-0.079 (p=0.010, **). 4 ns features. 15 charts. |
| Phase L v2 — Mid-Structure OFI Autocorrelation | **Pending approval** | 1,088 events, ~2 min. ofi_autocorr_5s rho=+0.315 (p=1.9e-26, p<0.001). ofi_autocorr_10s rho=+0.201 (p=2.0e-11, p<0.001). 2.4x improvement over tick-level. Median 10 PASS windows, 3732s. |
| Phase L3 — Entry Gate Stack Research | **Pending approval** | L3-F1: 3,179,112 samples, 3,683 events. L3-F2: CV rho=0.3307±0.005. hawkes_ll_50 rank 1 (25.7%), hawkes_ll_100 rank 2 (20.4%), E_margin rank 3 (15.5%). All 7 escalation checks PASS. |
| Phase M — Burst Trajectory Research | **Complete (Approved)** | 3,971 events, 31,739 bursts, 2.69M LVN entries. Layer 1 top features: prior_burst_mfe_mean rho=+0.531, prior_burst_success_rate +0.493, epg_flip_count +0.223. Layer 3: LVN clearance rho=+0.105. profile_shape_encoded ns (p=0.80, dropped). Mature bursts (77%) have 2.5x mean MFE vs immature. |
| Phase N — Oracle Burst Labeler (sandbox) | **Flagged for revisit** | Package + notebook built; T8 single-event run on ACON 2024-01-26 produced 88 post-dedup bursts. Flaw: loaders return full 7-day parquet window, so global z-scores normalize against a 7-day distribution rather than event-day. Heavy-tailed distribution makes z_thresh=1.5 too loose. Labels not usable until loaders are scoped to event-day session. See `docs/Phase N Results.md`. |
| Phase S — Screening-Only Baseline | **Pending approval** | 100-event val seed=42 (81 traded after 19 drop-outs). PF=1.2709, n_trades=345, win=43.48%, mean_pnl=+0.38%, mean_hold=312s. Pre-market PF=1.73 (n=91) > regular PF=1.16 (n=253). Gap gate blocked 64.5% of 971 PASS edges. 100% exits via `epg_window_close`. Escalation #1 triggered (8 of 100 missing_prev_close > 5%); owner approved continuation. Closest available baseline (full-val Phase J) PF=1.7291. See `Phase_S_Results.md`. |
| Phase T — Halt Proximity + EXIT_D Tuning | **Pending approval** | Part A: `LuldProximityExit` module built, 9/9 tests pass. Part B: EXIT_D CLI sweep (theta×tau_min grid), 20-combo run on ANGH 2023-11-21. Top combo: theta=0.75, tau_min=8s, sum_delta=+17.9%, 5/17 fired, 0 worsened. Disk-cached replay (114s cold, 0.02s hit). Integration gate: awaiting owner approval before wiring into runner. See `Phase_T_Results.md`. |
| Phase U — EXIT_D + LULD Integration Backtest | **Pending approval** | 100-event val seed=42 (81 events with trades). PF=1.0962, n_trades=385, win=43.12%, mean_pnl=+0.133%. EXIT_D: 113 fires PF=1.79. LULD: 16 fires PF≈0 mean=-5.97%. EPG: 256 trades PF=0.79. Gap gate: 40 queued entries. Pre-market PF regressed 1.73→0.90. Regular hours stable 1.16. T10 best combo: theta=0.65 tau=4s PF=1.3848 (exceeds Phase S baseline). Open questions: LULD threshold, EXIT_D pre-market gate, queued entry quality, T10 re-run at theta=0.65. See `Phase_U_Results.md`. |

**What's next:** Phase U approval + owner decisions on 4 open questions (LULD threshold, EXIT_D pre-market gate, queued entry filter, T10 theta=0.65 re-run); Phase K2, Phase L, Phase L v2, Phase L3, Phase S and Phase T approval; owner decision on K4a escalation; Phase M findings integration; Phase N revisit (loader scoping fix).

---

## Sanity Checks on Key Outputs

If a result falls outside these bounds, treat it as a potential error and investigate before proceeding. Include borderline results in the phase completion summary and flag them for review — do not decide unilaterally that they are acceptable.

| Output | Expected range | Red flag |
|--------|---------------|----------|
| Branching ratio n_base | 0.5 – 2.0 for typical momentum events | > 5.0 almost certainly indicates parameter saturation or a math error |
| Alpha parameters | Should not all hit bounds | All values at the upper bound means the optimizer is constrained, not converged |
| Snyder MAE vs. rolling rate | Low double digits for momentum events | > 1,000 indicates divergence (this is what EKF produced) |
| perm_frac per tier | 0.1 – 0.8 typical | < 0 or > 1.0 means the OLS regression is fitting noise |
| OFI_norm at gate fires | Should vary meaningfully across events | Near-constant values suggest normalization is broken |
| Setup filter Q̃(t) | 0 – 1.0 by construction | Negative values or values > 1.0 indicate a computation error |
| Phase C R² per tier | > 0.10 minimum to be useful | < 0.05 means the OFI→Δmid relationship is not present in this data |
| Profit Factor (test split) | Success threshold is > 1.3 | < 1.0 means the strategy lost money on clean test data |
| Mean slippage / gross PnL | Success threshold is < 30% | > 60% means transaction costs are dominating |
| Walk-forward window PF | Median > 1.1 | High variance across windows indicates regime sensitivity |

---

## Self-Memory — MEMORY.md

Claude maintains a file called `MEMORY.md` in the project root. This file is written by Claude and read at the start of every session. It captures things that are not in the spec documents: data quirks discovered, bugs hit and fixed, parameter ranges observed in practice, mid-session decisions, and anything else that would be useful context in a future session.

**Read `MEMORY.md` at the start of every session**, before doing anything else. It may contain information that changes how you approach the current work.

**Write to `MEMORY.md` at natural breakpoints:**
- After fixing a non-trivial bug — record what the bug was, what caused it, and how it was fixed
- After a surprising calibration result — record the observed values and what was investigated
- After a mid-session decision that isn't captured in the phase results file
- Before ending a session if work is in progress — record exactly where things were left off and what the next step is
- After discovering a data quality issue — record the field, the symptom, and what was done about it

**What belongs in `MEMORY.md`:**
- Discovered facts about the data (e.g., "dollar volume is null for ~3% of pre-market bars in 2021–2022 — use v_t × vwap_t fallback")
- Bugs that were subtle and could recur (e.g., "Numba won't compile np.clip with keyword args — use positional only")
- Parameter ranges observed in practice that differ from spec expectations
- Calibration runs in progress — checkpoint file location, last completed event index, estimated time remaining
- Anything that took significant time to figure out

**What does not belong in `MEMORY.md`:**
- Spec content that already lives in the source documents
- Phase results — those go in the phase results files
- Decisions that require project owner approval — surface those, don't just record them

**Size limit:** Keep `MEMORY.md` under 200 lines. When it approaches the limit, prune entries that are no longer relevant — completed phases, resolved bugs, stale in-progress notes. Pruned content that belongs in a permanent record should be moved to the appropriate phase results file before deletion.

---

## Logging Standard

Every calibration script must write structured logs. Logs go to `logs/{phase_name}_{YYYYMMDD_HHMMSS}.log`. Do not print only to stdout — stdout from multi-process runs is interleaved and unreliable for debugging.

Each log entry includes: timestamp, phase, worker ID (for parallel runs), symbol or event index being processed, and the metric or action being recorded. Errors include the full exception traceback plus the state at the time of failure (symbol, event index, parameter values).

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)s | worker=%(process)d | %(message)s',
    handlers=[
        logging.FileHandler(f'logs/{phase_name}_{timestamp}.log'),
        logging.StreamHandler()   # also print to stdout
    ]
)
```

At minimum, log: start of each symbol/event batch, completion of each symbol/event batch with key metric values, any result that falls outside the sanity check bounds above, and all errors. For phases with checkpointing, log each checkpoint write with the index and elapsed time.

---

## File Naming Conventions

Consistent naming prevents the results and config directories from becoming unnavigable.

**Config backups (before revision overwrites):**
```
config/{filename}_phase_{X}_iter{N}.json
# e.g. config/hawkes_params_phase_a_iter1.json
```

**Checkpoint files:**
```
checkpoints/{phase_name}_checkpoint_{index}.pkl
# e.g. checkpoints/phase_a_checkpoint_event_1842.pkl
```

**Results files per phase:**
```
results/phase_{X}/          # directory per phase
  {phase_name}_summary.json
  {phase_name}_full_results.json
  {specific_comparison}.json
  {chart_name}.png
```

**Phase results documents (iteration-numbered):**
```
docs/Phase A Results.md     # original — never renamed
# New iterations appended as sections within the same file:
## Phase A — Iteration 2 — 2026-03-XX
```

**Log files:**
```
logs/{phase_name}_{YYYYMMDD_HHMMSS}.log
# e.g. logs/phase_a_hawkes_20260315_143022.log
```

Do not create files with names like `temp_`, `test_`, `old_`, or `backup_` in the project root. Scratch work goes in a `scratch/` directory that is gitignored.

---

## Phase Revision and Re-Runs

Phases are not one-and-done. Phase A is already going into a second iteration due to alpha parameter saturation and the shift from EKF to Snyder. Expect this pattern to repeat.

**When a phase needs to be revised:**

A phase revision is warranted when: calibration results reveal a mathematical error in the spec, a module produces outputs outside the sanity check bounds, a downstream phase reveals that an upstream assumption was wrong, or a known issue from a prior run is being addressed.

**How to handle a revision:**

1. Document what is wrong and why in the relevant phase results file before changing anything. Be specific — record the observed values, what they imply, and why that's a problem.
2. Commit the current state before making any changes.
3. Back up any config files that will be overwritten using the naming convention above.
4. Update the spec documents if the fix requires a spec change. Add a design decisions log entry.
5. Update `docs/Project_Directory.md` if module interfaces change.
6. Re-run the phase. Append a new dated section to the results file — do not overwrite original results.
7. Present a completion summary and wait for approval before treating the revision as closed.
8. Re-run any downstream phases that depend on the revised outputs.

**Downstream invalidation rules:**

| Phase revised | Downstream phases that must re-run |
|---------------|-------------------------------------|
| Phase 0 (gate rates) | Everything — re-evaluate whether AND gate or scoring gate applies |
| Phase 0.5 (split) | Everything — split boundary changed |
| Phase F0 (filter validation) | Phase 0 re-run; all calibration phases that use the filtered catalog |
| Phase A (Hawkes) | Phase B, C, D, E |
| Phase B (OFI) | Phase C, D, E |
| Phase C (impact) | Phase D, E |
| Phase D (vol accel) | Phase E |

When in doubt, re-run more than you think is necessary. Stale calibration outputs are harder to debug than a slow re-run.

---

## Source Documents

### `docs/Scanner-Hawkes-OFI Impact.md`
**The strategy thesis.** Owns the full mathematical specification, gate logic, exit logic, calibration phase sequence, success criteria, and design decisions log.

Read this first. When there is any ambiguity about how a signal is computed, what a gate condition requires, or why an architectural choice was made — the answer is here. The design decisions log at the bottom is especially important; it explains why the non-obvious choices were made.

**How to maintain it:** Update the implementation tasks checklist as phases complete. Add new entries to the design decisions log when a significant architectural choice is made or reversed. Update the results section as Phase E completes. Do not edit the mathematical specification unless a proven error is found — document the error and the fix in the design decisions log before changing the spec.

---

### `docs/Tradeable Setup Filter.md`
**The universe filter spec.** Owns the full mathematical specification for the four-signal composite filter (range, volume, thinness, body conviction), the qualification conditions, the Phase F0 validation process, and the calibration log.

This document also explains the conceptual distinction between a genuine momentum event and a repricing event — read the "Core Intuition" section before touching any filter code.

**How to maintain it:** Update the calibration log table as Phase F0 runs. If a signal parameter (floor multiplier, composite threshold) is adjusted during Phase F0 threshold validation, update the spec here and document the reason. The calibration log row should be filled in after each full validation run.

---

### `docs/HPC_Data_Processing.md`
**The implementation guide.** Owns all performance-critical implementation patterns: Numba JIT setup, DuckDB configuration, memory layout, struct-of-arrays conventions, GPU calibration patterns, live streaming thread architecture, and the phase-by-phase processing summary table.

Read this before writing any code that touches the hot path, any DuckDB query, or any calibration script. The "Rules That Prevent Common Mistakes" section at the bottom is worth reading every time.

**How to maintain it:** If hardware changes (GPU upgrade, more RAM), update Section 1. If a new processing pattern is introduced that other phases should reuse, add it to the appropriate section. Do not add strategy logic here — this document is implementation patterns only.

---

### `docs/Schema.md`
**The data dictionary.** Owns the full schema for every table in mom_db: column names, data types, units, size characteristics, and format details for both `trades.parquet` and `quotes.parquet`. Also documents partition structure, row group sizes, and any known quirks in the raw data.

Read this before writing any DuckDB query or any loader. If a column name, type, or unit is unclear, the answer is here — do not guess.

**How to maintain it:** If new columns are added to the catalog, document them here immediately with type, units, and how they are computed. If data quality issues are discovered for specific fields (e.g., intermittent nulls, price precision differences across sessions), add a note under the relevant column. This file should always reflect the actual state of the data, not an idealized version of it.

---

### `docs/Data Schema.md`
**Companion data dictionary file.** Tracks the same mom_db schema and provenance context as `docs/Schema.md`. Keep both files synchronized if either one is edited.

---

### `docs/Phase A Results.md`
**The Phase A calibration record.** Owns the kernel count comparison results, EKF vs. Snyder benchmark results, the modules-built inventory, key decisions made, known open issues, and output file locations.

**How to maintain it:** This document is a record, not a living spec. Do not edit past results. When open issues are resolved in a later iteration, add a resolution note under the issue with the date and what was done. When a phase is re-run, append a new dated section rather than overwriting the original.

As subsequent phases produce results, create analogous `Phase_B_Results.md`, `Phase_C_Results.md`, etc. following the same structure.

---

### `docs/Project_Directory.md`
**The module map.** Owns the full directory tree, the required interface for every module (methods, return types, dependencies), the module dependency graph, config file schemas, and the build order.

Read this before creating any new file. If a module's interface needs to change, update it here first — then change the code.

**How to maintain it:** Keep the directory tree current as files are created. Update module status from "NEEDS TO BE BUILT" to "BUILT (Phase X)" as work completes. If a module's required interface changes, update the spec here and note what changed and why. Keep the dependency graph accurate — it is the ground truth for what imports what.

---

### `MEMORY.md`
**Claude's working memory.** Written and maintained by Claude across sessions. Contains discovered facts, bugs fixed, in-progress state, and anything worth remembering that isn't captured in the spec documents.

Read at session start. Written at natural breakpoints throughout the session. See the Self-Memory section above for full rules.

---

## Backtest Runner Standards

ONLINE REFITTING IS MANDATORY -- NOT OPTIONAL

The backtest runner MUST execute online Hawkes parameter refitting during every replay run. This is not an optimization -- it is a required component of the architecture.

Before submitting any backtest result or analysis:
1. Verify that swap_params() is called during the run (not just defined)
2. Verify that n_base varies across trades within an event
3. Verify that lambda_ref is computed per event from T-3 to T-1 days

A constant n_base value across all trades (e.g. 0.145 everywhere) is definitive proof the runner is broken. Any analysis produced from such a run is invalid and must be discarded and re-run.

Shortcuts that load median params from config/ and skip refitting are NEVER acceptable, even for quick tests or exploratory runs.

EPG LAMBDA_REF SOURCE -- FITTED MU ONLY

EventAnchor.set_lambda_ref() must be called after cold-start MLE fit with:
    lambda_ref_epg = mu_buy + mu_sell   <- pure background rate

This is the ONLY correct source. Do NOT pass:

- (mu_buy + mu_sell) / (1 - n_base)  -- equilibrium: amplifies for high-n_base events
- Empirical T-3..T-1 trades/sec       -- different scale, inflated by burst days
- Global config constant              -- not per-event

The empirical lambda_ref from compute_lambda_ref_per_event() belongs in
fit_hawkes_forgetting() for MLE fitting only. It must never reach EventAnchor.

---

## What to Do When Starting a New Session

1. Read `MEMORY.md` — in-progress state, discovered data quirks, recent bugs.
2. Read `docs/Project_Directory.md` — what's built and what's next.
3. Check the current project state table in this file.
4. Read the relevant phase spec in `docs/Scanner-Hawkes-OFI Impact.md` for the work at hand.
5. Check all existing phase results files for open issues that may affect the current phase.
6. Read `docs/Schema.md` (and keep `docs/Data Schema.md` aligned) before touching any data query.
7. Check `docs/HPC_Data_Processing.md` for implementation patterns relevant to what you're building.

---

## Document Hierarchy

If two documents conflict, the resolution order is:

1. `docs/Scanner-Hawkes-OFI Impact.md` — strategy logic and math
2. `docs/Tradeable Setup Filter.md` — filter logic and math
3. `docs/Project_Directory.md` — module interfaces and structure
4. `docs/Schema.md` and `docs/Data Schema.md` — data structure and field definitions
5. `docs/HPC_Data_Processing.md` — implementation patterns
6. Phase results files — recorded outcomes, not prescriptions
7. `MEMORY.md` — working memory; useful context, not authoritative spec

This file (`CLAUDE.md`) is the lowest authority among the instruction documents. It points to the documents above. It does not override them.
