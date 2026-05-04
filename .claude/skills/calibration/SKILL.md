---
name: calibration
description: Patterns every calibration script must follow — checkpointing, logging, multiprocessing, test split protection, and config backup. Load when writing or modifying any file in calibration/.
globs: ["calibration/**/*.py"]
---

# Calibration Skill — hawkes-ofi-impact

Every calibration script in this project follows the same structural requirements. Phase A took 13.7 hours to run. A failure at hour 11 with no checkpointing means restarting from zero. A missing test split assertion means potentially contaminating the evaluation. These patterns are not optional.

---

## Script Structure — Required Order

Every calibration script must follow this structure:

```python
#!/usr/bin/env python3
"""
Phase X — [Description]
Writes to: config/[output_file].json
Reads from: training and validation splits only
"""

import logging
import json
import pickle
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Pool

import numpy as np

# --- 1. Logging setup (before anything else) ---
# (see Logging section below)

# --- 2. Constants ---
PHASE_NAME = "phase_x_description"
CHECKPOINT_DIR = Path("checkpoints")
CONFIG_DIR = Path("config")
RESULTS_DIR = Path(f"results/{PHASE_NAME}")
LOG_DIR = Path("logs")

# --- 3. Test split assertion (blocking) ---
# (see Test Split section below)

# --- 4. Config backup (before any writes) ---
# (see Config Backup section below)

# --- 5. Load existing checkpoint if resuming ---
# (see Checkpointing section below)

# --- 6. Main calibration work ---

# --- 7. Write results and config ---
```

---

## Test Split Assertion — First Thing, Every Script

This runs before any data is loaded, before any computation begins. It must raise an error if violated — not log a warning.

```python
import json
from pathlib import Path

def assert_test_split_not_touched(event_dates: list[str]) -> None:
    """
    Assert that none of the events being processed fall in the test split.
    Raises ValueError if any event date is at or after the holdout boundary.
    """
    holdout_path = Path("config/holdout_boundary.json")
    if not holdout_path.exists():
        raise FileNotFoundError(
            "config/holdout_boundary.json not found. "
            "Run Phase 0.5 before any calibration phase."
        )

    with open(holdout_path) as f:
        boundary = json.load(f)

    boundary_date = boundary["boundary_date"]

    violations = [d for d in event_dates if d >= boundary_date]
    if violations:
        raise ValueError(
            f"TEST SPLIT VIOLATION: {len(violations)} events at or after "
            f"holdout boundary {boundary_date}. "
            f"First violation: {violations[0]}. "
            f"This calibration script must not touch test-split data."
        )

# Call this before loading any data:
event_dates = load_event_dates(split="train+val")   # however you load the catalog
assert_test_split_not_touched(event_dates)
```

---

## Logging Setup — Structured, Dual Output

Set up logging before any other code runs. Logs go to `logs/{phase_name}_{timestamp}.log` and also to stdout. Multi-process runs interleave stdout — the log file is the reliable record.

```python
import logging
import time
from pathlib import Path

def setup_logging(phase_name: str) -> logging.Logger:
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{phase_name}_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | pid=%(process)d | %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )

    logger = logging.getLogger(phase_name)
    logger.info(f"Logging to {log_path}")
    return logger

logger = setup_logging(PHASE_NAME)
```

**What to log at minimum:**

```python
# Start of each work unit:
logger.info(f"Starting event {event_idx}/{total_events} | ticker={ticker} | date={date}")

# Completion of each work unit with key metrics:
logger.info(
    f"Completed event {event_idx} | ticker={ticker} | "
    f"n_base={n_base:.4f} | log_lik={ll:.2f} | elapsed={elapsed:.1f}s"
)

# Any result outside sanity check bounds:
logger.warning(
    f"SANITY CHECK: n_base={n_base:.4f} exceeds 5.0 for {ticker} on {date}. "
    f"alpha bounds may be saturated."
)

# Checkpoint writes:
logger.info(f"Checkpoint written at event {event_idx} → {checkpoint_path}")

# Errors (with full context):
logger.error(
    f"Failed on event {event_idx} | ticker={ticker} | "
    f"params={params} | error={e}",
    exc_info=True   # includes full traceback
)
```

---

## Checkpointing — Required for Any Script Running >5 Minutes

Structure: write a checkpoint after every N events (N=50 is a reasonable default). The checkpoint is a dict of all state needed to resume. Load it at startup if it exists.

```python
import pickle
from pathlib import Path

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_INTERVAL = 50   # write every 50 events

def checkpoint_path(phase_name: str, event_idx: int) -> Path:
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    return CHECKPOINT_DIR / f"{phase_name}_checkpoint_{event_idx}.pkl"

def save_checkpoint(phase_name: str, event_idx: int, state: dict) -> None:
    path = checkpoint_path(phase_name, event_idx)
    with open(path, 'wb') as f:
        pickle.dump(state, f)
    logger.info(f"Checkpoint written at event {event_idx} → {path}")

def load_latest_checkpoint(phase_name: str) -> tuple[int, dict] | None:
    """
    Find the most recent checkpoint for this phase.
    Returns (resume_event_idx, state) or None if no checkpoint exists.
    """
    checkpoints = sorted(CHECKPOINT_DIR.glob(f"{phase_name}_checkpoint_*.pkl"))
    if not checkpoints:
        return None

    latest = checkpoints[-1]
    event_idx = int(latest.stem.split('_')[-1])

    with open(latest, 'rb') as f:
        state = pickle.load(f)

    logger.info(f"Resuming from checkpoint: event {event_idx} ({latest})")
    return event_idx, state
```

**Resume pattern at script startup:**

```python
# At the top of the main calibration loop:
resume_state = load_latest_checkpoint(PHASE_NAME)
if resume_state is not None:
    start_idx, state = resume_state
    results = state['results']          # partially completed results
    logger.info(f"Resuming from event {start_idx}")
else:
    start_idx = 0
    results = {}

# In the loop:
for i, event in enumerate(events[start_idx:], start=start_idx):
    # ... do work ...
    results[event.id] = result

    if i % CHECKPOINT_INTERVAL == 0:
        save_checkpoint(PHASE_NAME, i, {'results': results})
```

**After a successful full run, delete checkpoints to avoid stale state on the next run:**

```python
def cleanup_checkpoints(phase_name: str) -> None:
    for path in CHECKPOINT_DIR.glob(f"{phase_name}_checkpoint_*.pkl"):
        path.unlink()
    logger.info(f"Checkpoints cleaned up for {phase_name}")

# Call at end of successful run:
cleanup_checkpoints(PHASE_NAME)
```

---

## Config Backup Before Overwrite

Before any calibration script writes to `config/`, back up the existing file if it exists. This is the only reliable backup — do not rely on git alone.

```python
import shutil
from pathlib import Path

def backup_config(config_filename: str, phase_name: str, iteration: int = 1) -> None:
    """
    Back up an existing config file before overwriting.
    e.g. config/hawkes_params.json → config/hawkes_params_phase_a_iter1.json
    """
    src = Path("config") / config_filename
    if not src.exists():
        return   # nothing to back up

    stem = src.stem   # e.g. "hawkes_params"
    backup_name = f"{stem}_{phase_name}_iter{iteration}.json"
    dst = src.parent / backup_name

    shutil.copy2(src, dst)
    logger.info(f"Config backed up: {src} → {dst}")

# Call before writing new config:
backup_config("hawkes_params.json", "phase_a", iteration=2)
with open("config/hawkes_params.json", 'w') as f:
    json.dump(new_params, f, indent=2)
```

---

## Multiprocessing — ProcessPoolExecutor with Error Isolation

Use `ProcessPoolExecutor` for parallel calibration across symbols or events. Do not use `multiprocessing.Pool.map()` for long-running work — if one worker raises an exception, `map()` raises immediately and you lose results from all other workers. Use `as_completed()` instead so each result is collected as it finishes.

```python
from concurrent.futures import ProcessPoolExecutor, as_completed

def calibrate_single_event(event: dict) -> dict:
    """Worker function — runs in a separate process."""
    try:
        # Each worker opens its own DuckDB connection:
        con = get_connection()
        # ... do calibration work ...
        return {
            'event_id': event['id'],
            'status': 'success',
            'params': fitted_params,
            'log_likelihood': ll,
        }
    except Exception as e:
        # Never let a worker crash silently — return structured error:
        return {
            'event_id': event['id'],
            'status': 'error',
            'error': str(e),
            'traceback': traceback.format_exc(),
        }

# Main process:
MAX_WORKERS = 10   # leave 2 CPUs for DuckDB internal threads and OS

with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = {
        executor.submit(calibrate_single_event, event): event
        for event in events[start_idx:]
    }

    for future in as_completed(futures):
        event = futures[future]
        try:
            result = future.result()
        except Exception as e:
            # This catches exceptions that escaped the worker's try/except:
            logger.error(f"Worker exception for event {event['id']}: {e}",
                         exc_info=True)
            result = {'event_id': event['id'], 'status': 'error', 'error': str(e)}

        results[result['event_id']] = result

        if result['status'] == 'error':
            logger.error(
                f"Event {result['event_id']} failed: {result.get('error')}\n"
                f"{result.get('traceback', '')}"
            )
        else:
            logger.info(
                f"Event {result['event_id']} complete | "
                f"ll={result['log_likelihood']:.2f}"
            )

        # Checkpoint periodically:
        completed = sum(1 for r in results.values() if r['status'] == 'success')
        if completed % CHECKPOINT_INTERVAL == 0:
            save_checkpoint(PHASE_NAME, completed, {'results': results})
```

**Worker process isolation:** Each worker is a separate Python process with its own memory space. This means:
- DuckDB connections are not shared — each worker opens its own. This is correct.
- Numba JIT compilation happens once per worker process. The first event in each worker will be slow due to JIT. Always run a warm-up event before the timed work inside each worker.
- Logger instances are not shared. Each worker's log messages are routed through the parent logger via `logging.basicConfig` (which each process inherits if set before spawning).

---

## Progress Tracking

For long runs, report estimated time remaining. This should be logged every N events, not printed to stdout:

```python
def log_progress(completed: int, total: int, start_time: float, logger: logging.Logger) -> None:
    elapsed = time.time() - start_time
    rate = completed / elapsed if elapsed > 0 else 0
    remaining = (total - completed) / rate if rate > 0 else float('inf')

    logger.info(
        f"Progress: {completed}/{total} events "
        f"({100*completed/total:.1f}%) | "
        f"Rate: {rate:.1f} events/sec | "
        f"ETA: {remaining/3600:.1f}h"
    )
```

Call this every 100 events or every 5 minutes, whichever is more frequent.

---

## Sanity Checking Results Inside the Loop

Check outputs against expected ranges during calibration — not just at the end. Log warnings for results outside bounds and flag them in the results dict.

```python
def check_sanity(result: dict, logger: logging.Logger) -> dict:
    """Add sanity flags to a calibration result."""
    flags = []

    n_base = result.get('n_base', 0)
    if n_base > 5.0:
        flags.append(f"n_base={n_base:.2f} > 5.0 (likely saturation)")
        logger.warning(f"SANITY: {flags[-1]} for event {result['event_id']}")

    if result.get('alpha_at_bound', False):
        flags.append("alpha parameters at upper bound (optimizer constrained)")
        logger.warning(f"SANITY: {flags[-1]} for event {result['event_id']}")

    # Add further checks here as phases are built

    result['sanity_flags'] = flags
    result['sanity_ok'] = len(flags) == 0
    return result
```

At the end of a phase, report the fraction of events with sanity flags. If > 10% have flags, investigate before treating the phase as complete.

---

## Writing Final Results and Config

Write results atomically — write to a temp file first, then rename. This prevents partial writes from corrupting the output file if the script is interrupted during the write.

```python
import json
import tempfile
from pathlib import Path

def write_json_atomic(data: dict, output_path: Path) -> None:
    """Write JSON to a temp file then rename — prevents partial write corruption."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode='w',
        dir=output_path.parent,
        suffix='.tmp',
        delete=False
    ) as f:
        json.dump(data, f, indent=2)
        tmp_path = Path(f.name)

    tmp_path.rename(output_path)
    logger.info(f"Written: {output_path}")
```

Use this for all config writes and all results files.

---

## CLI Interface — Required for All Calibration Scripts

Every calibration script must support at minimum:

```python
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description=f"Phase X calibration")
    parser.add_argument(
        '--max-events', type=int, default=None,
        help="Limit to N events for smoke testing (default: all)"
    )
    parser.add_argument(
        '--resume', action='store_true',
        help="Resume from latest checkpoint if available"
    )
    parser.add_argument(
        '--workers', type=int, default=10,
        help="Number of parallel workers (default: 10)"
    )
    return parser.parse_args()

# Usage:
#   python -m calibration.phase_x                    # full run
#   python -m calibration.phase_x --max-events 20   # smoke test
#   python -m calibration.phase_x --resume          # resume from checkpoint
```

The `--max-events` flag makes it possible to verify the script runs end-to-end on a small sample before committing to a 14-hour run.
