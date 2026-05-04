---
name: gpu
description: GPU usage patterns for the GTX 1070 in hawkes-ofi-impact. Covers CuPy setup, FP32 requirements, synchronization, multi-process safety, and numpy fallback. Load when writing or modifying calibration scripts that touch Phase C or Phase E regression work.
globs: ["calibration/phase_c*.py", "calibration/phase_e*.py", "core/impact/**/*.py"]
---

# GPU Skill — hawkes-ofi-impact

The GTX 1070 handles bulk matrix work during offline calibration — OLS regressions for perm_frac (Phase C) and bootstrapped re-fits (Phase E). It does not touch the hot-path signal computation, which is CPU-only Numba. The GPU earns its keep on matrix operations over hundreds of events, not on the per-event update loop.

---

## What Goes on GPU vs CPU

Get this distinction right before writing any GPU code.

| Task | Hardware | Why |
|------|----------|-----|
| Hawkes MLE fitting | CPU (Numba) | Sequential event replay — inherently serial, GPU parallelism doesn't apply |
| Snyder filter per event | CPU (Numba) | Same — sequential state update |
| perm_frac OLS regression | GPU (CuPy) | Batch matrix multiply over all events simultaneously — GPU wins |
| Bootstrap re-fits (Phase E) | GPU for regression steps, CPU for replay | Replay is serial; regression is parallel |
| Kernel count comparison | CPU (Numba + ProcessPoolExecutor) | 4 MLE fits, each serial — parallelize across CPUs |
| Setup filter | CPU (Numba) | Lightweight scalar ops, no batch structure |

**Rule:** If the computation involves a matrix multiply over the full event catalog, put it on the GPU. If it requires replaying events sequentially, keep it on the CPU.

---

## GTX 1070 Hardware Constraints

| Property | Value | Implication |
|----------|-------|-------------|
| CUDA Compute Capability | 6.1 (Pascal) | No Tensor cores; no FP16 acceleration |
| VRAM | 8GB GDDR5 | Fits full calibration dataset at tick resolution comfortably |
| FP32 throughput | 6.5 TFLOPS | Fast — use this |
| FP64 throughput | ~0.2 TFLOPS (1/32 rate) | Extremely slow — never use this on the GPU |
| CUDA driver | 11.x | Use `cupy-cuda11x` package |

**FP64 is essentially broken on Pascal.** The GTX 1070 achieves 1/32 the FP64 throughput of FP32. A regression that runs in 10ms in FP32 takes ~320ms in FP64. FP64 on this GPU is slower than CPU numpy. Always use FP32 for all GPU operations.

---

## CuPy Setup and Verification

Install:
```bash
pip install cupy-cuda11x
```

Verify before using in any calibration script:

```python
import cupy as cp

def verify_gpu() -> bool:
    """Returns True if GPU is available and compute capability is correct."""
    try:
        device = cp.cuda.Device(0)
        cc = device.compute_capability
        vram_gb = device.mem_info[1] / 1e9

        print(f"GPU: compute_capability={cc}, VRAM={vram_gb:.1f}GB")

        if cc != '61':
            print(f"WARNING: Expected compute capability 61 (Pascal), got {cc}")

        # Verify FP32 works:
        x = cp.array([1.0, 2.0, 3.0], dtype=cp.float32)
        y = cp.dot(x, x)
        cp.cuda.Stream.null.synchronize()
        assert float(y) == 14.0
        return True

    except Exception as e:
        print(f"GPU not available: {e}")
        return False

GPU_AVAILABLE = verify_gpu()
```

Call `verify_gpu()` at module import time in any script that uses CuPy. If it returns False, fall back to numpy (see Fallback section).

---

## FP32 Everywhere — Never Let FP64 Slip Through

The single most common GPU mistake in this project: passing a numpy FP64 array to CuPy and getting FP64 on the GPU without realizing it.

```python
import numpy as np
import cupy as cp

# WRONG — numpy float64 arrays get transferred as float64 → slow:
x_np = np.array([1.0, 2.0, 3.0])          # dtype=float64 by default
x_gpu = cp.asarray(x_np)                  # float64 on GPU — 1/32 speed

# CORRECT — explicit float32 before transfer:
x_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
x_gpu = cp.asarray(x_np, dtype=cp.float32)

# Or cast during transfer:
x_gpu = cp.asarray(x_np).astype(cp.float32)
```

**Always specify `dtype=cp.float32` or `dtype=np.float32` at every array creation point.** Do not rely on defaults — numpy defaults to float64, which silently poisons the GPU computation.

---

## Always Synchronize Before Timing

CuPy operations are asynchronous by default — they launch on the GPU and return to the Python thread immediately, before the computation is done. Timing without synchronization measures launch time (microseconds), not execution time (milliseconds).

```python
import time
import cupy as cp

# WRONG — measures launch time, not execution time:
t0 = time.perf_counter()
result = cp.linalg.lstsq(X_gpu, Y_gpu, rcond=None)
t1 = time.perf_counter()
# t1 - t0 is meaninglessly small

# CORRECT — synchronize before timing:
cp.cuda.Stream.null.synchronize()   # ensure prior ops complete
t0 = time.perf_counter()
result = cp.linalg.lstsq(X_gpu, Y_gpu, rcond=None)
cp.cuda.Stream.null.synchronize()   # wait for this op to finish
t1 = time.perf_counter()
print(f"lstsq: {(t1-t0)*1e3:.2f}ms")
```

This applies to any GPU operation you are timing. It does not need to be in production code — only in benchmarks and when diagnosing performance.

---

## perm_frac OLS Regression — Phase C

The perm_frac regression is the primary GPU workload in Phase C. It runs per spread tier across all clean events.

```python
import numpy as np
import cupy as cp

def compute_perm_frac_gpu(
    delta_mid_5s: np.ndarray,    # (N,) float32
    delta_mid_60s: np.ndarray,   # (N,) float32
) -> tuple[float, float]:
    """
    OLS slope: Cov(delta_mid_60s, delta_mid_5s) / Var(delta_mid_5s)
    Returns (slope, r_squared).
    """
    x = cp.asarray(delta_mid_5s, dtype=cp.float32)
    y = cp.asarray(delta_mid_60s, dtype=cp.float32)

    x_c = x - x.mean()
    y_c = y - y.mean()

    cov_xy = cp.dot(x_c, y_c)
    var_x  = cp.dot(x_c, x_c)
    var_y  = cp.dot(y_c, y_c)

    slope = cov_xy / var_x
    r2    = (cov_xy ** 2) / (var_x * var_y)

    # Transfer scalars back to CPU:
    return float(slope), float(r2)


def compute_beta_tier_gpu(
    feature_matrix: np.ndarray,   # (N, P) float32 — OFI features
    targets: np.ndarray,           # (N,) float32 — Δmid
) -> np.ndarray:
    """
    Solve normal equations for OFI → Δmid regression per tier.
    Uses cuBLAS lstsq under the hood.
    """
    X = cp.asarray(feature_matrix, dtype=cp.float32)
    Y = cp.asarray(targets, dtype=cp.float32)

    # cp.linalg.lstsq uses cuBLAS on GTX 1070:
    beta, residuals, rank, sv = cp.linalg.lstsq(X, Y, rcond=None)

    return cp.asnumpy(beta)   # transfer result back to CPU
```

---

## Batching Across Tiers

Run all three spread tiers (tight, medium, wide) in a single GPU batch where possible, rather than three sequential GPU calls. Each call has overhead for data transfer and kernel launch.

```python
def compute_perm_frac_all_tiers_gpu(
    events_by_tier: dict[str, dict],   # {'tight': {'x': ..., 'y': ...}, ...}
) -> dict[str, tuple[float, float]]:

    results = {}
    for tier, data in events_by_tier.items():
        # Transfer both arrays together:
        x = cp.asarray(data['delta_mid_5s'], dtype=cp.float32)
        y = cp.asarray(data['delta_mid_60s'], dtype=cp.float32)

        x_c = x - x.mean()
        y_c = y - y.mean()

        slope = float(cp.dot(x_c, y_c) / cp.dot(x_c, x_c))
        r2    = float((cp.dot(x_c, y_c) ** 2) / (cp.dot(x_c, x_c) * cp.dot(y_c, y_c)))

        results[tier] = (slope, r2)

    return results
```

---

## CUDA_VISIBLE_DEVICES for Multi-Process Runs

When Phase E runs bootstrap re-fits in parallel with `ProcessPoolExecutor`, multiple worker processes may try to use the GPU simultaneously. On the GTX 1070 with 8GB VRAM, 2–3 concurrent CuPy processes is the safe limit. Beyond that, VRAM is exhausted and CuPy raises `OutOfMemoryError`.

```python
import os

# In each worker process, explicitly claim the GPU:
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# Limit concurrent GPU workers via a semaphore:
from multiprocessing import Semaphore

GPU_SEMAPHORE = Semaphore(2)   # max 2 workers using GPU simultaneously

def worker_with_gpu_limit(event: dict) -> dict:
    # CPU-only replay:
    hawkes_result = run_hawkes_replay_cpu(event)

    # GPU regression — acquire semaphore first:
    with GPU_SEMAPHORE:
        regression_result = compute_beta_tier_gpu(...)

    return {**hawkes_result, **regression_result}
```

The semaphore must be created in the main process and passed to workers. With `ProcessPoolExecutor`, pass it as a module-level global (not as a function argument, since `Semaphore` objects can't be pickled).

---

## Memory Management — Minimize GPU Round-Trips

Moving data between CPU and GPU is expensive. Plan computations to minimize transfers.

```python
# WRONG — transfers data to GPU and back on every tier:
for tier in ['tight', 'medium', 'wide']:
    x_gpu = cp.asarray(tier_data[tier]['x'])   # CPU → GPU
    result = compute(x_gpu)
    result_cpu = cp.asnumpy(result)             # GPU → CPU

# CORRECT — transfer all data to GPU once, compute, transfer results once:
all_x_gpu = {tier: cp.asarray(data['x'], dtype=cp.float32)
             for tier, data in tier_data.items()}

all_results_gpu = {tier: compute(x_gpu)
                   for tier, x_gpu in all_x_gpu.items()}

all_results_cpu = {tier: cp.asnumpy(r)
                   for tier, r in all_results_gpu.items()}

# Free GPU memory explicitly when done with large arrays:
del all_x_gpu
cp.get_default_memory_pool().free_all_blocks()
```

Monitor VRAM usage during development:

```python
mempool = cp.get_default_memory_pool()
print(f"GPU memory used: {mempool.used_bytes() / 1e6:.1f}MB")
print(f"GPU memory total: {mempool.total_bytes() / 1e6:.1f}MB")
```

---

## Numpy Fallback Pattern

CuPy installation can fail (driver mismatch, CUDA version issues). Every GPU function must have a numpy fallback that produces identical results.

```python
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    import warnings
    warnings.warn(
        "CuPy not available. Falling back to numpy for regression. "
        "Expect ~5-10x slowdown on Phase C and Phase E regression steps."
    )

def compute_perm_frac(
    delta_mid_5s: np.ndarray,
    delta_mid_60s: np.ndarray,
) -> tuple[float, float]:
    """GPU-accelerated if CuPy is available, numpy fallback otherwise."""

    if GPU_AVAILABLE:
        return compute_perm_frac_gpu(delta_mid_5s, delta_mid_60s)

    # Numpy fallback — identical computation:
    x = delta_mid_5s.astype(np.float32)
    y = delta_mid_60s.astype(np.float32)
    x_c = x - x.mean()
    y_c = y - y.mean()
    slope = np.dot(x_c, y_c) / np.dot(x_c, x_c)
    r2    = (np.dot(x_c, y_c) ** 2) / (np.dot(x_c, x_c) * np.dot(y_c, y_c))
    return float(slope), float(r2)
```

The fallback is acceptable for Phase C (runs once). For Phase E bootstrapping with thousands of re-fits, the 5–10× slowdown is significant — investigate CuPy installation if falling back there.

---

## Verifying Results Match Between GPU and CPU

Before trusting any GPU result, verify it produces the same output as the numpy reference on a small sample:

```python
def verify_gpu_matches_cpu(x: np.ndarray, y: np.ndarray, tol: float = 1e-4) -> None:
    """Assert GPU and CPU produce the same perm_frac result."""
    slope_gpu, r2_gpu = compute_perm_frac_gpu(x, y)
    slope_cpu, r2_cpu = compute_perm_frac_numpy(x, y)

    assert abs(slope_gpu - slope_cpu) < tol, (
        f"GPU/CPU slope mismatch: gpu={slope_gpu:.6f}, cpu={slope_cpu:.6f}"
    )
    assert abs(r2_gpu - r2_cpu) < tol, (
        f"GPU/CPU R² mismatch: gpu={r2_gpu:.6f}, cpu={r2_cpu:.6f}"
    )

# Call once at phase startup on a sample:
verify_gpu_matches_cpu(
    delta_mid_5s[:100],
    delta_mid_60s[:100]
)
```

FP32 accumulation on GPU can differ from FP64 numpy by small amounts. The tolerance `1e-4` is appropriate for this project — a difference at that scale does not affect calibration decisions.
