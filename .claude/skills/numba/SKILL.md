---
name: numba
description: Numba JIT compilation patterns for the hawkes-ofi-impact hot path. Load when writing or modifying any file in core/ or live/ that contains or calls Numba-compiled functions.
globs: ["core/**/*.py", "live/**/*.py"]
---

# Numba Skill — hawkes-ofi-impact

This project uses Numba to compile the Hawkes update loop, Snyder filter, OFI accumulator, regime state machine, and related functions. The hot path must run at >5M events/second on a Ryzen 5 3600. Python interpreter overhead makes that impossible without JIT compilation. Every function that runs inside the event replay loop must be Numba-compiled.

---

## Decorator Rules — Use These Exactly

```python
# For everything in the hot path (Hawkes update, Snyder, OFI, regime):
@nb.njit(cache=True, fastmath=True)

# For supporting functions that are compiled but not perf-critical:
@nb.njit(cache=True)

# Never use:
@nb.jit(...)   # falls back to object mode silently — unacceptable
```

**Why `@nb.njit` not `@nb.jit`:** `@nb.jit` silently falls back to object mode if it can't compile something, meaning you get Python-speed execution with no error or warning. `@nb.njit` forces nopython mode — it raises an error immediately if anything can't be compiled. Errors at compile time are always better than silent performance degradation at runtime.

**Why `cache=True`:** Without caching, every process startup triggers a fresh JIT compilation (~1 second per function). With caching, the compiled artifact is written to `__pycache__/` and reloaded on subsequent runs. The first call of a new session is still slow — that's the cache read, not a recompile. The second call is native speed.

**Cache invalidation:** The cache is invalidated automatically when the source function changes. It is NOT invalidated when called with different argument types. If you call a function with `float32` arrays in one run and `float64` in another, you get different specializations compiled and cached. Be consistent with types across all call sites.

**Why `fastmath=True` is safe here:** `fastmath=True` allows LLVM to reorder floating-point operations, assume no NaNs or Infs in intermediate values, and use SIMD instructions (AVX2 on the Ryzen 5 3600). This gives ~15–30% speedup on `exp()` and dot product operations in the Hawkes kernel. It is safe here because: (a) we explicitly guard against NaN inputs at the boundary (Q_bar guard, denominator cap in Ė), and (b) the loss of strict IEEE 754 associativity does not affect correctness for these calculations. Do not use `fastmath=True` for financial P&L calculations or anywhere exact decimal behavior is required.

---

## What Cannot Be in a Numba Hot-Path Function

These will either cause a compile error (good — caught immediately) or silently fall back to object mode (bad — never use @nb.jit):

```python
# All of these are forbidden inside @nb.njit functions:
print(x)                        # no Python I/O
some_dict[key]                  # no Python dicts
some_list.append(x)             # no Python list mutation
isinstance(x, SomeClass)        # no type checking
try:
    ...
except SomeException:           # limited exception handling in nopython
    ...
np.clip(x, a_min=0, a_max=1)   # keyword args fail — see below
logging.info(...)               # no logging
```

**What to do instead:**

| Forbidden | Replacement |
|-----------|-------------|
| `print(x)` | Write to a pre-allocated output array; print after the compiled loop |
| `dict[key]` | Pass values as explicit function arguments or use `nb.typed.Dict` |
| `list.append(x)` | Pre-allocate a numpy array; write with an index counter |
| Debug logging | Return diagnostic values in the output tuple; log after |

---

## The np.clip Keyword Arg Bug

This will silently fail or raise an obscure error depending on Numba version:

```python
# WRONG — keyword args fail in Numba nopython mode:
result = np.clip(x, a_min=0.0, a_max=1.0)

# CORRECT — positional args only:
result = np.clip(x, 0.0, 1.0)
```

This applies to any numpy function with optional keyword arguments. When in doubt, use positional args.

---

## No Allocation Inside the Event Loop

Every memory allocation inside a hot loop defeats the purpose of compilation — it causes garbage collection pressure and cache thrashing.

```python
# WRONG — allocates a new array on every event:
@nb.njit(cache=True, fastmath=True)
def hawkes_replay(timestamps, sides, params):
    results = []
    for i in range(len(timestamps)):
        r = hawkes_update(...)
        results.append(r)       # allocation every iteration
    return results

# CORRECT — allocate once before the loop, write in-place:
N = len(timestamps)
lam_buy_out  = np.empty(N, dtype=np.float64)
lam_sell_out = np.empty(N, dtype=np.float64)
E_out        = np.empty(N, dtype=np.float64)
Edot_out     = np.empty(N, dtype=np.float64)

hawkes_replay(timestamps, sides, params, lam_buy_out, lam_sell_out, E_out, Edot_out)
```

Pass pre-allocated arrays into the Numba function and write to them with index `i`. The function returns nothing or returns the arrays it was given.

---

## Returning Multiple Values

Numba handles tuple returns cleanly. Always return a tuple when a function produces multiple outputs — do not use a list or dict.

```python
@nb.njit(cache=True, fastmath=True)
def hawkes_update(...) -> tuple:
    # ...
    return R_buy, R_sell, lam_buy, lam_sell   # tuple return — fine

# Tuple returns must have CONSISTENT types across all return paths:
@nb.njit(cache=True)
def example(x: float) -> tuple:
    if x > 0:
        return 1.0, True     # float, bool
    else:
        return 0.0, False    # must be same types as above — Numba infers from first call
```

---

## Type Consistency — Get This Right at Every Call Site

Numba specializes a compiled function for the specific argument types it sees on the first call. Calling with mismatched types on a later call compiles a second specialization — or raises an error if the types are incompatible.

This project's type conventions (from `HPC_Data_Processing.md`):

| Field | Type | Notes |
|-------|------|-------|
| timestamps | `np.int64` | Unix nanoseconds — never float64 |
| prices | `np.float64` | Precision required |
| sizes | `np.float32` | 4 bytes is enough for share counts |
| sides | `np.int8` | Only -1, 0, 1 |
| R_buy, R_sell | `np.float64` | Accumulation over many events |
| EKF state (x, P) | `np.float64` | Filter stability |
| OFI accumulator | `np.float64` | Running sum |
| Scalar intensities | `float` (Python) → `np.float64` | Pass as float64 |

Never pass Python `int` where `np.int64` is expected. Cast explicitly at the boundary before entering any Numba function:

```python
timestamps = timestamps.astype(np.int64)
sides = sides.astype(np.int8)
```

---

## Warm-Up Call — Required Before Timing or Going Live

The first call to any `@nb.njit(cache=True)` function triggers cache loading and any remaining compilation. It can take 0.5–2 seconds. This must not happen during a live trading session or at the start of a timed benchmark.

Always trigger a warm-up call with minimal dummy data at process startup:

```python
def warmup_hawkes_engine():
    """Trigger JIT compilation before live trading or benchmarking."""
    dummy_t       = np.array([0.0, 0.001], dtype=np.float64)
    dummy_sides   = np.array([1, -1], dtype=np.int8)
    dummy_R_buy   = np.zeros(K, dtype=np.float64)
    dummy_R_sell  = np.zeros(K, dtype=np.float64)
    # ... other dummy args matching production types exactly
    hawkes_update(dummy_t[1], dummy_t[0], dummy_sides[1],
                  dummy_R_buy, dummy_R_sell, ...)
    # Call every compiled function once
    ekf_update(...)
    ofi_update(...)
    regime_update(...)

if __name__ == '__main__':
    warmup_hawkes_engine()
    # Now safe to time or go live
```

The dummy data must match production argument types exactly — same dtypes, same shapes. A warm-up call with wrong types compiles a different specialization than production will use.

---

## Verifying Compilation Actually Happened

Do not assume `@nb.njit` worked. Verify it.

```python
import numba as nb

# After defining and calling the function once:
print(type(hawkes_update))
# Should print: <class 'numba.core.registry.CPUDispatcher'>
# If it prints: <class 'function'>, Numba is not active

# Check what specializations have been compiled:
print(hawkes_update.signatures)
# Should show the type signature from the first call

# Time two consecutive calls — first should be slower than second:
import time
t0 = time.perf_counter()
hawkes_update(*args)    # first call — cache load
t1 = time.perf_counter()
hawkes_update(*args)    # second call — compiled speed
t2 = time.perf_counter()
print(f"First: {(t1-t0)*1e6:.1f}us  Second: {(t2-t1)*1e6:.1f}us")
# If both are similar and slow, compilation didn't happen
```

**Detecting silent object mode (when using @nb.jit by mistake):**

```python
import numba as nb
nb.config.NUMBA_DISABLE_JIT = 0   # ensure JIT is on
# Then check: if execution is orders of magnitude slower than expected
# and function type is not CPUDispatcher, you're in object mode
```

---

## Performance Target and Debugging Below It

**Target:** >5M events/second for the full Hawkes update (including EKF/Snyder and Ė EMA) on the Ryzen 5 3600.

**How to measure:**

```python
import time
import numpy as np

# After warm-up:
N = 500_000
t0 = time.perf_counter()
hawkes_replay(timestamps[:N], sides[:N], params,
              lam_buy_out, lam_sell_out, E_out, Edot_out)
t1 = time.perf_counter()

rate = N / (t1 - t0) / 1e6
print(f"{rate:.2f}M events/sec")
```

**If below 1M events/sec, check in this order:**

1. Is the function actually compiled? Check `type(func)` — must be `CPUDispatcher`.
2. Is `fastmath=True` set? Check the decorator.
3. Is there a Python call inside the loop? Even a single `print()` kills performance.
4. Is there allocation inside the loop? Look for any `np.zeros`, `np.empty`, or list operations inside the compiled function body.
5. Is the input data the right dtype? Numba may be doing implicit casting on every call.
6. Are you using `@nb.jit` instead of `@nb.njit`? Check for object mode fallback.

**Numba diagnostic mode** — add temporarily to find what's failing to compile:

```python
import numba as nb
nb.config.NUMBA_WARNINGS = 1   # print warnings about object mode fallback
```

---

## Debugging a Numba Function

When a Numba function is wrong (incorrect output, not just slow), the best approach is:

1. **Strip the decorator temporarily.** `@nb.njit` → comment it out. The function runs as plain Python, compatible with `print()`, `pdb`, and normal debugging. Fix the logic in Python mode first.

2. **Re-add the decorator and check for type errors.** Numba's error messages on type mismatches are often cryptic. The most common cause is passing a Python `float` where an `np.float64` array is expected, or vice versa.

3. **Isolate the failing expression.** If Numba can't compile a specific line, comment out lines until the compilation succeeds, then add them back one at a time.

4. **Use `nb.typed.List` and `nb.typed.Dict` sparingly.** If you genuinely need a dynamic container inside a compiled function, use these — but prefer pre-allocated arrays whenever possible.

---

## Struct-of-Arrays, Not Array-of-Structs

Numba accesses contiguous memory efficiently. Mixed-type structured arrays waste cache lines.

```python
# WRONG — array of structs (poor cache locality):
events = np.array(
    [(t1, p1, sz1, s1), (t2, p2, sz2, s2)],
    dtype=[('ts', 'i8'), ('price', 'f8'), ('size', 'f4'), ('side', 'i1')]
)

# CORRECT — struct of arrays (each field is contiguous):
timestamps = np.array([t1, t2], dtype=np.int64)
prices     = np.array([p1, p2], dtype=np.float64)
sizes      = np.array([sz1, sz2], dtype=np.float32)
sides      = np.array([s1, s2], dtype=np.int8)
```

When the replay loop reads `timestamps[i]` for all i sequentially, the entire timestamp array fits in L2 cache. With mixed-type records, every field access steps over irrelevant bytes.

---

## Hardware Notes — Ryzen 5 3600

- **AVX2 available** (not AVX-512). Numba's LLVM backend will auto-vectorize eligible loops using 256-bit SIMD registers. `fastmath=True` enables this for float operations.
- **6 physical cores / 12 logical threads.** The hot-path signal loop is single-threaded by design — it is inherently sequential (each event depends on the previous). Do not add `parallel=True` to the hot-path decorator.
- **`parallel=True`** is only appropriate for embarrassingly parallel outer loops (e.g., replaying independent symbols). Even then, `multiprocessing.Pool` is preferred over Numba parallel for this project because DuckDB also uses threads and resource contention is easier to control with processes.
