---
tags:
  - type/results
  - domain/hawkes
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-04
---
# Phase I Results — EPG Implementation

**Status:** COMPLETE (Approved)
**Date:** 2026-03-23
**Phase:** I — Event Participation Gate implementation

---

## Summary

Phase I implemented the EPG design from Phase R as two production modules: `EventAnchor` (T_event detection) and `ParticipationGate` (dollar volume intensity gate with running peak threshold). Both modules are stateful, causal, and designed for online streaming use.

---

## Modules Built

### `core/events/event_anchor.py`

T_event detector — fires once when lambda_hat first crosses k * lambda_ref, then locks. Does not re-fire on subsequent crossings within the same session.

```python
class EventAnchor:
    def __init__(self, lambda_ref: float, k_multiplier: float)
    def update(self, lambda_hat_t: float, timestamp: float) -> Optional[float]
    def reset(self)  # For continuation events at session open

    @property t_event -> Optional[float]
    @property has_fired -> bool
```

### `core/events/participation_gate.py`

Dollar volume intensity gate with four states:

```python
class GateState(Enum):
    INACTIVE  # T_event not yet established
    WARMUP    # First 5 minutes after T_event
    PASS      # lambda_V >= p * running_peak
    FAIL      # lambda_V < p * running_peak
```

Exponential decay formula:
```
lambda_V(t_i) = lambda_V(t_{i-1}) * exp(-ln2 * dt / tau) + dv_i * (ln2 / tau)
```

Running peak is causal: tracks max(lambda_V) since T_event. Threshold ratchets up with each new peak — never decreases.

```python
class ParticipationGate:
    def __init__(self, half_life_seconds: float, peak_threshold_p: float, warmup_seconds: float = 300.0)
    def activate(self, t_event: float)
    def update(self, dollar_vol: float, timestamp: float) -> GateState
    def reset(self)  # For continuation events

    @property lambda_v -> float
    @property lambda_v_peak -> float
    @property threshold -> float
```

---

## Configuration

Parameters from Phase R research, stored in `config/epg_params.json`:

| Parameter | Value |
|-----------|-------|
| k_multiplier | 5 |
| half_life_seconds | 300 |
| peak_threshold_p | 0.65 |
| warmup_seconds | 300 |
| premarket_same_params | true |

---

## Test Coverage

`tests/test_participation_gate.py`: **18 test functions** across 3 classes + standalone tests:

| Class | Tests | Coverage |
|-------|-------|----------|
| TestEventAnchor | 6 | First crossing, no-refire, reset, invalid params, threshold |
| TestParticipationGate | 9 | INACTIVE/WARMUP/PASS/FAIL states, decay with known half-life, running peak causality, boundary, reset, continuation lifecycle |
| TestEPGIntegration | 2 | Full pipeline, pre-market lambda_ref |
| Parameter validation | 2 | Invalid params for both modules |

All 18 tests passing.

---

## Integration with Backtest

The EPG is wired into `backtest/runner.py` as the first gate after setup filter:

1. `EventAnchor.update()` called on each trade with lambda_hat from Hawkes replay
2. On T_event fire, `ParticipationGate.activate()` called
3. `ParticipationGate.update()` called on each trade with dollar volume
4. Entry only allowed when gate state is `PASS`
5. Warmup period (first 300s after T_event) blocks entry — gate returns `WARMUP`

---

## Output Files

| File | Description |
|------|-------------|
| `core/events/event_anchor.py` | T_event detection module |
| `core/events/participation_gate.py` | Dollar volume intensity gate |
| `tests/test_participation_gate.py` | 18 unit tests |
| `config/epg_params.json` | EPG parameters |

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec (EPG gate position in entry logic)
- [[Phase R Results]] — EPG research that specified these module parameters
- [[Phase E v6 Test Run Results]] — first backtest run with EPG wired in
- [[Project_Directory]] — EventAnchor and ParticipationGate interface specs
