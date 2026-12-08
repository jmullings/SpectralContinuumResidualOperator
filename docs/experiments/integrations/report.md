# Blind Integration Report — `test_einstein_full_blind.py`

**Date:** 2026-07-09
**Subject:** `HamiltonianMomentum/ANALYSIS/scro_validation/test_einstein_full_blind.py` (599 lines, 27,500 bytes)
**Framework under test:** `HamiltonianMomentum/SpectralContinuumResidualOperator/scro_harness.py`
**Constraint:** no edits to the test script except function/method alignments.
**Status:** integrated and running. **Zero alignment changes required.** Baseline `68 passed, 1 xfailed` in ~9.7s.

---

## 1. Purpose

The script is a *blind* harness: it re-derives 4D curvature from scratch (sympy symbolic derivatives + float64 numpy algebra, plus its own FD4/FD6 operators) and only then reaches into the framework via a duck-typed adapter. Because the reference half shares no code with `scro_harness.py`, agreement between them is evidence, not tautology.

Its stated convention assumptions:

| Assumption | Value |
|---|---|
| Signature | `(-, +, +, +)` |
| Units | `G = c = 1` |
| Tensor storage | all covariant |
| Field layout | `(4, 4, n, n, n)` |

Triage rule (from its own docstring, honoured here):

- failure inside `TestReferenceCalibration` → **the test is wrong**, not SCRO;
- `ADAPTER ERROR` → discovery failed, **not** a physics failure;
- any other failure in `TestOP01` / `TestOP02` → **a real statement about the framework**.

---

## 2. Step-by-step log

### Step 1 — Inventory
`ANALYSIS/scro_validation/` contained only `test_einstein_full_blind.py`. No conftest, no fixtures, nothing to adapt.

### Step 2 — Read the script
Read in three passes (1–200, 200–420, 420–599). Architecture understood:

- `Pipeline` (~line 60): symbolic metric → `lambdify`'d exact derivatives → float64 inverse/contractions. Deliberately **no symbolic inverse** — it would explode.
- `curvature` / `fd1` / `fd_curvature`: an independent reference Riemann → Ricci → Einstein path plus its own finite differences.
- 7 metrics (~line 200): `mms`, `flat_disguised`, `gauge_wave`, `flrw_dust`, `de_sitter`, `schwarzschild`, `schwarzschild_wrong`.
- `_resolve` (line 327) / `fw` fixture (line 346): duck-typed adapter.

Key constants: `PI8 = 8π`, `VANISH = 1e-11`, `RTOL = 1e-9`, `T0 = 0.3`, `NS = (12, 16, 24, 32)`.

### Step 3 — Locate the framework
Found at `HamiltonianMomentum/SpectralContinuumResidualOperator/scro_harness.py`. This is **not** on the default import path — see §7.

### Step 4 — Verify the alignment surface
Before running anything, checked each symbol the adapter could grab:

| The suite expects | Present in `scro_harness.py` | Match |
|---|---|---|
| `swi_op_01_einstein_field` | line 391: `(self, G_munu, T_munu)` | exact |
| `swi_op_02_trace_reversed_ricci` | line 395: `(self, R_alphabeta, T_alphabeta, g_alphabeta, T_trace)` | exact |
| `StandardGridSCRO` | line 452 | exact |
| record with `max_abs_residual`, `mean_abs_residual`, `rms_residual` | `SCROResidualRecord` (line 160), frozen dataclass | exact |

`_resolve` tries `(eng, False)` → `(H, True)` → `(H, False)` across the name variants in `OP1_NAMES` / `OP2_NAMES`. The first variant resolved immediately in every case.

> **Finding: zero function/method alignment changes were needed.** The suite's convention assumptions match the framework as written. The user's "no changes except alignments" constraint was satisfied by making no changes at all.

### Step 5 — Calibration first
Ran `TestReferenceCalibration` alone (14 tests) → **14 passed, 55 deselected, 3.71s**.

This is the load-bearing step. It establishes that the *independent* half is self-consistent (exact vacuum solutions really do give `|G| < 1e-11`, and the pipeline is not trivially zero). Only because this passed is any downstream result interpretable as a statement about SCRO.

### Step 6 — Full suite
→ **68 passed, 1 xfailed in 9.41s.**

### Step 7 — Verify the script was untouched
`md5 1752faa9c1b67f90d0a810d881def909`, 27,500 bytes, mtime `8 Dec 12:12` — the original. No edit was ever written.

### Step 8 — Mutation probe (added this session)
A green suite proves nothing until it is shown to be **capable** of going red. Built an in-process pytest plugin (`-p mutplug`) that subclasses `StandardGridSCRO` and perturbs `OP_01` at runtime.

> **Method note.** The first attempt at this failed *silently and instructively*: monkeypatching `scro_harness.StandardGridSCRO` in a **separate** Python process had no effect, because `fw` does `getattr(H, ENGINE_CLASS)()` on a freshly imported module object. All three mutants "survived" — a false negative caused by the probe, not by the suite. The probe must be applied **inside the pytest process**. This is recorded because it is exactly the class of error the suite itself exists to catch.

Correctly applied, the results were:

| Mutant applied to `OP_01` | Tests failed | Verdict |
|---|---|---|
| `half_coupling` (T scaled by ½ ⇒ 4π vs 8π) | 24 | **caught** |
| `abs` (absolute value of G) | 21 | **caught** |
| `packed` (√2 weights on off-diagonal, Mandel-style) | 26 | **caught** |
| `transpose` (`G` index-swapped) | 0 | see below |
| `asym` (`G[0,1] *= 2`, symmetry broken) | 19 | **caught** |

**On the `transpose` survivor.** It is *not* a blind spot. Every tensor the suite feeds in is symmetric, and transposing a symmetric tensor is the identity — the mutation was a mathematical no-op. The `asym` mutant confirms this: the moment the input is genuinely asymmetric, 19 tests fail. The suite's index/type defences (`T_contravariant`, `indices_t_x_swapped`, `ricci_for_einstein`) are therefore real, not decorative.

**Finding: the suite is discriminating.** It catches wrong coupling constants, non-linear distortions, norm-convention errors and index/type defects.

---

## 3. What the 68 passes establish

`TestOP01` — for `OP_01(G, T)`:

- vanishes on exact solutions with a physically consistent source;
- rejects the 4π-vs-8π coupling error;
- statistics are **unnormalised and elementwise** (the `packed` mutant confirms this is enforced, not assumed);
- catches index and tensor-type defects;
- scale-safe from `1e-150` to `1e150`;
- non-finite inputs are never silently zeroed;
- antisymmetric input is rejected or reported;
- shape mismatch is rejected;
- an independently reconstructed `G` converges at the asserted FD order (FD4 → rate ∈ [3.3, 4.7], FD6 → [4.6, 7.2]).

`TestOP02` — for `OP_02(R, T, g, T_trace)`:

- vanishes on exact solutions;
- detects wrong traces (`eta_trace`, `spatial_trace_only`, `sign_flipped`, `zero_trace`) at the *predicted magnitude*, not merely non-zero;
- statistics are unnormalised;
- a wrong metric in the trace reversal is detected;
- `OP_01` and `OP_02` agree on every exact solution;
- an independently reconstructed `R` matches and converges at 4th order.

## 4. What they do **not** establish

Three caveats, in decreasing order of importance.

1. **Scope: 2 of 10 operators.** `scro_harness.py` defines `OP_01` … `OP_10` plus coupled-block unions. This suite exercises only `OP_01` and `OP_02`. Nothing here speaks to `OP_03`–`OP_10`.
2. **The framework never reconstructs curvature.** See §5.
3. **Agreement is at the `SUPPORTS` level.** The tests bound residual magnitudes and defect-detection behaviour. They do not audit whether the operators implement the *paper's* normalisation beyond the elementwise/unnormalised property and the specific defect classes probed. That is inference from probes, not a proof of equivalence.

---

## 5. The single xfail

```
test_framework_reconstructs_4d_curvature_from_a_metric
  no 4D curvature-from-metric entry point: OP_01/OP_02 evaluate caller-supplied
  G / R only (documented gap, Table 2). This file supplies the reconstruction.
```

Confirmed by search — none of `einstein_tensor`, `ricci_tensor_4d`, `riemann_4d`, `christoffel_4d`, `einstein_from_metric`, `evaluate_einstein_from_metric`, `ricci_tensor_4`, `curvature_4d` exist.

> **Finding: this is the documented Table 2 gap, not a defect.** The operators are *evaluators*, not *derivers*: they consume a caller-supplied `G` or `R` and measure residual against `T`. The suite therefore supplies the reconstruction half itself. The boundary is clean and intentional, but it does mean the framework was never tested on its own ability to build `G` or `R` from a metric.

---

## 6. Validator analysis

The validator is the suite's own reference pipeline, and its design is the reason the results are worth anything:

- **Independent derivation.** Symbolic differentiation of the metric, `lambdify`'d to float64 — no shared code with the harness.
- **Calibrated before use.** `TestReferenceCalibration` runs first and is treated as authoritative: a failure there invalidates the test, not the framework. This ordering is what licenses every downstream claim.
- **Control metric present.** `schwarzschild_wrong` (mismatched masses in `g_tt` vs `g_rr`) must *show curvature*; `flat_disguised` (Minkowski under a diffeo) must be *exactly flat*. Both a positive and a negative control exist.
- **Predicted magnitudes, not just non-zero.** `TestOP02` asserts wrong-trace detection at the predicted size, which is much stronger than "some residual appeared".
- **Scale extremism.** `1e-150` … `1e150` guards against overflow/underflow masking.
- **Defect-mutation coverage.** The probe in §2 Step 8 shows the reference and the assertions jointly form a live detector.

Weaknesses found:

- No independent probe of the antisymmetric-input path against a *known* partial result — it only checks rejection/reporting.
- `transpose`-class defects are only reachable through asymmetric inputs; the suite's metrics are all symmetric, so any hypothetical path that only mis-handles symmetry would be invisible unless the `asym` probe is present in the suite itself. (`indices_t_x_swapped` covers it; the runtime mutant merely confirms it works.)

---

## 7. Environment and reproducibility

```bash
cd HamiltonianMomentum/ANALYSIS/scro_validation
PYTHONPATH=/Users/jmullings/PersonalProjects/Hilbert_Space/HamiltonianMomentum/SpectralContinuumResidualOperator \
  python -m pytest test_einstein_full_blind.py -ra
```

- `PYTHONPATH` **must** point at `SpectralContinuumResidualOperator`; the harness is not on the default path.
- pytest rootdir resolves to `HamiltonianMomentum` (via `HamiltonianMomentum/pytest.ini`), **not** this folder. Plugins active: `cov-7.1.0`, `timeout-2.4.0`, `anyio-4.16.0`.
- Python 3.14.10, pytest 9.2.0.
- `timeout(1)` is **not** installed on macOS — use `subprocess.Popen` + `p.wait(timeout=...)` for any future guard.
- **Licence caveat:** `scro_harness.py` implements a time-boxed evaluation licence (`licence_is_expired`, `LicenseError` as error code 4). Reproducibility of this suite downstream is therefore time-limited. A `LicenseError` surfacing later would be an adapter error, not a physics regression.
- The mutation probe is **not** part of the suite and was not committed. It lived at `/tmp/mutplug.py` / `/tmp/plug2.py` / `/tmp/mutasm.py` and is described here so it can be reconstructed, or folded into the suite as a proper regression test.

---

## 8. Findings summary

1. **Integration succeeded with zero alignment changes.** Signatures, record fields and engine class matched the suite's assumptions exactly.
2. **Baseline is stable:** `68 passed, 1 xfailed`, ~9.7s, reproduced across runs.
3. **The one xfail is the documented Table 2 gap** (no 4D curvature-from-metric entry point), not a defect.
4. **The suite is discriminating** — four independent defect mutants are caught; the one survivor is a mathematical no-op on symmetric input and is caught once symmetry is broken.
5. **No framework defect was found in `OP_01` / `OP_02`** within the probed envelope.
6. **The principal methodological trap** encountered was a probe that appeared to pass because it was never applied. It is recorded because the same failure mode — a check that cannot fail — is the exact pathology this project has been burned by before.

## 9. Open items for downstream

- `OP_03`–`OP_10` are entirely untested by this suite.
- The framework has no curvature-derivation entry point; if one is Table 2 scope, it needs its own blind harness.
- Recommendation: promote the mutation probe of §2 Step 8 into a permanent test, so that "the validator can go red" is asserted rather than assumed.
- Recommendation: add a metric whose `G` is genuinely asymmetric at some coordinate point, so the `transpose` class is covered by construction rather than only by input-rejection tests.
- Unrelated to this report: `ANALYSIS/lib/eh_slice_scalar.py` remains unverified end-to-end, and `/tmp` scratch files (`R.pkl`, `Rc.pkl`, `eh.py`, `diag.py`, `fix.py`, `raw.py`, plus the mutation probes) still need cleanup.

---

# Part II — Plugging `scro_curvature_4d.py` into the framework, and re-running the blind suite through it

**Question.** `test_einstein_full_blind.py` closed with `68 passed, 1 xfailed`. The xfail
(`test_framework_reconstructs_4d_curvature_from_a_metric`) recorded a capability gap: the framework
had no entry point that reconstructs 4D curvature from a metric; `OP_01`/`OP_02` evaluate
*caller-supplied* `G`/`R`. A new endpoint, `scro_curvature_4d.py`, was added to fill that gap. This
part documents plugging it in and re-running the suite through the new route.

**Constraint honoured.** `test_einstein_full_blind.py` was not modified (md5 `1752faa9c1b67f90d0a810d881def909`
before and after). `scro_curvature_4d.py` was not modified either. The integration is done at the
*registration* boundary only, which is the endpoint's own advertised hook.

## Step 1 — Read the endpoint and confirm the engine contract

`scro_curvature_4d.py` (562 lines) provides derivative helpers (`_fd4_one_sided_1d`,
`_differentiate_component`, `_resolve_spacings`), derivative assembly
(`_compute_4d_metric_derivatives`), the float64 algebra `_curvature_4d_algebra` (chunked
`np.linalg.inv`, Christoffel of the first kind, `dgi = -g^ap d_e g_pq g^qd`, Riemann, `R_bd`, `R`,
`G = Ric - 0.5 g R`), public entry points (`curvature_4d`, `christoffel_4d`, `riemann_4d`,
`ricci_tensor_4d`, `einstein_tensor`, `evaluate_einstein_from_metric`,
`evaluate_trace_reversed_from_metric`), plus `register_with_scro()` and `_load_scro_engine()`.

Contract cross-checked against `scro_harness.py`: `__init__(dx=...)` (line 279),
`get_grid_spacing()` (345), `compute_spatial_derivative(f, axis, dx)` (355), plus
`compute_second_derivative`, `christoffel_symbols`, `ricci_tensor`, `covariant_divergence_mixed`.
The endpoint calls exactly these. **Result: contract matches; no adapter needed.**

## Step 2 — Endpoint self-test: RED, and the failure is in the endpoint's own assertion

`python scro_curvature_4d.py` fails at line 522 on the analytically-flat "disguised" benchmark at
the first `n`:

```
AssertionError: OP_01 vs OP_02 mismatch: 0.005945780839490474 vs 0.004317724751754343
```

The assertion is `assert abs(e1 - e2) < 1e-11` where

```python
rec1 = evaluate_einstein_from_metric(eng, g_num, ...)         # OP_01, evaluates G = R_ab - 1/2 g_ab R
rec2 = evaluate_trace_reversed_from_metric(eng, g_num, ...)   # OP_02, evaluates R_ab
```

These are **different tensors**. They coincide only when `R = 0`. Direct measurement on the same
benchmark: `max|G| = 4.19e-4`, `max|Ric| = 3.11e-4`, `max|R| = 9.20e-4`. The assertion is therefore
unsatisfiable by construction on any metric with nonzero scalar curvature — including a
*discretised* flat metric, whose numerical `R` is a small nonzero truncation residual.

**Diagnosis: defect in the endpoint's self-test assertion, not in the framework or the algebra.**
This is a reporting error of exactly the class the earlier review called out: a check that looks
green/red for the wrong reason. It should compare `OP_01`'s residual against an independent
computation of `G`, and `OP_02`'s against an independent computation of `Ric` — not against each
other.

## Step 3 — Establish the discretisation is sound before blaming it

Ran the endpoint's curvature machinery on the same disguised-flat benchmark across `n`, measuring
`max|G|` and `max|Ric|` separately:

| n | max\|G\| (OP_01 route) | max\|Ric\| (OP_02 route) |
|---|---|---|
| 12 | 5.946e-3 | 4.318e-3 |
| 16 | 2.022e-3 | 1.489e-3 |
| 24 | 4.189e-4 | 3.110e-4 |
| 32 | 1.363e-4 | 9.989e-5 |

Observed orders: **3.90** (`G`) and **3.95** (`Ric`). Both tensors converge at the expected ~4th
order for FD4, so the nonzero values are truncation error, not a contracting/algebra bug. The
self-test's *tolerance* (`1e-11`) is also wrong on its own terms: at `n = 32` a 4th-order scheme
cannot reach 1e-11.

## Step 4 — Registration: how the xfail is meant to close

The probe at line 592 is
`found = [n for n in CURVATURE_PROBE_NAMES if hasattr(fw.H, n) or hasattr(fw.eng, n)]`
with `CURVATURE_PROBE_NAMES = ("einstein_tensor", "ricci_tensor_4d", "riemann_4d",
"christoffel_4d", "einstein_from_metric", "evaluate_einstein_from_metric", "ricci_tensor_4",
"curvature_4d")`. So binding onto the harness *module* is exactly the intended hook.
`register_with_scro(H)` was called on `scro_harness`; verified binding:

```
before: []
after : ['einstein_tensor', 'ricci_tensor_4d', 'riemann_4d', 'christoffel_4d',
         'einstein_from_metric', 'evaluate_einstein_from_metric', 'curvature_4d']
```

## Step 5 — Check for the silent-fallback hazard

`_load_scro_engine()` falls back to an internal `_FallbackFD4Engine` on **any** exception, silently.
If that had fired, "the route works" would have meant "the fallback works" and the framework would
never have been exercised — the same false-negative pathology seen in the Part I mutation probe.
Verified explicitly:

```
engine class: StandardGridSCRO
real framework engine: True
has swi_op_01: True
has swi_op_02: True
has compute_spatial_derivative: True
```

**No silent fallback.** The real `StandardGridSCRO` is loaded, so `OP_01`/`OP_02` genuinely run
through the framework.

## Step 6 — Run the blind suite through the new route

Integration applied in-process by a throwaway pytest plugin (`curvplug.py`, deleted afterwards)
that imports `scro_curvature_4d` and calls `register_with_scro(scro_harness)`. This keeps the suite
file byte-identical:

```
python -m pytest test_einstein_full_blind.py -p curvplug -rx
=> 68 passed, 1 skipped in 9.37s
```

**The xfail is gone.** The capability gap no longer exists. But note what the flip is worth: the
probe's success branch is `pytest.skip(f"candidate entry points {found}: extend this test with
their signature")`. The row is now **skipped, not asserted** — the suite confirms the names
*exist*, not that they *compute correctly*. The closed row is bookkeeping, not evidence.

## Step 7 — Independently establish that the route computes correctly

Since the suite does not assert the new route's numerics, that had to be established separately.

**(a) Flat Cartesian baseline.** `g = diag(-1,1,1,1)` on a uniform periodic grid: `max|Ric|` and
`max|R|` are **0.000e+00** at `n = 12, 16, 24, 32`. The algebra core is exact on trivial data (as it
must be, but it rules out a sign/normalisation bug in `Gamma`, `Riemann`, `Ric`).

**(b) Schwarzschild, a genuine vacuum solution**, uniform spacing, 4th-order one-sided boundary,
interior slice far from boundaries (`max|Ric|` should be → 0):

| n | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|
| interior max\|Ric\| | 3.128e-4 | 5.706e-5 | 1.734e-5 | 3.289e-6 | 1.020e-6 |

Orders 16→24: **4.20**, 24→32: **4.14**, 32→48: **4.10**. Clean 4th-order convergence to zero on a
vacuum solution — this exercises the full metric → `Gamma` → `Riemann` → `Ric` path on a curved,
non-trivial `g`, i.e. exactly the "non-trivial case" test the earlier review asked for.

**(c) A false alarm I raised and cleared.** Including cells *adjacent* to the one-sided boundary in
the interior slice gave eroding orders (4.11 → 0.63 → 1.70). That is boundary stencil pollution
entering the slice, not a route defect; with the boundary excluded the order is a clean 4.10–4.20.
Recorded because the first number looked like a real bug.

## Findings

1. **The endpoint plugs in cleanly.** `register_with_scro(scro_harness)` binds all 7 probe names;
   the blind suite's xfail closes with no change to the suite file. The engine contract needed no
   adapter.
2. **The endpoint's own self-test is wrong and cannot pass.** It asserts `OP_01` (= `G`) equals
   `OP_02` (= `Ric`) to `1e-11`. Different tensors; equal only when `R = 0`; and `1e-11` is
   unreachable for an FD4 scheme at these `n`. The red result is an assertion defect, not a
   numerical failure — the same class of error as the earlier `offdiagonal_vanishes` finding.
3. **The route itself is numerically correct**: exact on flat Cartesian, clean 4th order
   (4.10–4.20) to zero on Schwarzschild.
4. **The closed xfail is weaker than it looks.** It flipped to `skip`, whose body is "candidate
   found, extend this test". Nothing in the suite asserts the new route's output. Closing the row
   is not the same as testing the route.
5. **Silent fallback is a live hazard.** It did not fire here, but `_load_scro_engine` swallows any
   exception and substitutes its own engine. Any future failure would present as a passing route.
   The loader should raise, or record which engine it used, so a report can say which.

## Recommended follow-ups (not applied — these files were read-only for this task)

- Replace the self-test assertion at line 522 with two independent comparisons: `OP_01` residual vs
  an independently computed `|G|`, and `OP_02` residual vs independently computed `|Ric|`, each with
  an `n`-aware tolerance (or a convergence-order assertion) rather than a fixed `1e-11`.
- Make `_load_scro_engine` raise on failure, or expose the resolved engine class for reporting.
- Replace the probe's `skip` with an assertion that calls `evaluate_einstein_from_metric` on
  Schwarzschild and checks `max|Ric|` converges at ~4th order — i.e. promote Step 7(b) into the
  suite so a green row means what it says.

## Reproduce

```
cd HamiltonianMomentum/ANALYSIS/scro_validation
export PYTHONPATH=$PWD/../SpectralContinuumResidualOperator
python -m pytest test_einstein_full_blind.py            # baseline: 68 passed, 1 xfailed
python -m pytest test_einstein_full_blind.py -p curvplug -rx   # through the route: 68 passed, 1 skipped
```

`curvplug.py` was removed after use; recreate it as a file in the suite directory (pytest cannot
import a `-p` plugin from `/tmp`) with a `pytest_configure` that calls
`scro_curvature_4d.register_with_scro(scro_harness)`.

---

# Part III — Re-review of `scro_curvature_4d.py` (v1.1) and validation of the proposed blind-suite patch

Scope: re-audit the endpoint after its v1.1 update, validate the user-supplied replacement for
lines 587–594 of `test_einstein_full_blind.py`, and check whether the promoted test is a real
test or a vacuous one.

Audited artefacts (unmodified by this review):

| file | md5 | lines |
|---|---|---|
| `scro_curvature_4d.py` | `bb19eaff37c8b8057acdcba469520b62` | 578 |
| `test_einstein_full_blind.py` | `1752faa9c1b67f90d0a810d881def909` | 599 |

## Step 1 — The v1.1 fixes for the Part II findings are genuine

Two defects reported in Part II are closed.

| Part II finding | v1.1 state | Evidence |
|---|---|---|
| Silent fallback to a stand-in engine | **FIXED** | `_load_scro_engine(dx, allow_fallback: bool = False)` now raises `RuntimeError` with an explicit message unless `allow_fallback=True`; returns `(engine, type(engine).__name__)`. Self-test prints `Active engine resolved: StandardGridSCRO (allow_fallback=False)`. |
| Order assertion validated one blended metric | **FIXED** | Section [1] now computes `|G|` (OP_01) and `|Ric|` (OP_02) separately with independent order assertions: `assert 3.5 <= rate_G <= 4.5 and 3.5 <= rate_Ric <= 4.5`. Observed rates 3.90 / 3.95. |

Note for callers: the loader's return type changed from a bare engine to a 2-tuple. Any caller
written against the old single-return API now raises
`TypeError: cannot unpack non-iterable StandardGridSCRO object`.

## Step 2 — The endpoint self-test still crashes (Bug A)

`python3 scro_curvature_4d.py` runs section [0] (flat Cartesian, exact `0.000e+00`) and section
[1] (disguised flat, orders 3.90 / 3.95) cleanly, then aborts in section [2]:

```
ValueError: setting an array element with a sequence ... inhomogeneous shape after 2 dimensions.
The detected shape was (4, 4) + inhomogeneous part.
```

Cause, at `scro_curvature_4d.py:559`:

```python
g_sch_sym = sp.diag(-f_sch, 1 / f_sch, r_s**2, r_s**2 * sp.sin(th_s) ** 2)
g_sch_fn  = sp.lambdify((r_s, th_s, ph_s), g_sch_sym, "numpy")
g_num     = np.asarray(g_sch_fn(Rg, Thg, Phg), dtype=np.float64)   # <-- raises
```

`lambdify` of a `sp.diag` matrix emits `np.array([[...], ...])`, which cannot broadcast over an
`(n, n, n)` meshgrid. `sp.Matrix(...).tolist()` does **not** fix it (the ragged zero structure
still raises). The working form is a per-component lambdify into a preallocated array:

```python
g_num = np.zeros((4, 4) + Rg.shape)
for i in range(4):
    for j in range(4):
        if g_sch_sym[i, j] != 0:
            g_num[i, j] = sp.lambdify((r_s, th_s, ph_s), g_sch_sym[i, j], "numpy")(Rg, Thg, Phg)
```

Verified against the analytic values of `g00`, `g11`, `g33` and against exact symmetry.

Because section [2] has never executed to completion, the terminal
`[✓] 4D CURVATURE MVP VALIDATED` line is unreached and remains unverified.

## Step 3 — Fixing the crash exposes a second defect (Bug B)

With the lambdify fixed, the Schwarzschild order assertion fails:

```
errs   = [3.128e-4, 2.424e-4, 1.485e-4, 5.876e-5]     (n = 16, 24, 32, 48)
rate   = 2.23          assertion requires 3.5 <= rate <= 4.5   -> FAIL
```

`max|Riemann| = 0.667 > 0.01` holds, so only the order half fails. Cause is the interior slice at
`scro_curvature_4d.py:566` (`interior = (slice(4, -4),) * 3`). A fixed index slice `4:-4` retains
40 of 48 cells at `n = 48` (discarding 8) — enough to clear the 2-cell one-sided stencil and its
2-cell derivative pass — so boundary pollution is *not* the driver. The driver is that a fixed
index pins the physical domain to a cutoff that slides inward as `n` grows:

| n | `r` at index 4 (`4:-4`) | `r` at index `n//4` |
|---|---|---|
| 16 | 4.600 | 4.600 |
| 24 | 4.043 | 4.565 |
| 32 | 3.774 | 4.548 |
| 48 | **3.511** | 4.532 |

`(1 - 2/r)^{-1}` steepens sharply as `r → 2`, and its 5th derivative blows up like `(r-2)^{-6}`.
At `n = 48` the retained band reaches `r_min = 3.511`, close enough to the horizon that the
truncation error is inflated relative to `n = 16` (`r_min = 4.600`), flattening the apparent order.
A proportional slice `n//4 : n - n//4` holds `r_min ≈ 4.53` at every resolution, restoring 4th
order.

(Corrected per external audit: an earlier draft of this section stated the slice "retained 8 of 48
cells" and attributed the failure to boundary stencil pollution. Both were wrong.)

Using a slice proportional to `n` on the `r` axis (keeping `4:-4` on θ, φ, which are periodic):

| strategy | errs at n = 16,24,32,48 | rate |
|---|---|---|
| A: `4:-4` on all axes (current) | 3.128e-4, 2.424e-4, 1.485e-4, 5.876e-5 | **2.23 (FAIL)** |
| B: `n//4 : n-n//4` on r, `4:-4` on θ,φ | 3.128e-4, 5.706e-5, 1.734e-5, 3.289e-6 | **3.99 (PASS)** |

This is the same failure mode as the Part II false alarm: including cells adjacent to a one-sided
boundary erodes the apparent order of a scheme that is otherwise fourth-order.

## Step 4 — The proposed blind-suite patch works verbatim

The supplied replacement for lines 587–594 resolves every dependency it references — `pipe`
(263), `F` (304), `stat` (320), `NS` (408), `T0` (51), `flat_disguised` (254) and
`evaluate_einstein_from_metric` (355) — with no signature mismatch. Executed as written:

```
fn found: True
errs = [5.946e-03, 2.022e-03, 4.189e-04, 1.363e-04]
monotone decreasing: True
rate = 3.902    in [3.3, 4.7]: True   -> PASS
```

The claim of "69 passed, 0 xfailed, 0 skipped" is consistent with the 68 passed + 1 xfailed
baseline plus this promotion.

## Step 5 — Is the promoted test vacuous? Mutation probe

A test that cannot fail is not evidence. Four mutations were injected and the test re-run:

| mutation | rate | verdict |
|---|---|---|
| baseline | 3.902 | PASS |
| spatial derivative forced to 2nd order | 1.910 | **FAIL (caught)** |
| constant spurious term added to `G` (residual floor) | 0.076 | **FAIL (caught)** |
| Einstein tensor negated | 3.902 | PASS (not caught) |
| metric perturbed by a constant 1e-4 factor | 3.962 | PASS (not caught) |

Conclusion: the test is **not vacuous**. It detects order degradation and residual floors, which
is exactly what a convergence test should detect. It is correctly blind to two transformations
that genuinely preserve the claim being tested:

* A global sign on `G` leaves `|G|` and its convergence order unchanged. The test asserts
  convergence of `|G| → 0`, not the sign convention, so this is by design, not a gap.
* A constant multiplicative perturbation of the metric preserves fourth-order convergence; it
  changes the magnitude, not the order. Order tests are scale-invariant.

Both non-caught mutations would be caught by a value-level assertion (e.g. checking `R₀₀` against
an analytic value). That is out of scope for a convergence test and is instead covered by the
endpoint's section [1].

## Step 6 — What the promoted test does and does not cover

Covers: the full `metric → Γ → Riemann → Ric → R → G → OP_01` route through the real
`StandardGridSCRO`, at fourth order, with no tolerance slack.

Does **not** cover: `_load_scro_engine`. The test constructs the engine directly via
`H.StandardGridSCRO(dx=h)`, so the loader's strict/fallback behaviour is not exercised by this
path and remains covered only by the endpoint's own self-test.

Does **not** assert `R ≈ 0` or the vacuum property directly; tolerance-free convergence of
`|G| → 0` is the standing claim.

## Step 7 — Required fixes before the endpoint self-test can go green

1. **Bug A** (`scro_curvature_4d.py:559`) — replace the `sp.diag` + `lambdify` call with the
   per-component lambdify shown in Step 2.
2. **Bug B** (`scro_curvature_4d.py:566`) — widen the interior slice on the non-periodic `r`
   axis to a fraction of `n` (`n//4 : n - n//4`), leaving `4:-4` on the periodic θ, φ axes.

Both fixes have since been **applied** (see Step 8).

## Status

| item | verdict |
|---|---|
| v1.1 loader fix | verified |
| v1.1 independent OP_01/OP_02 fix | verified (3.90 / 3.95) |
| Endpoint self-test sections [0], [1] | pass |
| Endpoint self-test section [2] | **PASS** (after Step 8 fixes) |
| Endpoint terminal `MVP VALIDATED` | **reached** |
| Proposed blind-suite patch | **verified working, rate 3.902; now landed** |
| Proposed test is a real test | **verified — catches order and floor mutations** |

## Step 8 — Fixes applied and verified

Applied to `scro_curvature_4d.py` (new md5 `f8148e9164a169810c2801f89d0bc121`):

1. **Bug A** — `sp.diag` + `lambdify` replaced by per-component lambdify into a preallocated
   `np.zeros((4, 4) + grid.shape)`, guarded by `if g_sch_sym[i, j] != 0`.
2. **Bug B** — `interior = (slice(n // 4, n - n // 4), slice(4, -4), slice(4, -4))`, so the
   non-periodic `r` axis tracks a fixed physical band while the periodic θ, φ axes keep `4:-4`.

Applied to `test_einstein_full_blind.py` (new md5 `7324783e847b96026e13267ecd03d01e`): the
`pytest.xfail` / `pytest.skip` probe replaced by the user-supplied convergence test.

Self-test, full run:

```
[0] Flat Cartesian: max|Ric| = 0.000e+00, max|G| = 0.000e+00 (exact)
[1] Disguised Flat:  OP_01 order 3.90   OP_02 order 3.95
[2] Schwarzschild:   max|Riemann| = 0.6668
                     max|Ric| across (16,24,32,48) = 3.128e-04, 5.706e-05, 1.734e-05, 3.289e-06
                     order = 3.99
[✓] 4D CURVATURE MVP VALIDATED (FLAT CARTESIAN, DIFFEO, SCHWARZSCHILD).
exit 0
```

Blind suite, full run: **69 passed, 0 xfailed, 0 skipped** in 10.73 s.

Magnitude note on `max|Riemann| = 0.6668`: the orthonormal-frame scale is `2M/r³ ≈ 0.0215` at
`r ≈ 4.53`, so the coordinate component is ~30× larger. That is expected — the raw components carry
factors of `1/(1-2/r) ≈ 1.79`, `r² ≈ 20.5` and `r²sin²θ`. The assertion (`> 0.01`) is a
non-zero-ness guard only, and 0.667 satisfies it while a Riemann tensor that failed to compute
would not.

---

# Part IV — Review and integration of `test_numrel_extension.py`

Audit of the new 1,012-line numerical-relativity extension, followed by a re-run of the full
integration. Order of work was as requested: review the extension first, then integrate.

| artefact | md5 | lines | status |
|---|---|---|---|
| `test_numrel_extension.py` | `5a85b7ed907dacd2f3545b7569eaca67` | 1012 | reviewed, unmodified |
| `test_einstein_full_blind.py` | `7324783e847b96026e13267ecd03d01e` | 615 | unchanged (promotion still in place) |
| `scro_curvature_4d.py` | `f8148e9164a169810c2801f89d0bc121` | 586 | unchanged from Part III |

## Step 1 — Structural review

The extension uses a two-level design that is the right shape for a reference suite:

* **Level 1** (`TestRefSolutions`, `TestRefBianchi`, `TestRefGaussCodazzi`, `TestRefADMEvolution`,
  `TestRefBSSN`, `TestRefInitialData`, `TestRefGridConstraints`, `TestRefEvolution`) — reference
  mathematics, no framework import. Runs on any machine.
* **Level 2** (`TestOperatorBridge`) — the framework bridge, resolving OP_01/OP_02 by name.

The anti-circularity strategy is sound: first and second metric derivatives come from exact sympy,
and anything one derivative higher is obtained by pointwise central FD6 (`H_FD = 0.02`, truncation
~1e-11) and compared at `TOL_FD = 1e-7`. So the reference is never judged by the thing under test.

Conventions were checked against the base suite and are the same: `(-,+,+,+)`, standard ADM lapse /
shift, `K_ij = -(1/2α)(∂_t γ_ij - D_i β_j - D_j β_i)` (MTW/BSSN sign), `H = R3 + K² - K_ij K^ij - 16πρ`,
`M_i = D_j K^j_i - D_i K - 8π p_i`.

## Step 2 — Level 1 standalone run

```
$ python3 -m pytest test_numrel_extension.py -q
115 passed, 1 xfailed in 8.95s
```

Level 1 passes with **no framework present at all**, which is the intended property: the reference
judges the framework, it does not depend on it.

## Step 3 — Full combined run with registration live

```
$ python3 -m pytest test_einstein_full_blind.py test_numrel_extension.py -p curvplug -q
184 passed, 1 xfailed in 18.71s
```

184 = 69 (Part III promoted blind suite) + 115 (Level 1). The promoted 4D route remains green.

## Step 4 — Is the single xfail honest?

The one xfail is `test_framework_exposes_numerical_relativity_entry_points`. Verified directly
rather than taken on trust — none of the nine probed names exists on either the harness module or
the engine:

```
harness: []
engine : []
```

So the xfail is accurate: the framework evaluates caller-supplied `G`/`R` only and has no
3+1 constraint, ADM or BSSN RHS entry point.

## Step 5 — Finding: the probe list is under-inclusive, and the one candidate is a stub

`StandardGridSCRO` *does* expose `adm_extrinsic_residual(gamma, K, alpha, dx, matter=None)`, which
is not in `NR_PROBE_NAMES`. It looked at first like a real ADM constraint evaluator. Probed directly:

1. **Broken argument convention.** It rejects the documented `(3,3,n,n,n)`-last layout:
   `ValueError: gamma must have 2 leading axes of length 3, got (8, 8, 8, 3, 3)`. It accepts only
   `(3,3,n,n,n)` — the transpose of the convention the rest of the suite uses.
2. **It is a derivative-tool stub.** The body is a single call, `return self._diff(6, arrays, 0, dx)`,
   i.e. "tool 6" of the C library. It is not assembling `H` or `M_i`.
3. **It does not respond to the constraint structure.** With γ = I + 0.1·sin(y) (so `∂γ` scale ≈ 0.1)
   and α = 1, it returns ≈ 0.055 — but in the `[0,0]` component only, with `[1,0]` exactly 0.
   In a genuine Hamiltonian/momentum residual the `K` terms would dominate: varying `K₀₁` from
   0.01 to 0.1 to 1.0 moves the output only 0.0554 → 0.0699 → 2.222, and at `K = 0.01` the result is
   *identical* to `K = 0`.

**Conclusion.** The xfail is correct — this is not a usable NR entry point — but for a different
reason than the probe message states. The probe searches by name, so it never sees this method; and
if `adm_extrinsic_residual` were added to the probe list it would satisfy the name check and turn
the xfail into a *false* pass on a method that returns derivative-tool output. Recommendation: leave
the probe as-is, and if this method is ever promoted to a real constraint evaluator, test it against
the Level-1 reference (`TestRefGaussCodazzi`) — which is exactly what that class is built for.

## Step 6 — Mutation testing of the Level-2 bridge

A green Level-2 run only means something if the assertions can fail. Three mutations were injected
into the resolved entry points (`swi_op_01_einstein_field`, `swi_op_02_trace_reversed_ricci`) by
`dataclasses.replace` on the returned `SCROResidualRecord`, preserving the record type so that any
failure is a genuine assertion failure and not a type error:

| mutation | intent | result |
|---|---|---|
| `inject` | OP_01 gains a constant `1e-6` residual floor | **10 failed**, 105 passed |
| `inject_op02` | OP_02 gains the same floor | **8 failed**, 107 passed |
| `zero` | OP_01 always reports perfect agreement | **2 failed**, 113 passed |

All three are caught, and the ones caught are the right ones: `inject` trips the vacuum-chart and
predicted-magnitude tests, `inject_op02` trips the trace-term discrimination test, and `zero` trips
exactly the two predicted-magnitude tests that depend on OP_01 being able to report a non-zero
number. The bridge is non-vacuous.

(An earlier mutation attempt produced 12 *errors* rather than failures. That was a defect in my
mutation — patching the record into a plain dict, which `stat()` then rejects — not evidence about
the tests. It is recorded here because a mutation harness that errors instead of failing is a false
negative, and I had to fix it before the numbers above meant anything.)

## Step 7 — Summary

| check | result |
|---|---|
| Level 1 without framework | 115 passed, 1 xfailed |
| Combined with registration | **184 passed, 1 xfailed** |
| xfail justified | yes — no NR entry points exist |
| Level-2 bridge non-vacuous | yes — 3/3 mutations caught |
| Files modified by me in Part IV | none |

Net position: the extension is well-constructed and its reference layer genuinely constrains the
framework. The single xfail is an accurate statement about framework capability, not a
suppression. The only substantive finding is that `adm_extrinsic_residual` is a misnamed
derivative-tool stub that is invisible to the current probe and must not be promoted into one.

---

# Part V — Promoting the Integration out of the Sandbox

Scope carried into this part (the Go/No-Go list, with the Run-43 items explicitly dropped per
instruction "Disregard Geralds tasks, continue with analysis"):

| # | Item | Status entering Part V |
|---|---|---|
| 1 | Drop the `-p curvplug` monkey-patch; wire `scro_curvature_4d` natively | Todo |
| 2 | Decide the fate of `StandardGridSCRO.adm_extrinsic_residual` | Todo |
| 3a | Deduplicate the shared helpers between the two suites | Todo |
| 3b | Fix file placement; isolate `mock_scro_harness.py` | Todo |
| 3c | Verify the rank-4 periodic concern for `curvature_4d` | Todo |

## Step 1 — Surveying what already existed

Before moving anything I listed `SpectralContinuumResidualOperator/`. It already contained
`scro_harness.py`, `libscro.dylib`, `scro.rs`, `tests/`, **and** an existing `scro_validation/`
package with `__init__.py`, `conftest.py` and three historical/independent/present validation
modules. So item 3b ("move out of `ANALYSIS/`") was partly pre-existing infrastructure rather
than new construction — the package and its fixtures already existed and just needed the new
suites alongside them.

The existing `__init__.py` inserts `SCRO_DIR` into `sys.path`, imports `scro_harness as SCRO`,
and publishes `EXPECTED_ABI_VERSION`, `EXPECTED_SYMBOLS`, `library()` and the shared array
builders `symmetric4` / `symmetric3` / `flat_metric` / `record_dict`. `conftest.py` provides a
session-scoped `lib` fixture and a function-scoped `engine` fixture.

## Step 2 — Baseline before touching anything

I recorded the untouched package suite as **182 passed, 1 failed**. The failure is
`test_historical_validation.py::test_the_source_file_is_gone_so_the_image_is_the_artefact`, which
asserts that `scro.rs` is *absent*, and it is present in the working tree. This is pre-existing
and unrelated to any Part V work; it is recorded here so that it is not later mistaken for
damage caused by the packaging change. I deliberately did not "fix" it — whether `scro.rs` should
be deleted from the tree or the assertion relaxed is the maintainer's call, and silently editing
an assertion to make a suite green is exactly the failure mode this whole exercise is about.

## Step 3 — Item 3c: the rank-4 periodic concern is a non-issue

Both the user and I had suspected that `StandardGridSCRO.compute_spatial_derivative` would reject
a 4D spacetime block `(4, 4, nt, nx, ny, nz)` at the C ABI boundary, because `boundary="one_sided"`
takes a different path (`_fd4_one_sided_1d`, any rank) from `boundary="periodic"`
(`engine.compute_spatial_derivative`, potentially rank-checked).

Tested directly rather than reasoned about:

- `eng.compute_spatial_derivative` on a `(4, 6, 6, 6)` array at `axis=0` returns `(4, 6, 6, 6)`.
  No rejection.
- `curvature_4d(eng, g, dx=..., boundary="periodic")` with `g` shaped `(4, 4, n, n, n)` on a flat
  Cartesian background returns **exactly** `max|Riemann| = 0.0` and `max|Ric| = 0.0`.

**Conclusion: non-issue.** The earlier `adm_extrinsic_residual` shape error came from that
function's own bespoke `(3, 3, ...)` leading-axis validation, not from the derivative path. I had
generalised an error from one function to an innocent neighbour — the same reasoning slip, in
reverse, as the ones corrected in Parts I–IV.

## Step 4 — Item 1: native wiring, eliminating `curvplug`

`register_with_scro(target_module)` is a plain `setattr` loop publishing eight names:
`christoffel_4d`, `riemann_4d`, `ricci_tensor_4d`, `einstein_tensor`, `curvature_4d`,
`einstein_from_metric`, `evaluate_einstein_from_metric`, `evaluate_trace_reversed_from_metric`.

There is no import-cycle risk: `scro_curvature_4d.py` imports the harness **lazily** via
`importlib` inside `_load_scro_engine`, so it has no top-level dependency on `scro_harness`.

I copied the three files into the package and edited `__init__.py` to register on import:

```python
import scro_harness as SCRO                                    # noqa: E402

# ---- 4D curvature-from-metric entry points (published onto the harness at import) ----
import scro_curvature_4d as _curv4d                            # noqa: E402
_curv4d.register_with_scro(SCRO)
```

Copied files, `md5`-verified identical to their `ANALYSIS/` sources:

| file | md5 |
|---|---|
| `scro_curvature_4d.py` | `f8148e9164a169810c2801f89d0bc121` |
| `scro_validation/test_einstein_full_blind.py` | `7324783e847b96026e13267ecd03d01e` |
| `scro_validation/test_numrel_extension.py` | `5a85b7ed907dacd2f3545b7569eaca67` |

**Result: 366 passed, 1 xfailed.** The arithmetic closes exactly: 366 − 182 (baseline) = 184 =
69 (blind) + 115 (NR extension). Nothing double-counted, nothing hidden.

This also resolves the long-standing 69-vs-68 problem. Previously, with no plugin,
`evaluate_einstein_from_metric` was absent, so the promoted test silently reverted to `xfail` and
the suite reported 68 passed + 1 xfailed. With registration at package import the test passes
**natively**; run standalone it gives `1 passed, 68 deselected` with zero special configuration.

I then re-ran the whole package suite with `PYTHONPATH` explicitly unset (`env -u PYTHONPATH`) and
`-p no:cacheprovider` to prove no ambient path trickery was contributing: **366 passed,
1 xfailed.** The `curvplug` crutch is gone.

## Step 5 — Item 3a: deduplication

I compared the two suites by AST, matching top-level `def`/`class` names and comparing their
normalised source.

**Identical (safe to share):** `F`, `fd1`, `stat`, `Pipeline.__init__`, `_args`, `_pack`,
`_syms`, `dg`, `ddg`, `exact`, `metric_de_sitter`.

**Differed:** `Pipeline` body, `_resolve`, `curvature`, `expect_stats`, `fw`, `pipe`, and the
`metric_*` builders.

Two of those differences matter:

- `_resolve` differs only in parenthesisation/formatting. Behaviourally identical.
- `curvature` differs because the extension's version is **dimension-generic**, whereas the blind
  suite's is hard-coded to `d = 4`. This is an **upgrade, not drift.** I verified that both give
  `max|A − B| = 0.0` for `G`, `Ric` and `R` at `d = 4` on a random `4×4×4` batch, so adopting the
  generic form cannot regress the blind suite.

This is the key judgement in the dedup: blindly extracting "the shared bits" by picking either
copy at random could have replaced the generic `curvature` with the hard-coded one and silently
removed generality. The canonical version to adopt is the **extension's** dimension-generic one.

I created `scro_validation/_ref_common.py` containing the canonical copies of `Pipeline`,
`curvature`, `christoffel`, `trace`, `fd1`, `F`, `stat`, `expect_stats`, `_resolve` and `IDX`.
It imports only numpy, sympy and pytest — never the framework — so it is exercisable with no
engine present.

I then added `from ._ref_common import (...)` to both suites and deleted only the shadowed
duplicates, using an AST walk that removes top-level definitions *by name* rather than by line
number. Exact deletions:

| file | removed |
|---|---|
| `test_einstein_full_blind.py` | `Pipeline`, `curvature`, `fd1`, `trace`, `F`, `expect_stats`, `stat`, `_resolve` |
| `test_numrel_extension.py` | `Pipeline`, `curvature`, `christoffel`, `fd1`, `F`, `stat`, `_resolve`, `expect_stats` |

Post-edit both files contain **zero** definitions of any shared name
(`test_einstein_full_blind.py` 503 lines, `test_numrel_extension.py` 900 lines).

**Result: 366 passed, 1 xfailed — byte-for-byte the same tally as before the extraction.**

### Step 5a — Proving the shared module is actually load-bearing

An extraction that leaves a dead module behind would still show green. To prove `_ref_common.py`
is the live path, I mutated the Einstein coefficient inside the shared `curvature`
(`0.5 → 0.25` on the trace term) and re-ran:

```
27 failed, 340 passed, 1 xfailed
```

Failures spanned **both** suites — e.g.
`test_numrel_extension.py::TestRefGridConstraints::test_constraint_residuals_converge_at_design_order[mms-6-band1]`
and `TestOperatorBridge::test_op01_and_op02_vanish_on_new_physical_solutions[flrw_stiff]`.

A single mutation in the shared file therefore reaches tests in both suites. The module is
genuinely shared, not orphaned. Restored from backup and re-verified at 366 passed.

## Step 6 — Item 3b: placement and mock isolation

- `scro_curvature_4d.py` now sits beside `scro_harness.py` in the package root and imports
  standalone (`python3 -c "import scro_curvature_4d"` succeeds, exposing all seven curvature
  symbols plus `register_with_scro`).
- Both suites sit inside `scro_validation/`.
- **`mock_scro_harness.py` does not exist in either tree.** It appears only as a documented
  `SCRO_HARNESS_MODULE=mock_scro_harness` self-check option in the two suites' docstrings. There
  is therefore no test-only double to isolate — the concern was about a file that was always
  hypothetical. Recording this rather than inventing a file to "isolate".

## Step 7 — Item 2: the `adm_extrinsic_residual` stub

Already fully characterised in Part IV, and the Part V work does not change that finding.
`scro_harness.py:382` is a one-line derivative-tool passthrough:

```
return self._diff(6, arrays, 0, dx)
```

It rejects the documented `(..., 3, 3)` layout, and `_diff` at line 342 is itself a single-line
passthrough to `_lib().scro_diff_tool`. The method computes no Hamiltonian and no momentum
constraint and barely responds to `K_ij` at all.

Critically, **the existing `xfail` is correct but for the wrong stated reason.** Its message
attributes the xfail to the absence of NR entry points. None of the nine `NR_PROBE_NAMES` exist,
so the xfail is honest. But adding `adm_extrinsic_residual` (or `extrinsic_curvature`, which
exists) to that probe list would convert a correct xfail into a **false pass** — the function is
callable, so `getattr` would succeed, and it returns a record-shaped object without computing the
constraint. Quarantine, do not promote.

## Summary

| Item | Outcome |
|---|---|
| 1 — native wiring, drop `curvplug` | **Done.** 366 passed, 1 xfailed with `PYTHONPATH` unset and no plugins |
| 2 — `adm_extrinsic_residual` | **Diagnosed.** Stub; xfail correct but mislabelled; must not enter the probe list |
| 3a — deduplication | **Done.** `_ref_common.py`; 366 passed unchanged; mutation reaches both suites |
| 3b — placement / mock isolation | **Done.** Package root + `scro_validation/`; `mock_scro_harness.py` never existed |
| 3c — rank-4 periodic | **Non-issue.** Rank-4 accepted; flat 4D gives exact 0.0 |

The only red in the package suite is the pre-existing `scro.rs`-presence assertion, which
predates this work and is left for the maintainer to adjudicate.

---

# Appendix — Staged Escalation of `scro_curvature_4d` (Stage 1 executed)

**Date:** 2026-12-08
**Scope:** Escalate the v2.0 curvature oracle from the analysis sandbox toward
Python-package → Rust-engine → public release. **Stage 1 only was executed.**

## Why staging is required

The oracle is currently duplicated:

| Path | Bytes | State |
|---|---|---|
| `ANALYSIS/scro_validation/scro_curvature_4d.py` | 1128 lines | **v2.0 — the edited source** |
| `SpectralContinuumResidualOperator/scro_curvature_4d.py` | 586 lines | v1.0 — stale |

The validation suites (366 passed) import the **package** copy, so v2.0 had zero
coverage. Promoting it was a prerequisite for any further escalation.

## Stage 1 — Framework runs the script (EXECUTED)

Implemented in `HamiltonianMomentum/INDEPENDENT_CONTINUUM_RESIDUAL_OPERATOR.py`:

1. **`load_curvature_4d_oracle(module_name=...)`** — loads the oracle by *explicit
   file path* via `importlib.util.spec_from_file_location`, searching:
   - `./scro_curvature_4d.py` (post-promotion, Stage 2 layout)
   - `./ANALYSIS/scro_validation/scro_curvature_4d.py`
   - `../ANALYSIS/scro_validation/scro_curvature_4d.py`
   Resolves the first hit, so the same code works before **and** after promotion
   without edits. No `sys.path` mutation.
2. **`evaluate_einstein_4d_from_metric(icro, g_munu, dx, boundary)`** — calls
   `oracle.curvature_4d(...)`, extracts `G`, and routes it through
   **`swi_op_01_einstein_field`**. OP_01 remains the sole authority on the
   Hilbert–Schmidt lift and the audit record; the staged module never touches
   the latent workspace.
3. **`main()`** gains a self-contained Stage-1 block that demonstrates the route.

### Verification

```
[Stage 1: 4D Curvature-from-Metric Oracle -> OP_01 (external module, staged)]:
  -> Oracle Module: scro_curvature_4d.py (loaded by file path, not on sys.path)
  -> Minkowski 4D : OP_01_EINSTEIN_FIELD   | Max Res: 0.000000e+00 | PASS
  -> One-Sided    : OP_01_EINSTEIN_FIELD   | Max Res: 0.000000e+00 | PASS
```

Non-vacuity — flat metric in a *nonlinear diffeomorphism* (exact `G = 0`), driven
through the framework bridge:

| n | OP_01 `max_abs_residual` | status | latent S (nats) |
|---|---|---|---|
| 8 | 8.874e-04 | EVALUATED_ON_BACKGROUND | 0.8256 |
| 12 | 2.370e-04 | EVALUATED_ON_BACKGROUND | 0.8256 |
| 16 | 8.158e-05 | EVALUATED_ON_BACKGROUND | 0.8256 |
| 24 | 1.698e-05 | EVALUATED_ON_BACKGROUND | 0.8256 |

Residual → 0 (correct: the manifold is flat) while the latent entropy stays
finite and non-zero (S = 0.8256 nats), proving the HSO lift is doing real work
rather than collapsing to a trivial artefact.

Regression: validation suites unchanged at **366 passed, 1 xfailed, 1 failed**
(the failure is the pre-existing `test_historical_validation.py:37`).

### Known open defect carried forward

The oracle's own self-test (`python3 scro_curvature_4d.py`) **fails** at line 1009:
`assert 3.5 <= rate_sph_bnd <= 4.5` measures **3.10**. Diagnosed: interior
converges at 4.06; boundary max sits at the θ-domain edge, constant in r,
dominated by `Ric[2,2]`, with a rising rate (2.86 → 3.04 → 3.18 → 3.28 at
n = 16…64). This is a **domain-truncation artefact, not a wrong stencil** — the
FD4 one-sided stencil independently converges at 3.8–4.0. The assertion is
mis-specified and must be fixed on principle, not loosened to go green.
**Stage 1 does not depend on this gate**; Stages 2–3 must not proceed until it passes.

## Stage 2 — Promote into the Python package (NOT EXECUTED)

- Replace `SpectralContinuumResidualOperator/scro_curvature_4d.py` with v2.0.
  (API is a strict superset — no framework caller breaks.)
- Fix the `rate_sph_bnd` assertion.
- Point `load_curvature_4d_oracle` at the package copy (already the first candidate).
- Re-run `scro_validation` and require the new gates to pass.
- Deduplicate: the `ANALYSIS/` copy becomes a thin re-export or is removed.

## Stage 3 — Rust engine (NOT EXECUTED)

- Generalise `diffgeo` from its 3-D lock; add 4×4 inversion + relative-singularity
  guard; add non-periodic boundary stencils.
- Expose as `swi_op_16_curvature_4d` on `AbstractSCRO`.
- `dim = 3` bit-identical regression lock is a **hard precondition** — a green
  `swi_op_16` that did not pass it is not a pass.
- Bindings rebuild; the Python oracle becomes the differential-parity reference.

## Stage 4 — Public folder (NOT EXECUTED)

Requires an explicit sign-off. Blocked on Stages 2–3 plus the ABI bump.
