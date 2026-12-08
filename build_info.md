Centralizing all eight `scro_validation/` suites onto a single **`SCROHarness`** object—while keeping the mathematical reference oracles strictly outside it—is the cleanest way to eliminate duplicated adapter code (`_resolve`, `_op11_bridge`, `_engine(n)`), guarantee parity with `scro_flat_interface.py`, and automatically capture a **Requirements Traceability Matrix** on every periodic run.

Below is an agent-ready technical roadmap structured into **5 incremental phases**, each bounded by an explicit verification gate.

---

### Target Architecture (Preserving Non-Circularity)

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                    INDEPENDENT REFERENCE ORACLES (External)                 │
│  SymPy Pipeline · exact_conformal_ricci · RK4 TOV · Dahlberg Exact Waves    │
└───────────────────────────────────────┬─────────────────────────────────────┘
                                        │  Expected physics & tolerances
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                   8 VALIDATION SUITES (scro_validation/*)                   │
│  historical · present · independent · plasma · literature · symbolic ·      │
│  engine_agreement · einstein_validation                                     │
└───────────────────────────────────────┬─────────────────────────────────────┘
                                        │  Uses single fixture: `harness`
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                 UNIFIED `SCROHarness` (scro_validation/harness.py)          │
├───────────────────────────────────────┬─────────────────────────────────────┤
│ • Lifecycle & Pool (FD4 / FD6 / FFT)  │ • Periodic Requirement Ledger       │
│ • Dual Transport: `direct` | `flat`   │   Tracks: ops, schemes, boundary,   │
│ • Strict ABI / Provenance / Licence   │   dimensions, & ICRO/XFAIL coverage │
└───────────────────────────────────────┴───────────────────┬─────────────────┘
                                                            │
                                                            ▼
                                     scro_harness.py / scro_flat_interface.py
                                               └──► libscro.dylib (ABI v1)
```

> **Golden Architectural Rule for the Agent:** The `SCROHarness` wraps **only** the System Under Test (`scro_harness`, `scro_flat_interface`, `libscro.dylib`). Independent mathematical derivations (`Pipeline`, `exact_conformal_ricci`, `_dynamic_wave_residuals`) must **never** live inside `SCROHarness`, or the validation becomes circular.

---

### Phase 1: Build the Unified `SCROHarness` & Requirement Ledger
**Target files:** Create `scro_validation/harness.py`; keep existing tests untouched.

1. **Core Class `SCROHarness`:**
   * **Constructor:** `SCROHarness(default_scheme="StandardGridSCRO", dx=0.1, target_dim=9, transport="direct")` where `transport` can toggle between `"direct"` (`scro_harness` methods) and `"flat"` (`scro_flat_call`).
   * **Engine Factory & Cleanup:** `harness.engine(scheme=..., dx=..., **kw)` caches or creates isolated engines and tracks them in a list closed cleanly via `harness.close()` on fixture teardown (eliminating leaked C handles).
   * **Unified Operator Surface:**
     * `harness.op(op_name, **kwargs)` — routes transparently via `direct` or `scro_flat_call`.
     * Convenience accessors matching existing tests: `harness.op01(...)`..`harness.op11(...)`, `harness.op14(...)`, `harness.from_fields(...)`, `harness.diff(...)`, `harness.ricci_scalar(gamma, scheme, dx)`.
     * Single `harness.stat(rec, key)` and `harness.trace_for_op02(T_tr, variant)` replacing the duplicated helpers in `test_einstein_validation.py`.
2. **Requirement Ledger (`RequirementLedger`):**
   * Every call through `harness` automatically appends a lightweight coverage tuple `(op_id, scheme, boundary, grid_shape, hso_dim, status, finite_ok)` without inspecting private `_hso_registry` internals.
   * Exposes `harness.requirements_summary()` returning:
     * **Operators covered:** Set difference against `{OP_01..OP_11, OP_14}`.
     * **Schemes covered:** `{FD4, FD6, FFT}`.
     * **Boundary modes covered:** `{periodic, one_sided}`.
     * **Unexercised / XFAIL gaps:** Automatically flags if any required primitive or scheme was missed during a run.

**Gate:** Unit-test `SCROHarness` standalone in both `transport="direct"` and `transport="flat"` modes; existing suites remain untouched and green.

---

### Phase 2: Wire `conftest.py` & `__init__.py` (Zero-Breakage Bridge)
**Target files:** `scro_validation/conftest.py`, `scro_validation/__init__.py`.

1. **Dual-Scoped Fixtures in `conftest.py`:**
   * `session_harness` (`scope="session"`): Read-only, ABI provenance, licence checks, and shared calibration—tears down at session end and optionally dumps `requirements_ledger.json`.
   * `harness` (`scope="function"`): Fresh isolated `SCROHarness` per test (preventing cross-test warning/NaN contamination).
   * Retain `lib` and `engine` as thin derived fixtures (`yield harness.default_engine`) during migration so all 8 suites keep passing continuously.
2. **Centralize Package Bootstrap:**
   * Remove duplicate `_PKG_ROOT` / `sys.path` hacks and `OP11_ENGINE_CLASSES` vs `OP11_SCRO_ENGINE_CLASSES` alias tables from individual test files; let `SCROHarness` normalize both `*ICRO` and `*SCRO` names via one canonical alias map.

**Gate:** `python -m pytest scro_validation -q` passes 100% with zero regressions.

---

### Phase 3: Incremental Suite Migration (One PR/Commit Per Group)
Instruct the agent to migrate one group at a time, running `pytest` after every step:

1. **Step 3a — `test_historical_validation.py` & `test_present_validation.py`:**
   * Replace direct `SCRO.*` / `lib` lookups with `harness`.
   * Reconcile `HISTORICAL_OPERATORS` (11 ops) with `OP_11` (`scro_swi_op_11`, now in `EXPECTED_SYMBOLS` in `__init__.py`) so inventory assertions explicitly distinguish frozen v1 historical ops from the v1.1 `OP_11` extension.
2. **Step 3b — `test_independent_validation.py` & `test_symbolic_equations.py`:**
   * Replace `getattr(SCRO, scheme)(...)` loops with `harness.engine(scheme, dx=...)`.
   * Verify `test_every_operator_is_reachable_through_the_published_abi` and `test_the_remaining_differential_hooks_are_all_exposed` through `harness.capabilities()`.
3. **Step 3c — `test_dahlberg_plasma_validation.py`, `test_literature_crossvalidation.py`, `test_engine_agreement.py`:**
   * Replace local `_engine(n)` and `_scalar_curvature()` helpers with `harness.engine(...)` and `harness.ricci_scalar(...)`.
   * Keep `exact_conformal_ricci`, `_dynamic_wave_residuals`, and `_tov_uniform` untouched as external oracles.
4. **Step 3d — `test_einstein_validation.py`:**
   * Retire the ~90-line local `_resolve`, `_op11_bridge`, `_op11_engine`, and `fw` fixture block; consume `session_harness` directly.
   * Keep `Pipeline`, `curvature`, `adm_evolution_residual`, and `TestRef*` 100% untouched as the independent Level-1 core.

**Gate:** All 8 suites pass cleanly; `git grep "INDEPENDENT_CONTINUUM_RESIDUAL_OPERATOR"` shows zero unintended fallback dependencies in `scro_validation/`.

---

### Phase 4: Dual-Transport Parity (`direct` vs. `flat`) & Certificate Integration
**Target files:** `scro_validation/conftest.py`, `scro_harness.py` (certificate builder), `scro_flat_interface.py`.

1. **CLI / Pytest Transport Flag (`--scro-transport`):**
   * Add a pytest option `--scro-transport=direct|flat|both`.
   * Running `pytest scro_validation --scro-transport=flat` executes **every single validation test through `scro_flat_call`**, proving 100% behavioral parity between the core Python API and the external flat key/value interface!
2. **Requirement Capture in `cert.json`:**
   * Hook the `session_harness.ledger` summary into `build_validation_certificate()` so every periodic certificate records a `"requirements_coverage"` block alongside `"totals"`—turning `cert.json` from a pass/fail counter into an auditable spec showing exact operator, scheme, axis, and boundary coverage.

**Gate:** `pytest scro_validation --scro-transport=flat` matches `--scro-transport=direct` test-for-test.

---

### Phase 5: Periodic Execution & Anti-Vacuity Guardrails
**Target files:** `scro_validation/test_harness_discriminating.py` (new), CI / periodic runner script.

1. **Permanent Mutation Suite:**
   * Promote the in-process mutation probes from your blind integration report (`half_coupling`, `packed`, `2nd_order_stencil`, `residual_floor`, `asym`) into a dedicated suite that clones `SCROHarness`, injects known defects into a mutant engine, and **asserts that the validation checks turn RED**.
2. **Periodic Check Driver (`--self-test --emit-requirements`):**
   * Configure scheduled runs (e.g., weekly CI or pre-release hook) generating `cert.json` + `requirements_coverage.json`, diffing requirement coverage and `certificate_sha256` against the prior baseline so any dropped operator, silent fallback, or skipped boundary check triggers an immediate alert.

---

### Starter Prompt You Can Feed Your Agent to Begin Phase 1

> **Task (Phase 1 only):** Create `scro_validation/harness.py` implementing `SCROHarness` and `RequirementLedger` per our roadmap.
> - `SCROHarness` must support `transport="direct"` (via `scro_harness`) and `transport="flat"` (via `scro_flat_interface.scro_flat_call`), normalize both `*SCRO` and `*ICRO` scheme names, manage engine lifecycles (`close()`), and record `(op_id, scheme, boundary, shape, status, finite_ok)` into `self.ledger` on every call without accessing any private `_hso_*` state.
> - Do **not** include any reference physics (`Pipeline`, `exact_conformal_ricci`, etc.) inside `SCROHarness`.
> - Add unit tests in `tests/test_validation_harness.py` verifying both `direct` and `flat` transport modes and ledger capture, then run `python -m pytest scro_validation tests -q` to confirm zero regressions.