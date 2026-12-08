# SCRO Development Roadmap — 4D-SWI-Operator (KV-Phasor), `scro.rs` ABI v2, Integration, Alignment & Testing

**Status:** Planning specification only. **No code is changed by this document.**  
**Scope:** Development sandbox (`HamiltonianMomentum/`) targeting native ABI v2 parity before any sync to the public `SpectralContinuumResidualOperator/` repository.  
**Date:** 2026-12-08  
**Sandbox baseline re-confirmed at time of writing:** `366 passed, 1 failed, 1 xfailed` (the failure is the known `scro_validation/test_historical_validation.py:37` packaging red, §3 step 4); `scro_curvature_4d.py` md5 `f8148e9164a169810c2801f89d0bc121`.

---

## 0. Ground Truth Baseline (Verified Against Source)

Every phase below is anchored to what the codebase actually does today, incorporating all verified audits from `report.md` (Parts I–V), `ANALYSIS.md`, and the `scro.rs` source inspection:

| Component / Finding | Verified Current State | Impact on This Roadmap |
| :--- | :--- | :--- |
| **`AbstractSCRO` & HSO Architecture** | `AbstractSCRO` (`scro.rs:1405`) is the sealed trait wrapping `ScroCore` (`scro.rs:898`, holding `dim`, `seed`, registry/PSD, `emit`/warnings). All geometry and SWI operators live on `AbstractSCRO`, and `scro_swi_op` (`scro.rs:2586`) resolves `EngineHandle -> e = engine(h)` before dispatching. | The HSO **is** the operator carrier. A new 4D-SWI-Operator belongs natively on `AbstractSCRO`, reaching `ScroCore` via `self.core()`. |
| **`diffgeo` 3D Lock in `scro.rs`** | `spatial_of` (`:1205`) enforces 3D lead dims; `spatial_of_33` (`:294`) requires `(3, 3, ...)`; `metric_inverse` (`:314`) is 3×3 cofactor only; index loops (`:1230, :1234, :1258`) are hardcoded `0..3` (stride 9); `:1444` calls `diffgeo::pack(&[3, 3], ...)`. | **Primary blocker.** A 4D-SWI-Operator cannot be wired onto `AbstractSCRO` natively until `diffgeo` is generalized to `dim ∈ {3, 4}`. |
| **`scro_curvature_4d.py`** | Validated **host-side** Python implementation (`md5 f8148e91...`): flat Cartesian `0.000e+00`, disguised-flat diffeo rate `3.90`/`3.95`, Schwarzschild interior rate `3.99` (`max|Riemann| = 0.6668`), registered on `scro_harness` at import. | Serves as the exact **mathematical specification & permanent oracle** for the native 4D-SWI-Operator, but does not close `ICRO-5` on its own. |
| **`adm_extrinsic_residual` Stub** | `scro_harness.py:382` is `return self._diff(6, arrays, 0, dx)`. Rejects `(..., 3, 3)` layout, computes neither `H` nor `M_i`, and is blind to `K` structure. | Must be deleted/quarantined during integration; never add to `NR_PROBE_NAMES`. |
| **Algebraic Evaluators (`OP_01`–`OP_14`)** | Consume caller-supplied tensors (`G`, `R_3`, `div_K`, `d_t gamma`). `OP_15` (`scro_harness.py:696`) aliases `OP_09`; `OP_10` (`:566`) hard-zeroes `dtE`; `OP_08` takes supplied `Z4_vector` only. | Evaluators ≠ derivations (`ICRO-2`). `OP_04` arithmetic was re-probed against source (`scro.rs:1520-1521`: `div_k_i.sub(grad_k_i)` then `a - EIGHT_PI * j`) and the code is **`div - grad - 8πj`**, matching its own expression string and the conventional ADM form — an earlier probe reading of `div + grad - 8πj` was inverted and is retracted. `OP_06` inert `rho_adm`/`S_trace` remains open and unverified. |
| **`OP_14` Norm Semantics** *(UNVERIFIED — not re-probed in this pass)* | Empirical probes confirm `OP_14` reports `max(max|diag|, max|r_ij + r_ji|/√2)` (packed-Mandel max with pair summation) and returns `0.0` on antisymmetric pairs. | Contradicts "unnormalized elementwise physical statistics" and silently masks asymmetry; must be aligned or explicitly gated. |
| **`ICRO-4` Scalar Latent Collapse** | Scalar-packaged operators (`OP_03`, `OP_09`, etc.) collapse to 1D latent states (`uhlmann_fidelity = 1.0`, `bures_distance = 0.0`). | Requires multi-mode latent lifting in `scro.rs` for ABI v2. |
| **Test & Doc Baselines** | **Re-verified in the public repo at `fb60272`:** `--self-test` reports 749 itemised tests — `715 passed, 0 failed, 31 skipped, 3 xfailed` — with all 9 suites at `rc=0`, `certificate_sha256 = ce7befef9abdea3f…`, and `requirements_coverage.complete = true`. The earlier `366 passed, 1 failed` figure is **superseded**: the red `test_historical_validation.py:37` assertion now passes (66 passed in that suite), and the previous `481 passed` public figure is likewise stale. | This is the baseline that Phase 1.3 locks protect; freeze it via `cert_baseline.json` (committed) and compare with `--self-test --baseline cert_baseline.json`. |
| **Phantom File Correction** | `test_dahlberg_plasma_validation.py` is absent from the `HamiltonianMomentum/` sandbox (though cited in public `cert.json` summaries). | Do not rely on sandbox-absent files as local evidence; verify directly against sandbox suites and `docs/experiments/`. |

---

## 1. Phase 1 — Constructing the 4D-SWI-Operator for `AbstractSCRO` via KV-Phasor

**Execution Mode:** **Manual user step-through via KV-Phasor.**  
**Goal:** Construct the complete, unambiguous operator design, C-ABI/trait contract, and core kernel specification for the new 4D-SWI-Operator (`swi_op_16_curvature_4d` / `scro_curvature_4d`) before modifying `scro.rs`.

### 1.1 Why a Two-Phase Trait Method on `AbstractSCRO`

Unlike `swi_op_01`–`swi_op_14` (which are single-step pointwise algebraic contractions on caller-supplied tensors), 4D curvature reconstruction is inherently **two-phase**:
1. **Differentiation Phase:** Compute $\partial_\alpha g_{\mu\nu}$ and $\partial_\alpha\partial_\beta g_{\mu\nu}$ (either on a 4D spacetime block `(4, 4, nt, nx, ny, nz)` or a 3D spatial slice `(4, 4, nx, ny, nz)` paired with supplied `dt_g`, `dtt_g`).
2. **Contraction & Audit Phase:** Invert $g_{\mu\nu} \to g^{\mu\nu}$, form $\Gamma^\lambda_{\mu\nu}$, $R^\rho_{\sigma\mu\nu}$, $R_{\mu\nu}$, $R$, and $G_{\mu\nu}$, evaluate the Einstein / trace-reversed residuals (`OP_01` / `OP_02` equivalents), and emit a `SCROResidualRecord` via `self.core()`.

Because `AbstractSCRO` holds `ScroCore` (including differentiation dispatch, scale-safe RMS stats, warning isolation, and the latent token registry), placing the new 4D-SWI-Operator directly on `AbstractSCRO` is the architecturally aligned seam.

### 1.2 Manual Step-Through Checklist (KV-Phasor Synthesis)

As you step through **KV-Phasor** to construct the 4D-SWI-Operator, lock down the following six contracts as the deliverable from Phase 1:

1. **Conventions & Tensor Layout Contract:**
   * Metric signature: $(-, +, +, +)$, geometric units $G = c = 1$, all covariant tensors `(4, 4, *grid)` in float64 C-contiguous layout.
   * Symmetrization policy: Enforce or reject asymmetric metric slices explicitly (never silently read only the upper triangle without verifying `|g - g^T| <= tol`, preventing hidden asymmetry bugs).
2. **Operator Signature & Parameter Contract (`swi_op_16_curvature_4d`):**
   * Inputs: `g` (`(4, 4, *grid)`), optional `T_munu` (default zero for vacuum), optional `dt_g` & `dtt_g` (required when `grid` is 3D spatial and time derivatives are non-zero), `spacings[4]` (per-axis `dt, dx, dy, dz` or `dr, dth, dph`), `boundary_mode` (`0=PERIODIC`, `1=ONE_SIDED`, `2=SBP_SAT`), `coord_mode` (`0=CARTESIAN`, `1=CYLINDRICAL_RZ`), `stencil_order` (`FD4`, `FD6`, `FFT`).
   * Outputs: `SCROResidualRecord` (unnormalized elementwise stats `max_abs_residual`, `mean_abs_residual`, `rms_residual` — no hidden Mandel $\sqrt{2}$ scaling on physical stats) **plus** optional tensor return handles `(Gamma, Riemann, Ric, R, G)` for downstream ADM/Bianchi/3+1 callers.
3. **4×4 Inversion & Horizon Guard:**
   * Exact cofactor / adjugate $4\times 4$ inversion (no naive `1e-12` absolute cutoff that falsely rejects Schwarzschild coordinate singularities at the horizon). Use a **relative** singularity check (`|det(g)| <= eps * ||g||_F^4` $\to$ `ABI_ERR_SINGULAR_METRIC`), propagating non-finite inputs (`NaN`, `±inf`) explicitly.
4. **Non-Periodic Boundary & Grid-Size Contract:**
   * 4th-order one-sided Lagrange closures (`(-25f_0 + 48f_1 - 36f_2 + 16f_3 - 3f_4)/(12h)` and mirror) for `ONE_SIDED` mode; 6th-order one-sided closures for `FD6`.
   * Hard guards: refuse `PERIODIC` on non-periodic coordinate flags when flagged; reject `N < 8` on `FD4` and `N < 12` on `FD6` with `ABI_ERR_GRID_TOO_COARSE` (never silently wrap).
5. **Coordinate Regularity (`CYLINDRICAL_RZ`):**
   * Parity-based axis regularity at $r=0$ (even/odd reflection) rather than $1/r$ division.
6. **KV-Phasor Artifact Output:**
   * Export the verified operator specification, Rust trait-method skeleton, and expected test-vector signature table ready for Phase 2 insertion into `scro.rs`.

### 1.3 Blocking Prerequisite & Regression Lock (must precede any `scro.rs` edit)

Phase 2.1 generalises `diffgeo` from 3D to `dim ∈ {3, 4}`. That refactor is the single most dangerous step in this plan: it touches the shared substrate under every existing 3D operator, and a defect there would corrupt `OP_01`–`OP_14` silently rather than loudly. Two locks are therefore mandatory and are **gates, not suggestions**.

**Lock A — `dim = 3` bit-identical regression (`test_diffgeo_ndim.py`).**
* Before the refactor, capture reference outputs for a fixed set of 3D fixtures (metric, inverse, Christoffel, Ricci, `OP_01` residual) and freeze them as committed golden data.
* After the refactor, assert the 3D path is **bit-identical** (`np.array_equal`, not `allclose`) at every step. Any drift — even at 1e-16 — means the generalisation changed 3D semantics and must be corrected before Phase 2.2 begins.
* Cover the five 3D locks named in §2.1 individually (`spatial_of` lead-dim check, `spatial_of_33`, 3×3 cofactor `metric_inverse`, the hardcoded index loops, and the `diffgeo::pack(&[3, 3], ...)` call site).

**Lock B — `swi_op_16` mechanically separated from the refactor.**
* `swi_op_16_curvature_4d` must be introduced only **after** Lock A is green. A green 4D operator is *not* evidence that the substrate refactor is sound: a broken `dim = 3` path and a working `dim = 4` path are entirely compatible outcomes if the 4D branch bypasses the altered 3D code.
* The operator therefore gets its own envelope test (record emission through `self.core()`, correct `dim`/`seed` propagation, no warning leakage) which must pass independently of the curvature numerics.

**Consequence for sequencing:** Phase 2.1 splits into **2.1a** (generalisation + Lock A) and **2.1b** (4×4 inversion and remaining parameterisation), with 2.2 (`swi_op_16`) gated behind both. A green `swi_op_16` that has not passed Lock A is not a pass.

> **Status: LANDED (`fb60272`), no `scro.rs` edits.** All four files below exist and are green under `--self-test`. Two implementation details differ from the sketch above and are deliberate:
>
> * **Lock A uses SHA-256 digests, not `np.array_equal`.** `scro.rs` exports no test-only entry points, so arrays cannot be persisted as fixtures without a stable format. Goldens are SHA-256 over `np.ascontiguousarray(a, dtype="<f8").tobytes()` — still byte-exact and 1-ULP sensitive, but compact enough to commit (`tests/diffgeo_3d_golden.json`). `SCRO_REGEN_GOLDEN=1` rewrites them and then **fails on purpose**, so regeneration can never be mistaken for a pass.
> * **Lock B uses `skip`, not `xfail`.** `swi_op_16_curvature_4d` does not exist in ABI v1, so the five envelope tests skip with an explicit reason. `xfail` was rejected because it would flip to green on its own without anyone asserting the envelope.
>
> Two further locks beyond the pair specified here were added, because both defects were reproduced live: **`test_metric_inverse_near_singular.py`** pins the `det == 0.0` gap (`1e-18`, `1e-30`, `1e-300`, `5e-324` are all silently accepted and return finite garbage), and **`test_op04_arithmetic_guard.py`** isolates the `div − grad − 8πj` arithmetic term by term.
>
> **Expected future failures — do not "fix" by relaxing:**
> * `test_metric_inverse_near_singular.py::test_near_singular_is_currently_accepted` is *designed* to fail at **Phase 2.1b** when the relative singularity guard lands. Flipping it to green is the signal, and the change belongs in the Phase 3 release notes.
> * `test_swi_op_16_envelope.py` activates automatically at **Phase 2.2** (the `skip` condition is a capability probe, not a hard-coded skip).
> * `tests/diffgeo_3d_golden.json` must be regenerated **immediately before** Phase 2.1a begins, against the final pre-refactor image — otherwise Lock A pins an already-drifted build.

**Additional source-verified constraints to honour in Phase 2:**
* The existing `metric_inverse` guard rejects **only exactly-zero** determinants (`det == 0.0`); it does not catch near-singular matrices. The relative threshold in §1.2 item 3 is a genuine **bug fix** for this path, not merely a new-feature tolerance.
* Boundary stencils **do not exist in Rust today**. Periodic wrapping is currently unconditional and **silent** — there is no error path. The `ABI_ERR_GRID_TOO_COARSE` guard in §1.2 item 4 is new behaviour, and installing it changes results for any existing caller relying on implicit wrapping. This needs to be called out in the Phase 3 release notes.
* There is no engine-free SWI surface: `scro_swi_op` (`scro.rs:2586`) resolves `EngineHandle -> e = engine(h)` before dispatch. The widened v2 dispatch in §2.2 must route through the same resolution rather than adding a bypass.

---

> **GATE 1 (Exit Phase 1):** KV-Phasor manual step-through complete; 4D-SWI-Operator contract, ABI parameters, error codes, and Rust implementation plan frozen; **§1.3 Locks A and B specified with their test files named and frozen as preconditions to Phase 2.**

---

## 2. Phase 2 — Updating `scro.rs` (ABI v2 Native Engine)

With the KV-Phasor operator design in hand, update `scro.rs` in strict dependency order so curvature, extended Einstein derivations, and operator fixes build on a clean base.

### 2.1 Generalize `diffgeo` in `scro.rs` (`ICRO-5` Prerequisite)

> **Split by §1.3.** **2.1a** (generalisation + bit-identical `dim = 3` regression lock) must be green before **2.1b**; **2.2** must not start until both are.

#### 2.1a — Dimension generalisation and 3D regression lock
* **`spatial_of(t, lead, name, dim)`:** Generalize `scro.rs:1205` and `:294` to accept `dim ∈ {3, 4}` (spatial `(3, 3, *grid)` and spacetime `(4, 4, *grid)`).
* **Generic `metric_inverse`:** Retain the fast $3\times 3$ cofactor path (`:314`) and add the exact $4\times 4$ cofactor inverse from Phase 1.3.
* **Dimension-Agnostic Index Loops & Packing:** Replace hardcoded `0..3` loops (`:1230, :1234, :1258`) and `diffgeo::pack(&[3, 3], ...)` (`:1444`) with `0..dim` loops and $6\mathrm{D}$ / $10\mathrm{D}$ Mandel packing.
* **Lock A gate:** `test_diffgeo_ndim.py` asserts the 3D path is bit-identical against frozen golden data before 2.1b proceeds (§1.3).

#### 2.1b — Inversion hardening and parameterisation
* **Relative singularity threshold:** replace the exactly-zero `det` guard in `metric_inverse` with `|det(g)| <= eps * ||g||_F^dim` (§1.3). This is a bug fix.
* **Native per-axis stencils:** wire per-axis `spacings`, one-sided FD4/FD6 closures, and `CYLINDRICAL_RZ` axis parity into the native derivative core.
* **Boundary-mode wiring:** install the `PERIODIC` / `ONE_SIDED` / `SBP_SAT` modes of §1.2 item 4, replacing today's unconditional silent wrap, and document the behaviour change. `ABI_ERR_GRID_TOO_COARSE` rejection lands here.

### 2.2 Install the 4D-SWI-Operator onto `AbstractSCRO`
* Implement the KV-Phasor-constructed `swi_op_16_curvature_4d` (and exported C ABI entrypoint `scro_curvature_4d` / widened `scro_swi_op` v2 dispatch) directly on `AbstractSCRO`.
* Route `SCROResidualRecord` emission through `self.core()`, ensuring physical norms match elementwise unnormalized conventions (`G - 8πT` for Einstein; `R_ab - 8π(T_ab - ½ g_ab T)` for trace-reversed mode).
* Ensure the operator also exposes native `Gamma`, `Riemann`, `Ric`, `R`, `G` arrays so downstream 3+1/Bianchi operators consume native curvature without re-crossing Python.

### 2.3 Close Remaining `scro.rs` Einstein & `ICRO` Gaps (`ICRO-2`, `ICRO-4`, `ICRO-5`)
* **Native 3+1 Split & ADM Constraints (`scro_split_31`, `scro_adm_constraints`):** Derive $\gamma_{ij}, K_{ij}, R^{(3)}_{ij}, R^{(3)}, H, M_i$ natively from $(g_{\mu\nu}, \alpha, \beta^i, \rho, p_i)$, closing the `adm_extrinsic_residual` gap.
* **Native Covariant Divergence (`OP_07` upgrade):** Compute $\nabla_\mu T^{\mu\nu}$ natively using the §2.1/2.2 Christoffel connection.
* **Dynamic Maxwell–Plasma (`OP_10` / `OP_18`):** Implement full $\varepsilon_0 \partial_t \mathbf{E} - \mu_0^{-1}\nabla\times\mathbf{B} + \mathbf{J}$ and $\nabla\cdot\mathbf{B}=0$; retain static spatial gating only via an explicit opt-in flag.
* **Full Z4 / CCZ4 Evolution (`OP_16`):** Implement dynamical $\partial_t \Theta$, $\partial_t Z_i$, $\kappa_1, \kappa_2$ damping, and symmetrized $\nabla_\mu Z_\nu$ terms alongside algebraic `OP_08`.
* **True Spin-2 Teukolsky (`OP_15`):** Replace the `OP_09` scalar Klein–Gordon alias with spin-weight $s = \pm 2$ radial/angular operators.
* **`ICRO-4` Multi-Mode Latent Lifting:** Replace 1D scalar latent collapse in `ScroCore` with a multi-mode spectral/gradient-augmented density projection so scalar operators (`OP_03`, `OP_09`, etc.) exhibit genuine Bures separation ($D_B > 0$ iff states differ).

### 2.4 Operator Defect & Contract Repairs (From Audit Findings)
* **`OP_14` Norm & Asymmetry Fix:** Resolve the `OP_14` discrepancy where `max_abs_residual` currently computes packed-Mandel `max(max|diag|, max|r_ij + r_ji|/√2)` and zeroes antisymmetric pairs; enforce consistent unnormalized physical statistics (or explicitly separate/document Mandel vs. physical records) and reject or report asymmetric tensor inputs per the strict array contract.
* **`OP_04` Label vs. Arithmetic — RESOLVED, no repair required:** Source inspection (`scro.rs:1520-1521`) confirms the arithmetic is `div - grad - 8πj`, agreeing with the expression string and the conventional ADM momentum constraint. The earlier `div + grad` probe reading is retracted. Retain this row as a **standing regression guard** (§5.1) so the agreement cannot silently drift.
* **`OP_06` Operand Sensitivity:** Verify `rho_adm` and `S_trace` terms inside `OP_06` (found inert in ABI v1 probes) so all matter terms participate faithfully.
* **Optional Run 43 / DEE Feature Gate (`#[cfg(feature = "dee-run43")]`):** Keep any Einstein–DEE constitutive extensions (`OP_17_DEE_COUPLED`) behind an explicit Cargo feature flag so pure GR operators (`OP_01`–`OP_16`) remain cleanly isolated.

> **GATE 2 (Exit Phase 2):** `scro.rs` compiles cleanly as ABI v2 (`libscro.dylib`) with generalized `diffgeo`, native `swi_op_16_curvature_4d` on `AbstractSCRO`, native 3+1/extended Einstein operators, and resolved `OP_06`/`OP_14`/`ICRO-2,4,5` behavior. **Preconditions:** GATE 2a (Lock A bit-identical 3D) and Lock B (envelope) are green. A green `swi_op_16` without Lock A is **not** a pass.

---

## 3. Phase 3 — Integration (`libscro.dylib`, `scro_harness.py`, Packaging)

1. **Build Native Artifact & Bump ABI Version:**
   * Compile release binary (`cargo build --release` / `rustc --edition 2021 -O --crate-type cdylib scro.rs -o libscro.dylib`), bumping `scro_abi_version()` to `2` and recording exact compiler/build flags.
2. **Update `scro_harness.py` Bindings:**
   * Update ctypes FFI structs, symbol inventory, and ABI v2 handshake check (`== 2`).
   * Expose `swi_op_16_curvature_4d` / `evaluate_einstein_from_metric` / `curvature_4d` natively through the harness (removing runtime dependence on Python `_fd4_one_sided_1d` and NumPy algebra for production calls).
   * Expose native `scro_split_31`, `scro_adm_constraints`, `OP_15` (Teukolsky), `OP_16` (Z4/CCZ4), and dynamic `OP_10`/`OP_18`.
   * **Delete `adm_extrinsic_residual` (`scro_harness.py:382`)** cleanly rather than leaving a misnamed derivative-tool stub callable.
3. **Retain `scro_curvature_4d.py` as Permanent Reference Oracle:**
   * Do **not** delete `scro_curvature_4d.py`. Keep it decoupled from native `swi_op_16_curvature_4d` (using `allow_fallback=False` or standalone NumPy oracle mode) so differential parity checks always have an independent host reference.
4. **Resolve Pre-Existing Packaging Red & Source Provenance:**
   * Decide and apply owner policy for `tests/test_historical_validation.py:37` (`test_the_source_file_is_gone_so_the_image_is_the_artefact`, which fails whenever `scro.rs` is in the tree): either gate on distribution mode, relax if shipping source under BetaPrecision v1.0, or document in `cert.json`.
   * Restore/commit `docs/main.tex` into the repository so paper builds and citations remain reproducible.

> **GATE 3 (Exit Phase 3):** `scro_harness.py` binds cleanly to ABI v2 `libscro.dylib`; `adm_extrinsic_residual` stub removed; `scro_curvature_4d.py` preserved as oracle; packaging state decided.

---

## 4. Phase 4 — Alignment Validation (Parity, Defect Detection & Run 43)

Alignment validation proves that the new native 4D-SWI-Operator and extended Einstein operators match mathematics, catch real defects, and align with external solver data without circularity.

### 4.1 Native-vs-Oracle Differential Parity (Non-Trivial Fixtures Only)
Compare native `swi_op_16_curvature_4d` directly against three independent references: (a) host `scro_curvature_4d.py`, (b) `_ref_common.py` `Pipeline` (sympy exact + float64), and (c) `ANALYSIS/lib/an_physics.py` (`raw_christoffel_ricci` + `conformal_ricci`):
* **Mandatory Non-Trivial Fixtures:** Every test must include non-flat, non-diagonal, or non-zero-`K` data (e.g., `flat_disguised` diffeo, `mms`, Schwarzschild in Schwarzschild & Painlevé–Gullstrand charts, Kerr Boyer–Lindquist, Reissner–Nordström, stiff/radiation FLRW, pp-wave vacuum & null dust).
* **Parity Bar:** `max|native - oracle| < 1e-12` on algebraic outputs; FD4 convergence rate in `[3.3, 4.7]`, FD6 in `[4.6, 7.2]` across `N ∈ {12, 16, 24, 32}` (and `N ∈ {16..256}` for gauge-wave `R_3` against exact `ricci_derivation.py`).
* **Boundary & Coarse-Grid Checks:** Verify one-sided boundary convergence rates (`>= 3.3` FD4, `>= 4.6` FD6), cylindrical axis regularity (`max|Riemann| < 1e-12` on flat cylindrical space, zero NaNs at `r = 0`), and hard rejection of `N = 8` on `FD6` (`ABI_ERR_GRID_TOO_COARSE`).

### 4.2 Mathematical & Operator Contract Alignment
* **3+1 & Extended Einstein Alignment:** Drive `scro_split_31` + `scro_adm_constraints` + `OP_03`–`OP_06`/`OP_14` from derived tensors on Schwarzschild, Kerr, PG, boosted FLRW, Brill–Lindquist, and Bowen–York data, cross-checked against `TestRefGaussCodazzi`, `TestRefADMEvolution`, and `TestRefBSSN`.
* **Exact Gauge-Wave `OP_06` Alignment:** Drive `OP_06` with `dt_K` computed from the **independent exact gauge-wave solution** (not from `OP_06`’s own RHS expression), confirming `~h^4` convergence and active sensitivity to `rho_adm`, `S_trace`, wrong lapse, and flipped `K`.
* **Z4/CCZ4 & Spin-2 & Dynamic Maxwell Alignment:** Verify `||Θ||` damping over time (`OP_16`), Regge–Wheeler potential recovery (`OP_15`, asserting `OP_15` ≠ `OP_09`), non-zero $\partial_t \mathbf{E}$ response (`OP_10`/`OP_18`), and `OP_14` norm alignment with paper/README contracts.
* **`ICRO-4` Latent Alignment:** Verify `D_B > 0` for distinct scalar perturbations on `OP_03`/`OP_09` and `D_B = 0` iff states are identical (preserving triangle inequality and scale invariance).

### 4.3 Independent Defect-Detection Alignment
Upgrade `docs/experiments/defect_detection_experiment.py` to fix prior review gaps:
* **Consistent Baselines:** Run Arm B (`K -> -K`, operand sign flips) from a **physically consistent baseline where residuals are `~0`** (not `1.2` or `0.05`), showing `OP_03` time-reversal invariance vs. `OP_04`/`OP_05` linear detection.
* **True Index-Placement Defects:** Run Arm C on a **non-trivial non-diagonal metric** (e.g., `mms` or `diag(1+H, 1-H, 1)`) so covariant/contravariant index swaps and trace errors are genuinely visible and compared against operand magnitude.
* **Honest Scoping:** Retain Arms A & D explicitly labelled as shared-defect logic controls rather than external-solver proofs.

### 4.4 Run 43 External Baseline Alignment (WS-C)
* **Pre-Run Resolution with Gerald Dahlberg Jr. (`10.5281/zenodo.24330220`):** Flag the **`N = 8` vs. 7-point `FD6` incompatibility** before ingesting data. Clarify whether Run 43’s `p_min ≈ 1.74085` (12/12 cases, grids `8, 16, 32, 64`) arises from a 2nd-order/compact scheme or boundary closure dominance, so we never mistake a low-order artifact for agreement.
* **Strict Data-Only Ingest (`run43_ingest.py`):** Ingest raw arrays (`rho`, `Theta`, `Psi`, metric fields) + grid metadata only — **zero reuse of Dahlberg’s residual logic**.
* **Independent Reporting:** Run native `swi_op_16_curvature_4d` + cylindrical boundary localization (`OP_10`) across `8, 16, 32, 64`; publish `REPORT_run43.md` and `cert_run43.json` reporting **both agreements and discrepancies** (per-case residuals, localized boundary truncation, independent convergence orders, and byte-identical replay SHA-256).

> **GATE 4 (Exit Phase 4):** Native 4D-SWI and extended Einstein operators match independent references to spec on non-trivial fixtures; defect detection aligns; `OP_14` and `OP_06` contracts align; `OP_04` arithmetic stays pinned to `div - grad - 8πj` by its standing guard; Run 43 external audit completed with transparent discrepancy reporting.

---

## 5. Phase 5 — Testing, Re-Certification & Release Sync

### 5.1 Suite-by-Suite TDD Updates
1. **`scro_validation/test_einstein_full_blind.py`:**
   * Remove Step 7(b) `pytest.xfail` (`line 482`); assert **native** `swi_op_16_curvature_4d` / `evaluate_einstein_from_metric` executes (fail if missing or if Python fallback triggers).
   * Add genuinely non-diagonal, non-flat metric curvature tests and permanent mutation assertions (confirming the suite catches order degradation and residual floors).
2. **`scro_validation/test_numrel_extension.py`:**
   * Remove `line 894` `xfail` only once native 3+1/ADM operators pass.
   * Rewrite `test_framework_exposes_numerical_relativity_entry_points` to assert **numerical correctness against `TestRefGaussCodazzi` / `TestRefADMEvolution`**, never merely callable names (`getattr`).
   * Extend `TestOperatorBridge` to drive `OP_03`–`OP_06`, `OP_14` from natively derived tensors.
3. **New gating suites (from §1.3 — must land before any Phase 2 `scro.rs` edit):**
   * `tests/test_diffgeo_ndim.py` — **Lock A.** Frozen 3D golden data, asserted **bit-identical** (`np.array_equal`) across `spatial_of`, `spatial_of_33`, `metric_inverse`, the index loops, and the packing call site. Runs in both `scro_validation/` and `tests/`.
   * `tests/test_metric_inverse_near_singular.py` — relative-threshold guard: rejects near-singular, accepts legitimately ill-conditioned-but-invertible metrics, propagates NaN/±inf explicitly.
   * `tests/test_swi_op_16_envelope.py` — **Lock B.** Record emission via `self.core()`, `dim`/`seed` propagation, warning isolation — passing independently of curvature numerics.
   * `tests/test_op04_arithmetic_guard.py` — standing regression guard pinning `OP_04` to `div - grad - 8πj`, so the verified agreement cannot drift (§2.4).
4. **`scro_validation/_ref_common.py` & `tests/`:**
   * Add dual-path reference (`raw_christoffel_ricci` + `conformal_ricci`) and shared non-diagonal, non-flat default fixture.
   * Mirror native 4D curvature parity, boundary-order, axis-regularity, coarse-grid rejection, and `ICRO-2,4,5` tests into public `tests/`.
5. **Experiments & Figures (`docs/experiments/`, `docs/figures/`):**
   * Re-run `gauge_wave_convergence_experiment.py`, `defect_detection_experiment.py`, `einstein_waveform_experiment.py`, `isaacson_leakage.py`, and `ricci_derivation.py` against ABI v2.
   * Regenerate Figure 2 (`fig_teukolsky_leakage`) and reconcile caption `A`, `N`, and dimensionless units against live JSON output.

### 5.2 Re-Certification & Public Repository Sync
1. Run full suite:
   ```bash
   env -u PYTHONPATH python3 -m pytest -p no:cacheprovider -v -ra
   python3 scro_harness.py --self-test --out cert.json
   ```
2. Verify `0 unexpected failures`, `0 xfails` on `ICRO-2/4/5` (and explicit resolution of §3 step 4 packaging test).
3. Sync `docs/main.tex` (rebuilt PDF), `README.md` (badge counts, ABI v2 contract, exact `OP_14` formula, Run 43 external comparison summary, DOI `10.5281/zenodo.24945497`), and `cert.json` so every hash (`libscro.dylib`, `scro_harness.py`, `cert.json`) and test count aligns **1-to-1** before pushing to `jmullings/SpectralContinuumResidualOperator`.

> **GATE 5 (Exit Phase 5):** Full ABI v2 test suites green, `cert.json` regenerated and hash-verified, documentation and figures 1-to-1 aligned, public repository synced.

---

## 6. Sequencing Summary & Critical Path

| Phase | Deliverable | Depends On | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1** | 4D-SWI-Operator construction via **KV-Phasor** (manual step-through) | §0 Baseline | **GATE 1** |
| **Phase 2.1a** | `diffgeo` dimension generalisation + **Lock A** bit-identical 3D regression | Phase 1 / GATE 1 | **GATE 2a** |
| **Phase 2.1b** | Inversion hardening, boundary modes, parameterisation | Phase 2.1a | — |
| **Phase 2.2** | `swi_op_16` on `AbstractSCRO` + **Lock B** envelope test | Phase 2.1a **and** 2.1b | — |
| **Phase 2.3–2.4** | Remaining `scro.rs` gaps (`ICRO-2/4/5`), operator repairs (`OP_06/14`), `OP_04` guard | Phase 2.1 + 2.2 | **GATE 2** |
| **Phase 3** | Compile ABI v2 `libscro.dylib`, update `scro_harness.py`, keep Python oracle | Phase 2 | **GATE 3** |
| **Phase 4** | Alignment validation (native-vs-oracle, contracts, defect detection, Run 43) | Phase 3 | **GATE 4** |
| **Phase 5** | Full TDD suite hardening, `cert.json` regeneration, paper/README sync | Phase 4 | **GATE 5** |

---

## 7. Risk Register & Non-Goals

| Risk | Likelihood | Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| Host-side fallback masks native 4D-SWI failure | Medium | **Severe** | `allow_fallback=False` strict default; test asserts native ABI v2 symbol execution. |
| Trivial fixtures (`K=0`, flat, diagonal) hide index/sign bugs | Medium | High | Mandatory non-diagonal, nonzero-`K`, asymmetric fixtures in §4.1–§4.3. |
| Name-only NR probe converts `xfail` into false pass | Medium | **Severe** | Delete `adm_extrinsic_residual` stub; probe asserts numerical accuracy (§5.1). |
| Run 43 `N=8` + `FD6` stencil mismatch corrupts convergence order | **High** | High | Hard `ABI_ERR_GRID_TOO_COARSE` guard (`N < 12` for FD6); align with Dahlberg pre-ingest (§4.4). |
| `OP_14` Mandel packing vs. paper "unnormalized" claim diverges | **High** | Medium | Explicit contract decision in §2.4 verified across 12 probes in §4.2. |
| Horizon coordinate singularity trips $4\times 4$ determinant guard | Low | Medium | Relative determinant threshold (`|det(g)| <= eps * ||g||_F^4`) in §1.2. |
| **`diffgeo` generalisation silently regresses 3D** | Medium | **Severe** | Lock A bit-identical golden regression (§1.3); GATE 2a is a hard precondition to 2.2. |
| **Green `swi_op_16` masks a broken 3D base** | Medium | **Severe** | Lock B mechanical separation (§1.3): the 4D operator and the substrate refactor cannot be validated by one green test. |
| **Silent periodic wrapping removed, changing existing results** | High | Medium | Boundary modes are new behaviour; document the change in Phase 3 release notes (§1.3, §2.1b). |
| Near-singular (not exactly-singular) metric returns garbage | Medium | Medium | Relative threshold replaces the exactly-zero `det` check — a bug fix, not a tolerance tweak (§1.3). |

**Explicit Non-Goals:**
* Does **not** delete `scro_curvature_4d.py` (it stays permanently as the independent host-side reference oracle).
* Does **not** claim $\Psi_4$ / Weyl scalar extraction unless explicitly implemented and verified in Phase 2/4.
* Does **not** assume Run 43 agreement beforehand; unexplained disagreements are first-class findings.
* Does **not** sync partial/unverified edits to the public `SpectralContinuumResidualOperator/` repository prior to Gate 5.

---

## 8. Preserved External & Internal Reference Anchors

* **SCRO Repository & Paper:** [`github.com/jmullings/SpectralContinuumResidualOperator`](https://github.com/jmullings/SpectralContinuumResidualOperator) · Zenodo Working Paper DOI [`10.5281/zenodo.24945497`](https://doi.org/10.5281/zenodo.24945497)
* **Gerald Dahlberg Jr. Run 43 Archive & DEE Repo:** [`doi.org/10.5281/zenodo.24330220`](https://doi.org/10.5281/zenodo.24330220) · [`github.com/GeraldDahlbergJr/dee-toroidal-helical-omniverse`](https://github.com/GeraldDahlbergJr/dee-toroidal-helical-omniverse) · Helical Preprint [`doi.org/10.5281/zenodo.22074096`](https://doi.org/10.5281/zenodo.22074096) · ORCID [`0009-0001-0672-7636`](https://orcid.org/0009-0001-0672-7636)
* **Literature Anchors:** Pretorius (2005) [`10.1088/0264-9381/22/2/014`](https://doi.org/10.1088/0264-9381/22/2/014) · Babiuc et al. (2008) [`10.1088/0264-9381/25/11/114012`](https://doi.org/10.1088/0264-9381/25/11/114012) · Roache (2002) [`10.1115/1.1436090`](https://doi.org/10.1115/1.1436090) · Rinne, Lindblom & Scheel (2007) [`10.1088/0264-9381/24/16/006`](https://doi.org/10.1088/0264-9381/24/16/006) · Kidder et al. (2005) [`10.1103/PhysRevD.71.064020`](https://doi.org/10.1103/PhysRevD.71.064020) · Calabrese et al. (2006) [`10.1088/0264-9381/23/8/S02`](https://doi.org/10.1088/0264-9381/23/8/S02) · Bona et al. (2004) [`10.1103/PhysRevD.69.064036`](https://doi.org/10.1103/PhysRevD.69.064036) · Alic et al. (2012) [`10.1103/PhysRevD.85.064040`](https://doi.org/10.1103/PhysRevD.85.064040) · Teukolsky (1982) [`10.1103/PhysRevD.26.745`](https://doi.org/10.1103/PhysRevD.26.745) · Oppenheimer & Volkoff (1939) [`10.1103/PhysRev.55.374`](https://doi.org/10.1103/PhysRev.55.374) · Mandel (1965), Uhlmann (1976), Bures (1969).

---

## Appendix — Preserved Reference Tables

*Retained verbatim from the earlier roadmap draft. These are the citation and provenance anchors referenced throughout; §8 above is the condensed anchor list.*

---

### Table 1: Internal References (SCRO Paper & Repository)
*What Gerald refers to when citing **"your paper," "the SCRO architecture," "boundary-localized operator discrepancies,"** and **"your proposed external solver validation program."***

| Reference / Component | Where It Lives | Relevance to Gerald’s Message | Link / Path |
| :--- | :--- | :--- | :--- |
| **SCRO Public Repository** | GitHub (`jmullings`) | Hosts the Dual-Record engine, Python harness, validation suites, and experiment artifacts. | [`github.com/jmullings/SpectralContinuumResidualOperator`](https://github.com/jmullings/SpectralContinuumResidualOperator) |
| **Section 8 (`sec:external`): Independent External-Solver Validation** | SCRO LaTeX Paper (pp. 12–13) | **"Your proposed external solver validation program"** — specifies the 4 planned experiments (MMS, deliberate physics corruption + shared-error control, boundary contamination, external solver comparison). | [`SpectralContinuumResidualOperator`](https://github.com/jmullings/SpectralContinuumResidualOperator) *(Paper §8)* |
| **Section 3 (`sec:dual_record`): Dual-Record Architecture & Stencils** | SCRO LaTeX Paper (pp. 3–5) | Defines `FD4`, `FD6`, compact 4th-order second derivative (`D_hh^(4)`), and `FFT` evaluators used for independent residual checks, plus scale-safe RMS norms. | [`SpectralContinuumResidualOperator`](https://github.com/jmullings/SpectralContinuumResidualOperator) *(Paper §3)* |
| **Section 4 (`sec:operators`): `OP_10` & ADM Operators (`OP_01`–`OP_14`)** | SCRO LaTeX Paper (pp. 5–7) | Catalogs the static boundary gate (`OP_10`: $\mathcal{B}[\mathcal{R}] = \mathrm{Gate}\cdot\mathcal{R}$), supplied-vs-reconstructed contracts (Table 2), and coupled $3+1$ ADM evolution. | [`SpectralContinuumResidualOperator`](https://github.com/jmullings/SpectralContinuumResidualOperator) *(Paper §4)* |
| **Section 6 (`sec:limits`): Expected Failures & ICRO Gaps** | SCRO LaTeX Paper (pp. 9–11) | Documents `OP_10`'s static limit (omitting $\varepsilon_0 \partial_t\mathbf{E}$ and $\nabla\cdot\mathbf{B}$), `OP_15` Teukolsky aliasing, Schwarzschild `M_source` drop, and `ICRO-2`/`4`/`5` gaps. | [`SpectralContinuumResidualOperator`](https://github.com/jmullings/SpectralContinuumResidualOperator) *(Paper §6)* |
| ~~Dahlberg Plasma Validation Suite (`5 passed, 1 xfailed`)~~ **[PHANTOM — DOES NOT EXIST]** | ~~`scro_validation/test_dahlberg_plasma_validation.py`~~ | Directly tests Dahlberg’s 2026 axial plasma protocol (steps 2–5 manufactured wave, roundoff-floor gate, step 6 dispersion recovery, and `OP_10` `xfail`). | [`SpectralContinuumResidualOperator`](https://github.com/jmullings/SpectralContinuumResidualOperator) **(file verified absent from the sandbox; see §0)* |
| **Native Engine & Harness** | `libscro.dylib` & `scro_harness.py` | ABI v1 binary (`78d7635e...`) and `ctypes` wrapper (`bdc8c183...`) executing `--self-test --out cert.json` **[UNVERIFIED: sandbox baseline is 366 passed, 1 xfailed — see §0]**. | [`SpectralContinuumResidualOperator`](https://github.com/jmullings/SpectralContinuumResidualOperator) *(`scro_harness.py`)* |
| **Side Experiments (Gauge Wave & Defect Detection)** | `docs/experiments/` (`ricci_derivation.py`, `isaacson_leakage.py`) | Evaluates exact 3-Ricci convergence ($N=16\to 256$), band sensitivity, and shared-error defect detection controls (Arms A–D). | [`SpectralContinuumResidualOperator`](https://github.com/jmullings/SpectralContinuumResidualOperator) *(`docs/experiments/`)* |

---

### Table 2: External References — Gerald Dahlberg Jr.’s Research & Run 43
*What Gerald refers to when citing **"the Run 43 investigation," "archived numerical data, frozen acceptance criteria and multiple grid resolutions,"** and **"our two computational approaches."***

| Reference / Artifact | Author / Identifier | Relevance to Proposed Cross-Validation | Link |
| :--- | :--- | :--- | :--- |
| **Run 43 Research Archive (Frozen Numerical Baseline)** | Gerald Dahlberg Jr. (2026), Zenodo | **"Archived numerical data, frozen acceptance criteria and multiple grid resolutions"** — 12/12 convergence baseline ($p_{\min} \approx 1.74$, threshold $p \ge 1.5$) for helical/toroidal DEE transport. | [`doi.org/10.5281/zenodo.24330220`](https://doi.org/10.5281/zenodo.24330220) |
| **DEE Toroidal–Helical Omniverse Repository** | `GeraldDahlbergJr/dee-toroidal-helical-omniverse` | Contains the core DEE/Einstein solvers (`linearized_einstein.py`, `nonlinear_initial_data.py`), `reproduce/` checkpoint JSONs, and `docs/` Adversarial AI Technical Audit. | [`github.com/GeraldDahlbergJr/dee-toroidal-helical-omniverse`](https://github.com/GeraldDahlbergJr/dee-toroidal-helical-omniverse) |
| **Helical-Perturbations Preprint** | Gerald Dahlberg Jr. (2026), Zenodo | Theoretical formulation of coupled toroidal–helical transport and transverse compression in the Einstein–DEE framework. | [`doi.org/10.5281/zenodo.22074096`](https://doi.org/10.5281/zenodo.22074096) |
| **Axial Microwave–Plasma Verification Note (v1.0)** | Gerald Dahlberg Jr. (27 Nov 2026) | *"Beyond Numerical Convergence: Boundary Consistency in Axial Microwave–Plasma Propagation"* — proposes the 7-step boundary-localized independent residual protocol transferring Run 43 methods. | Cited in Run 43 archive ([`doi.org/10.5281/zenodo.24330220`](https://doi.org/10.5281/zenodo.24330220)) |
| **Author Researcher Profile** | Gerald Dahlberg Jr. (ORCID) | Author identity & publication record linking Run 43, DEE theory, and the plasma verification technical note. | [`orcid.org/0009-0001-0672-7636`](https://orcid.org/0009-0001-0672-7636) |

---

### Table 3: External Literature & Theoretical Anchors (Shared Bibliography)
*Published physics, numerical relativity, and V&V works referenced across both Jason’s SCRO manuscript and Gerald’s technical note.*

| Citation | Domain | Role in Cross-Validation | Link |
| :--- | :--- | :--- | :--- |
| **Pretorius (2005)**, *Class. Quantum Grav.* 22, 425–451 | Numerical Relativity | Foundational independent residual evaluation ($\mathcal{R}_{\alpha\beta}$) and convergence factor $Q_{\mathcal{R}}$. | [`doi.org/10.1088/0264-9381/22/2/014`](https://doi.org/10.1088/0264-9381/22/2/014) |
| **Babiuc et al. (2008)**, *Class. Quantum Grav.* 25, 114012 | Numerical Relativity | Apples-with-Apples standard testbeds (gauge waves, ADM independent residual checks). | [`doi.org/10.1088/0264-9381/25/11/114012`](https://doi.org/10.1088/0264-9381/25/11/114012) |
| **Roache (1998, 2002)**, *J. Fluids Eng.* 124(1), 4–10 | Verification & Validation | Method of Manufactured Solutions (MMS) & formal separation of convergence vs. continuum consistency. | [`doi.org/10.1115/1.1436090`](https://doi.org/10.1115/1.1436090) |
| **Rinne, Lindblom, & Scheel (2007)**, *CQG* 24, 4053 | Boundary Verification | Independent residual testing of outer boundary treatments in Einstein evolution. | [`doi.org/10.1088/0264-9381/24/16/006`](https://doi.org/10.1088/0264-9381/24/16/006) |
| **Kidder et al. (2005)**, *Phys. Rev. D* 71, 064020 | Boundary Conditions | Constraint-preserving boundary conditions for hyperbolic Einstein evolution systems. | [`doi.org/10.1103/PhysRevD.71.064020`](https://doi.org/10.1103/PhysRevD.71.064020) |
| **Calabrese et al. (2006)**, *CQG* 23(8), S7–S16 | Boundary Techniques | Maximally dissipative boundary conditions and localized boundary error analysis. | [`doi.org/10.1088/0264-9381/23/8/S02`](https://doi.org/10.1088/0264-9381/23/8/S02) |
| **Bona et al. (2004)**, *PRD* 69, 064036 | Z4 Formulation | General-covariant Z4 formalism with auxiliary constraint propagation. | [`doi.org/10.1103/PhysRevD.69.064036`](https://doi.org/10.1103/PhysRevD.69.064036) |
| **Alic et al. (2012)**, *PRD* 85, 064040 | CCZ4 Damping | Conformal covariant Z4 formulation with constraint-violation damping ($\kappa_1, \kappa_2$). | [`doi.org/10.1103/PhysRevD.85.064040`](https://doi.org/10.1103/PhysRevD.85.064040) |
| **Teukolsky (1982)**, *PRD* 26, 745–757 | Linearized Gravity | Analytic quadrupolar gravitational wave testbed (and Isaacson $O(A^2)$ leakage test). | [`doi.org/10.1103/PhysRevD.26.745`](https://doi.org/10.1103/PhysRevD.26.745) |
| **Oppenheimer & Volkoff (1939)**, *Phys. Rev.* 55, 374 | Relativistic Fluids | TOV hydrostatic equilibrium benchmark for coupled matter-geometry checks. | [`doi.org/10.1103/PhysRev.55.374`](https://doi.org/10.1103/PhysRev.55.374) |
| **Fitzpatrick**, *Plasma Physics Lecture Notes* | Plasma Physics | Unmagnetized cold electron plasma dispersion $\omega^2 = \omega_p^2 + c^2 k^2$ (cited in Dahlberg Note `[1]`). | [`farside.ph.utexas.edu/.../node72.html`](https://farside.ph.utexas.edu/teaching/plasma/lectures1/node72.html) |
| **Dodin**, *Intro. to Plasma Physics* | Plasma Physics | Cold nonmagnetized plasma constitutive response (cited in Dahlberg Note `[2]`). | [`princeton.edu/~idodin/ast553/main.pdf`](https://www.princeton.edu/~idodin/ast553/main.pdf) |
| **Mandel (1965)**; **Uhlmann (1976)**; **Bures (1969)** | Tensor & Info Geometry | Orthonormal 6D symmetric tensor vectorization ($3\times 3 \leftrightarrow \mathbb{R}^6$), fidelity $F$, and Bures distance $D_B$. | Cited in SCRO Paper `[12–14]` |
