# SCRO Outstanding Requirements

Consolidated todo list across the three workstreams. Status verified against the
working tree and a live `--self-test` run on **2026-12-08**, not taken on trust
from prior summaries.

**Verified baseline at time of writing**

```
python3 scro_harness.py --self-test --baseline cert_baseline.json
  Totals: 749 reported -> 715 passed, 0 failed, 31 skipped, 3 xfailed
  Suites: all 9 at rc=0 (harness_unit_tests 309 passed, 31 skipped, 1 deselected)
  Abort gates: 15/15 operators, ['FD4', 'FD6', 'FFT'], ['one_sided', 'periodic']
  requirements_coverage.complete = true; operators_missing = []
  certificate_sha256          -> ce7befef9abdea3f1179bb078084855a3d6c7f569593145c0451265e737ada59
  cert.json                 -> rewritten
  requirements_coverage.json -> written
  cert_baseline.json        -> committed; --baseline diff reports OK
```

The earlier `689 passed` figure is superseded — it predates the 31 Phase 1.3
lock tests and the 25 additional tests that landed alongside them.

| Roadmap | Completion | Blocker for external work |
|---|---|---|
| Harness / Transport / ScroGraphQL | ~95% | No |
| Rust ABI v2 / Scientific release | ~30% | **Yes** |

---

## 0. Client Commitment — Run 43 Cross-Validation (Gerald Dahlberg Jr)

This is the commitment that gates the public scientific claim, and it is the one
that cannot be met on ABI v1. Tracked first because it drives priority for
everything in Section 2.

Jason's 1:02 PM message committed to completing **both** of the following before
Run 43 proceeds:

- [ ] **`scro_curvature_4d` integration** — ship a finalized, validated 4D
      curvature-from-metric reconstruction inside the main framework
      (referenced as a gap in Table 2 of the paper).
- [ ] **Exact Einstein & 3+1 derivations** — full 3+1 split, constraint
      projections, and metric-to-residual verification against analytical
      solutions, before claiming end-to-end independence.

Gerald's stated requirements for the experiment:

- [ ] Frozen **Run 43** baseline: 12/12 verification cases, minimum observed
      convergence order **~1.74085**, replay reproducibility.
- [ ] Target boundary truncation behavior, operator consistency, independent
      residual evaluation, grid refinement at resolutions **8, 16, 32, 64**.
- [ ] Maintain **strict computational independence** — no reuse of the external
      solver's internal residual machinery.

- [ ] **Follow up with Gerald** once `scro_curvature_4d` + the Einstein suite are
      published and verified. (Promised "shortly"; currently outstanding.)

> Note: Run 43 stays frozen and unchanged on Gerald's side. Do not request
> reprocessed data — SCRO must ingest what exists.

---

## 1. Harness, Transport & ScroGraphQL API — ~95%

### 1.1 Already complete (verified this session)

- [x] Unified core + dual transport (`server/scro_harness_core.py`,
      `scro_flat_interface.py`), single `SCROHarness`, `RequirementLedger`,
      canonical `_scro_file_*` sharing, `--scro-transport=direct|flat|both`.
- [x] 9 validation suites migrated and green (689 passed, 0 failed).
- [x] Certificate ledger integration: `SCRO_REQUIREMENTS_OUT`,
      `_aggregate_requirements`, `requirements_coverage` in `cert.json`,
      `--emit-requirements`, `--baseline`, `diff_against_baseline()`.
- [x] `scro_validation/conftest.py` `SCRO_REQUIREMENTS_OUT` hook.
- [x] `scro_validation/test_harness_discriminating.py` committed and green (47 passed).
- [x] `tests/test_harness_selftest.py` committed and green (283 passed).
- [x] ScroGraphQL production API hardened: 1h HS256 tokens, 100-item/30s burst
      limiting, 8 MB / 4M-element tensor guards, blocked admin ops,
      arm64 Linux build script.
- [x] `ScroGraphQL/README.md` client-facing polish (PASS status, real
      differencing op names, `arrayEncoding` semantics).
- [x] CI removed (`periodic-validation.yml`, `periodic_validation_driver.py`).

### 1.2 Remaining

- [ ] **Seed the initial baseline** — `cert_baseline.json` does not exist.
      Generate it, then verify `--baseline` passes cleanly.
- [ ] **Deploy ScroGraphQL** with Linux arm64 `libscro.so` and run a live smoke
      test against `https://scro.betaprecision.com`.
      Live service still reports `abiVersion: 1`; re-check after the ABI v2 build.
- [ ] **Decide on orphaned artifacts** left by CI removal: `baselines/` (untracked,
      now git-ignored) and `requirements_coverage.json` — delete or keep.
- [ ] **(Optional) Drift guard** between `./server` (tracked source) and
      `ScroGraphQL/server/` (untracked vendored snapshot). They have diverged
      (226 / 40 / 7 differing lines) and nothing currently detects it.
- [ ] `cert.json` has uncommitted local changes — commit or discard.

---

## 2. Rust Engine ABI v2 & Scientific Release — ~30%

All Python/server/validation scaffolding is done. The Rust work is entirely ahead.
`scro_abi_version()` still returns `1`.

### Phase 1.3 — Gating Locks (COMPLETE, `fb60272`)

Landed with **no `scro.rs` edits**, as instructed. All four files pass under
`--self-test` (26 passed, 5 skipped).

- [x] `tests/test_diffgeo_ndim.py` — **Lock A**: bit-identical 3D (10 passed).
- [x] `tests/test_metric_inverse_near_singular.py` — cofactor inverse guard (8 passed).
- [x] `tests/test_swi_op_16_envelope.py` — **Lock B** (5 skipped until Phase 2.2).
- [x] `tests/test_op04_arithmetic_guard.py` — arithmetic sign guard (8 passed).

Two deliberate deviations from the roadmap sketch, both recorded in Roadmap §1.3:

- **Lock A** stores goldens as SHA-256 over raw little-endian float64 bytes
  (`tests/diffgeo_3d_golden.json`) rather than pickled arrays, since `scro.rs`
  exposes no test-only entry points. Still byte-exact and 1-ULP sensitive.
  `SCRO_REGEN_GOLDEN=1` rewrites then **fails on purpose**.
- **Lock B** uses `skip`, not `xfail`, so it cannot turn green without anyone
  asserting the envelope.

Mutation-tested rather than assumed: corrupting one Lock A digest trips the gate
(`1 failed, 9 passed`), and the baseline guards were verified in both directions
for ABI version, symbol removal, suite removal, passed-count drop, scheme
coverage drop, and `non_finite` increase.

**Expected future red — do not relax:**

- [ ] `test_near_singular_is_currently_accepted` is *designed* to fail at
      **Phase 2.1b** when the relative singularity guard lands. The flip is the
      success signal; note it in the Phase 3 release notes.
- [ ] Regenerate `tests/diffgeo_3d_golden.json` **immediately before** Phase 2.1a
      starts, against the final pre-refactor image.
- [ ] `test_swi_op_16_envelope.py` activates by capability probe at **Phase 2.2**.

### Phase 2 — `scro.rs` ABI v2 (NOT STARTED)

- [ ] Generalize `diffgeo` to `dim ∈ {3, 4}`:
      - 4×4 cofactor inverse
      - relative singularity guard
      - one-sided FD4/FD6
      - cylindrical regularity
- [ ] Native `swi_op_16_curvature_4d` + 3+1 ADM split.
- [ ] Close **OP_15** (spin-2 Teukolsky).
- [ ] Close **OP_10 / OP_18** (dynamic Maxwell).
- [ ] Close **OP_16** (Z4/CCZ4).
- [ ] Close **ICRO-4** (multi-mode latent lifting).
- [ ] Close **OP_06** (`rho_adm` / `S_trace`, currently inert).
- [ ] Close **OP_14** (norm alignment).

**Verified 3D-lock blockers still present in the private `scro.rs`:** 0 hardcoded
`0..3` index loops, and no `spatial_of_44` / `metric_inverse_44` / `dim == 4`
markers. Phase 2 work has not begun.

### Phase 3 — ABI v2 Build (NOT STARTED)

- [ ] Compile ABI v2 `libscro.dylib` (macOS) + `libscro.so` (Linux arm64).
- [ ] Bump `scro_harness.py` `_ABI_VERSION = 2` (currently `1`, line 75).
- [ ] Resolve `scro_validation/test_historical_validation.py:48` — asserts
      `scro.rs` is **absent** from the public tree. Decide the packaging policy
      before shipping sources.
- [ ] Restore `docs/main.tex` (missing from tree).
- [ ] Verify `.so` links against Amazon Linux 2023 glibc 2.34 inside the Lambda
      image before deploying.

### Phase 4 — Parity & Run 43 (PREPARED)

- [x] `audit_external_snapshot` wired in `scro_flat_interface.py`.
- [ ] **Run 43 ingest** — `run43_ingest.py` -> `REPORT_run43.md` /
      `cert_run43.json`. File does not exist yet.
- [ ] `defect_detection_experiment.py` upgrade. File does not exist yet.
- [ ] ABI v2 oracle parity runs.

### Phase 5 — Re-certification & Sync (NOT STARTED)

- [ ] Re-run `--self-test` for an ABI v2 `cert.json`.
- [ ] Regenerate paper figures / PDF / `README.md`.
- [ ] Sync the public repo.

---

## 3. Private Working Copy Housekeeping

Path: `~/PersonalProjects/Hilbert_Space/HamiltonianMomentum/SpectralContinuumResidualOperator/`
(not a git repo; holds the private `scro.rs` source).

- [x] OP_11 patch **already applied** to `scro.rs` — "eleven SWI operators"
      header present, `ICROSelfCheckWarning` -> `SCROSelfCheckWarning` done.
- [x] `libscro.dylib` rebuilt from current source (`_scro_swi_op_11` exported, ABI 1).
- [ ] **Delete `scro_new.rs`** — it is not Rust. It is a consumed shell script that
      writes `apply_op11_to_scro.py`; its patch is already applied. Stale and
      misleading by filename.
- [ ] Decide on `scro.rs.bak` (125 KB, pre-OP_11 snapshot) — keep as rollback or remove.
- [ ] Confirm this copy is the authoritative `scro.rs` source, since the public
      repo intentionally ships no Rust.

---

## 4. Documentation Debt

- [ ] `docs/experiments/integrations/report.md:734–751, 913` still describes the
      `scro.rs`-presence assertion as a live red. Current tree makes it pass
      (file absent). Mark resolved.
- [ ] `docs/experiments/integrations/Roadmap.md:23` quotes a stale baseline
      (`366 passed, 1 failed`). Current measured baseline is **689 passed, 0 failed
      across 9 suites**.

---

## Suggested Order

1. **Phase 1.3 locks** — cheapest, unblocks everything else, and prevents silent
   regressions in the 689-test baseline.
2. **Phase 2 `scro.rs` ABI v2** — the only path to the Run 43 commitment.
3. **ScroGraphQL redeploy** — the remaining item on Roadmap 1. (Baseline seed
   is now done: `cert_baseline.json` is committed and `--baseline` reports OK.)
   Note `--baseline` only *compares*; seeding is a copy of `cert.json`.
4. **Phase 3–5** — build, parity, re-certification, sync.
5. **Housekeeping / docs** — opportunistically, whenever the tree is otherwise clean.
