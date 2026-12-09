<p align="center">
  <img src="SCRO_HEADER.png" alt="Spectral Continuum Residual Operator" width="100%"
       style="border-radius: 16px; display: block;">
</p>

<h1 align="center">Spectral Continuum Residual Operator (SCRO)</h1>

<p align="center">
  <a href="scro_validation/"><img src="https://img.shields.io/badge/Regression%20Suites-893%20Tests%20%2F%203%20xfail-success?style=flat-square" alt="Validation Suite"></a>
  <a href="#c-abi-specification-libscrodylib"><img src="https://img.shields.io/badge/ABI-v1%20Stable-blue?style=flat-square" alt="ABI Version"></a>
  <a href="scro_harness.py"><img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-blue?style=flat-square" alt="Python Version"></a>
  <a href="https://einsteintoolkit.org/"><img src="https://img.shields.io/badge/External%20Ingest-Einstein%20Toolkit%20(ADMBase)-teal?style=flat-square" alt="Einstein Toolkit ADMBase"></a>
  <a href="https://pypi.org/project/pynr/"><img src="https://img.shields.io/badge/Cross--Code%20Suite-pyNR%20(Carpet%20HDF5)-teal?style=flat-square" alt="pyNR Cross-Validation"></a>
  <a href="#licence-and-evaluation-window"><img src="https://img.shields.io/badge/License%20Status-Active%20(Expires%202027--06--01)-brightgreen?style=flat-square" alt="License Gate"></a>
  <a href="#cryptographic-provenance--audit"><img src="https://img.shields.io/badge/Cert%20SHA--256-recomputed%20per%20run-black?style=flat-square" alt="Certificate SHA-256"></a>
  <a href="https://doi.org/10.5281/zenodo.24945497"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24945497-blue?style=flat-square" alt="DOI 10.5281/zenodo.24945497"></a>
  <a href="https://www.linkedin.com/pulse/spectral-continuum-residual-operator-jason-mullings-d0lbf"><img src="https://img.shields.io/badge/Article-LinkedIn-0A66C2?style=flat-square&logo=linkedin" alt="LinkedIn Article"></a>
</p>

**A native-compiled residual-evaluation harness for numerical relativity, relativistic hydrodynamics, and boundary-localized plasma electrodynamics.**

> **Scope notice.** This is a functionality-verified evaluation harness. Every test it runs is named in
> the self-test certificate — see [Validated Behaviour](#validated-behaviour). External cross-code suites
> are environment-gated: when external simulation datasets or optional solvers are absent, those gates are
> recorded explicitly as `NOT_EVALUATED` / `skipped` rather than counted as external validation passes.

**External validation integrations:**
* **[Einstein Toolkit](https://einsteintoolkit.org/)** ([`scro_validation/test_einstein_toolkit_crossvalidation.py`](scro_validation/test_einstein_toolkit_crossvalidation.py)) — canonical `ADMBase` ingestion via `kuibit` (`SimDir`) and Carpet/CarpetX HDF5 with strict metadata verification, ghost-zone reconciliation, independent 7-stage ADM reconstruction, aligned temporal-derivative evolution checks (`OP_05`, `OP_06`, `OP_14`), and multi-resolution convergence gates (`SCRO_ET_SIMDIR` / `SCRO_ET_HDF5` / `SCRO_ET_SIMDIRS` / `SCRO_ET_HDF5_SERIES`).
* **[pyNR](https://pypi.org/project/pynr/)** ([`scro_validation/test_pynr_crossvalidation.py`](scro_validation/test_pynr_crossvalidation.py)) — independent external 3+1 ADM solver cross-validation consuming `pynr` Carpet HDF5 output with axis-order restoration, gauge-wave constraint/curvature/evolution cross-checks, puncture-aware Schwarzschild exterior verification, and three-resolution convergence ladders (`SCRO_PYNR_SIMDIR` / `SCRO_PYNR_BH_SIMDIR` / `SCRO_PYNR_SIMDIRS`, or `SCRO_PYNR_ALLOW_LIVE=1`).

**Publication:** [Spectral Continuum Residual Operator: Dual-Record Verification Architecture for Numerical Relativity](https://doi.org/10.5281/zenodo.24945497) — Working paper, v1.0.1 (Zenodo, 2026-12-07), DOI `10.5281/zenodo.24945497`.
**Overview article:** [Spectral Continuum Residual Operator (LinkedIn)](https://www.linkedin.com/pulse/spectral-continuum-residual-operator-jason-mullings-d0lbf).

```
┌────────────────────────────────────────────────────────────────────────────────────────────────┐
│                             SPECTRAL CONTINUUM RESIDUAL OPERATOR                               │
│                                                                                                │
│   "Does this simulation converge to the continuum equations you think it does,                 │
│    or merely to its own discrete stencil?"                                                     │
└───────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                │
                 ┌──────────────────────────────┴──────────────────────────────┐
                 ▼                                                             ▼
┌─────────────────────────────────────────────────┐ ┌─────────────────────────────────────────────────┐
│              PHYSICAL RESIDUAL LAYER            │ │         LATENT WORKSPACE (ENCAPSULATED)         │
│         (Raw Scale & Continuum PDEs)            │ │       (Information Geometry, scalars only)      │
├─────────────────────────────────────────────────┤ ├─────────────────────────────────────────────────┤
│ • Decoupled dual-differentiators (FD4, FD6, FFT)│ │ • Norm-preserving lifts of residual tensors     │
│ • Raw continuum residuals (OP_01 - OP_10, OP_14)│ │ • Per-engine opaque tokens; bounded registry    │
│ • Validated dynamic range: 10^-150 to 10^+150   │ │ • Fidelity, Bures distance, entropy: scalars    │
│ • Convergence factors (Q_R, p_obs) from theory  │ │ • Identical states compare at distance 0        │
│ • 4-subdomain spatial partition (Dahlberg 2026) │ │ • No matrix ever crosses the ABI                │
└─────────────────────────────────────────────────┘ └─────────────────────────────────────────────────┘
```

---

## Contents

1. [Executive Summary](#executive-summary)
2. [Repository Architecture](#repository-architecture)
3. [Verified Test Matrix](#verified-test-matrix)
4. [Core Theoretical Framework](#core-theoretical-framework)
5. [Operator Catalog](#operator-catalog)
6. [Einstein, 4D Curvature and ADM Validation](#einstein-4d-curvature-and-adm-validation)
7. [C ABI Specification](#c-abi-specification-libscrodylib)
8. [Quick Start & Installation](#quick-start--installation)
9. [Running the Verification Suites](#running-the-verification-suites)
10. [Integration](#integration)
11. [Cryptographic Provenance & Audit](#cryptographic-provenance--audit)
12. [Validated Behaviour](#validated-behaviour)
13. [Evidence for Defect Detection and Convergence](#evidence-for-defect-detection-and-convergence)
14. [Figures](#figures)
15. [Licence and Evaluation Window](#licence-and-evaluation-window)
16. [Scientific Citations & Historical Lineage](#scientific-citations--historical-lineage)
17. [License](#license)

---

## Executive Summary

The **Spectral Continuum Residual Operator (SCRO)** is a verification and validation (V&V) engine designed to address the **"false convergence" problem** in computational field theories. Standard numerical relativity simulations often test self-convergence ($u_h - u_{2h}$), which can mask stencil bugs, constraint-damping artifacts, or boundary reflections that converge smoothly to the *wrong* continuum system.

SCRO decouples the evaluation of governing continuum equations from the discrete solver that generated the data:

1. **Physical Dual-Record Evaluation:** Primitive fields ($\gamma_{ij}, K_{ij}, \alpha, \beta^i, \Phi, \mathbf{E}, \mathbf{B}, \mathbf{J}$) are independently reconstructed and differentiated using dual stencils (FD4, FD6, Fourier Spectral) that the solver did not use.
2. **Encapsulated Latent Workspace:** Each physical residual is mapped by a norm-preserving lift into a latent workspace that lives entirely inside the engine. Callers receive only sanitised scalars and an opaque token; the workspace itself is never exposed.
3. **Information-Geometric Consistency:** Compatibility across disparate physical sectors (gravity, scalar matter, plasma currents) is evaluated through token-only comparisons that return Uhlmann fidelity and Bures distance, alongside per-record von Neumann entropy, without numeric overflow.
4. **Native C ABI Hardening:** Core tensor contractions and the latent workspace are compiled into a native dynamic library (`libscro.dylib`), enforcing strict memory protection and complete isolation of latent state.

---

## Repository Architecture

```text
SpectralContinuumResidualOperator/
├── libscro.dylib                  # Native compiled engine (ARM64 / x86_64, ABI v1)
├── scro_harness.py                # Python ctypes interface, high-level API & CLI
├── scro_interface.py              # Flat (untyped dictionary) dispatch transport
├── LICENSE                        # BetaPrecision Source-Available License 1.0
├── docs/
│   ├── experiments/               # Defect-detection, gauge-wave convergence, Ricci derivation,
│   │                              #   Isaacson leakage and Einstein waveform scripts (+ JSON results)
│   └── figures/                   # Figures generated from live SCRO execution
├── scro_validation/               # Physics & literature validation suites (502 tests, 10 suites)
│   ├── conftest.py                # Shared fixtures, exact metrics, and tolerances
│   ├── test_historical_validation.py       # Frozen ABI surface, historical arities (66)
│   ├── test_present_validation.py          # Dual-record invariants, Pretorius Q_R, Z4, coupled union (42)
│   ├── test_independent_validation.py      # Decoupled FD4/FD6/FFT, tensor calculus, latent metric axioms (92)
│   ├── test_einstein_validation.py         # 13 analytic spacetimes, Bianchi, Gauss–Codazzi, BSSN, OP_11 (133)
│   ├── test_ADM_validation.py              # OP_19 sectors and ADM differential geometry (62)
│   ├── test_engine_agreement.py            # Cross-engine agreement (31)
│   ├── test_harness_discriminating.py      # Mutation gates (47)
│   ├── test_literature_crossvalidation.py  # Babiuc, Teukolsky, Bona, TOV, Dahlberg, Pretorius (16)
│   ├── test_symbolic_equations.py          # sympy identities (7)
│   └── test_dahlberg_plasma_validation.py  # External-reference plasma benchmark (6)
└── tests/                         # Engine & harness unit tests (351 tests: 346 passed, 5 skipped)
    ├── conftest.py
    ├── test_harness_cli.py        # CLI argument parsing, JSON export, exit codes
    ├── test_harness_edges.py      # Non-finite inputs, condition numbers up to 10^12, float boundaries
    ├── test_harness_engine.py     # Engine allocation, cloning, lifetime, thread safety
    ├── test_harness_fields.py     # Component-major tensor array wrappers and stride validations
    ├── test_harness_loading.py    # Library discovery, symbol resolution, ABI version handshake
    ├── test_harness_operators.py  # OP_01 through OP_10 + OP_14 operator invocation contracts
    ├── test_harness_selftest.py   # Library self-check verification and warning suppression
    ├── test_validation_suite.py   # Suite orchestration and certificate generation
    └── test_swi_op_16_envelope.py # swi_op_16_curvature_4d envelope contract (ABI-gated skips)
```

---

## Verified Test Matrix

As measured on Python 3.14.10 / Darwin (Apple Silicon, ARM64) against `libscro.dylib` SHA-256 `78d7635e…15f3e7`, `python3 -m pytest scro_validation tests` collects **853 tests: 845 pass, 5 skip, 3 are strict `xfail`, 0 fail** — of which **502 are validation tests** across the ten `scro_validation` suites and 351 are harness unit tests. These numbers measure *functional regression* against the shipped binary:

| Test Suite | Module | Collected | Passed | xfail | Skip | Failed | Primary Focus |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Historical Validation** | `scro_validation.test_historical_validation` | 66 | 66 | 0 | 0 | 0 | Frozen ABI surface, historical operator arities, `from_fields` contract |
| **Present Validation** | `scro_validation.test_present_validation` | 42 | 40 | 2 | 0 | 0 | Operator availability, reconstruction schemes, Z4 damping, Pretorius order, coupled union, latent-metric scope |
| **Independent Validation** | `scro_validation.test_independent_validation` | 92 | 92 | 0 | 0 | 0 | Decoupled FD4/FD6/FFT, per-axis differentiation, latent metric axioms, ADM constraint bounds |
| **Einstein 4D Curvature** | `scro_validation.test_einstein_validation` | 133 | 133 | 0 | 0 | 0 | Exact 4D reference core (13 analytic spacetimes), Bianchi, Gauss–Codazzi, ADM evolution, BSSN, initial data, `OP_01`/`OP_02` bridge, `OP_11` curvature-from-metric |
| **ADM 3+1 / OP_19 Sectors** | `scro_validation.test_ADM_validation` | 62 | 62 | 0 | 0 | 0 | `OP_19` facade guard rails, ADM_31/MAXWELL/SPIN2/Z4 residual schema, per-sector native routing, ADM differential geometry |
| **Engine Agreement** | `scro_validation.test_engine_agreement` | 31 | 31 | 0 | 0 | 0 | Cross-engine Ricci, Hamiltonian contraction, symmetry and flat-space agreement |
| **Harness Discriminating** | `scro_validation.test_harness_discriminating` | 47 | 47 | 0 | 0 | 0 | Mutation gates: each check must *reject* a deliberately broken engine |
| **Literature Cross-validation** | `scro_validation.test_literature_crossvalidation` | 16 | 16 | 0 | 0 | 0 | Bidirectional Babiuc, Teukolsky, Bona, TOV, Dahlberg and Pretorius benchmarks |
| **Symbolic Equations** | `scro_validation.test_symbolic_equations` | 7 | 7 | 0 | 0 | 0 | `sympy` stencil weights, safe-RMS identity, ADM block identities |
| **Dahlberg Plasma Benchmark** | `scro_validation.test_dahlberg_plasma_validation` | 6 | 5 | 1 | 0 | 0 | External-reference dispersion recovery; explicit $\omega^2 = \omega_p^2 + c^2k^2$ gate; manufactured solution, refinement order, band sensitivity, roundoff floor; dynamic-sheath gate |
| **Harness Unit Suite** | `tests.*` | 351 | 346 | 0 | 5 | 0 | Native ABI bindings, memory management, thread contention, certificate verification, black-box audit |
| **TOTALS** | **11 Suites** | **853** | **845** | **3** | **5** | **0** | **0 failures across all executed tests** |

Under `--self-test` the same code reports **818 passed, 3 xfailed, 31 skipped, 0 failed across 11 suites**. That harness sets `SCRO_SELFTEST_CHILD=1` in each child, which makes 26 additional tests skip themselves (a nested `--self-test` child must not certify itself), and it deselects `test_cli_self_test_writes_a_verifiable_certificate` to avoid recursing into itself. The 31 self-test skips are therefore **26 anti-recursion skips** plus the **5 ABI-gated skips** for `swi_op_16_curvature_4d`, which is not yet on the v1 engine surface. They are counted as skips, never as passes.

The three strict `xfail` gates are:

1. `test_teukolsky_wave_residual_vanishes_for_a_source_free_tt_wave` — `OP_15` is an alias to scalar Klein–Gordon `OP_09`, not a spin-2 operator.
2. `test_schwarzschild_static_slice_responds_to_the_mass_parameter` — the Schwarzschild slice ignores $M_{\text{source}}$.
3. `test_dahlberg_step1_sheath_residual_converges_on_the_exact_wave` — `OP_10` is a static sheath gate, omitting $\varepsilon_0 \partial_t E$ and $\nabla \cdot B$.

A plain `pytest` run collects the deselected test normally and therefore reports 853 items against the certificate's 852.

---

## Core Theoretical Framework

### 1. Dual-Record Paradigm

Every operator evaluation produces a dual-record artifact:

* **Physical Residual Record:** Un-normalized continuum residual metrics preserving raw physical magnitudes, dimensional units ($[L^{-1}], [L^{-2}], [L^{-3}]$), spatial coordinate distributions, and grid truncation norms.
* **Latent Representation:** A scale-free companion state held privately by the engine. It is reachable only through an opaque token and through scalar comparison invariants (fidelity, distance, entropy).

### 2. Encapsulated Latent Workspace

The latent workspace is the part of the engine that carries cross-sector information geometry. Its design constraints are enforced by the compiled image rather than by convention:

* **Encapsulation.** No export returns latent state, and the residual record has no field that could hold it. Callers compare two states by passing two tokens to `compare_latent_states`, which returns scalars only.
* **Scale separation.** The latent representation is normalised independently of the physical record, so scale-normalisation artefacts cannot leak back into continuum solvers (the Dual-Record Principle).
* **Metric hygiene.** A state compared with itself returns a distance of exactly `0.0` and a fidelity of exactly `1.0`, rather than reporting round-off as geometry. The comparison is order-invariant.
* **Bounded registry.** Tokens are per-engine and live in a bounded least-recently-used registry. An evicted or foreign token fails loudly with a key error and is never silently resurrected.
* **Scope.** The distance is a pseudometric across operators whose residual lifts are one-dimensional (see [Validated Behaviour](#validated-behaviour)); the triangle inequality is only claimed over matching latent dimension.

---

## Operator Catalog

SCRO exposes **11 primitive** differential operators conforming to the Semantic Word Instruction (SWI) standard (`OP_01`–`OP_10` and `OP_14`), plus two **composition** operators (`OP_11` and `OP_19`):

| Operator ID | Expression / Mathematical Definition | Physical Sector | Units |
| :--- | :--- | :--- | :--- |
| **`OP_01`** | $G_{\mu\nu} - 8\pi T_{\mu\nu}$ | Full 4D Spacetime Einstein Field Equation | $[L^{-2}]$ |
| **`OP_02`** | $R_{\alpha\beta} - 8\pi (T_{\alpha\beta} - \frac{1}{2} g_{\alpha\beta} T)$ | Trace-Reversed Ricci / FLRW Evolution | $[L^{-2}]$ |
| **`OP_03`** | $R_3 + K^2 - K_{ij} K^{ij} - 16\pi \rho_{\text{ADM}}$ | ADM 3+1 Hamiltonian Constraint | $[L^{-2}]$ |
| **`OP_04`** | $D_j(K^{ij} - \gamma^{ij} K) - 8\pi j^i$ | ADM 3+1 Momentum Vector Constraint | $[L^{-2}]$ |
| **`OP_05`** | $\partial_t \gamma_{ij} - \mathcal{L}_\beta \gamma_{ij} + 2\alpha K_{ij}$ | Kinematic Metric Evolution Law | $[L^{-1}]$ |
| **`OP_06`** | $\partial_t K_{ij} - \mathcal{L}_\beta K_{ij} + D_i D_j \alpha - \alpha [ R_{ij} - 2 K_{ik}K^k{}_j + K K_{ij} - 8\pi \dots ]$ | Extrinsic Curvature Dynamic Evolution | $[L^{-2}]$ |
| **`OP_07`** | $\nabla_\mu T^{\mu\nu}$ | Covariant Stress-Energy Divergence | $[L^{-3}]$ |
| **`OP_08`** | $\Theta_{,i} - Z_i$ | Z4 / CCZ4 Auxiliary Hyperbolic Constraint Vector | $[L^{-1}]$ |
| **`OP_09`** | $\Box \Phi - V'(\Phi)$ | Nonlinear Klein–Gordon / Matter Inflaton | $[L^{-2}]$ |
| **`OP_10`** | $\mathcal{B}[\mathcal{R}] \equiv \text{Gate}(r) \cdot \mathcal{R}$ | Boundary-Localized Plasma Sheath Filter | $[\mathcal{R}]$ (gate dimensionless) |
| **`OP_14`** | $\big(\mathcal{E}^{(\gamma)},\, \mathcal{E}^{(K)}\big)$ | Coupled ADM Evolution Block (kinematic + extrinsic) | $[L^{-1}]$ and $[L^{-2}]$ per block |
| **`OP_11`** | $G_{\mu\nu} - 8\pi T_{\mu\nu}$ on an explicit 4D grid | 4D Curvature-from-Metric Residual | $[L^{-2}]$ |
| **`OP_19`** | Per-sector residuals for `ADM_31`, `MAXWELL`, `SPIN2`, `Z4` | Unified Multi-Sector Residual Facade | Mixed (per sector) |

`OP_11` and `OP_19` are *composition* operators rather than additional primitives: `OP_11` assembles the
full 4D Einstein tensor from a supplied metric and matter tensor, and `OP_19` is a facade that owns the
guard rails and the vocabulary while every residual number is delegated to the native constraint
operators (`OP_03`, `OP_04`, `OP_08`, `OP_09`, `OP_10`, `OP_14`). Neither extends the frozen ABI symbol
set; both are multiplexed through the published entry points.

---

## Einstein, 4D Curvature and ADM Validation

Three suites carry the general-relativity content and are the strongest evidence that the operator
layer is a genuine discretisation of the continuum tensors rather than a self-consistent convention.
Together they contribute **242 of the 502 validation tests** (133 + 62 + 47).

### Exact-solution reference core (`test_einstein_validation.py`)

The suite carries a self-contained, dimension-generic numerical-relativity reference core that is
computed independently of `libscro`. It is built from `sympy`-derived exact metrics on **13 analytic
spacetimes**, and every engine claim is checked *against* that core rather than against itself:

| Family | Solutions |
| :--- | :--- |
| Vacuum | `flat_disguised`, `gauge_wave`, `schwarzschild`, `kerr_bl`, `schw_pg`, `pp_vac` |
| Matter / cosmological | `flrw_dust`, `flrw_stiff`, `flrw_rad`, `de_sitter`, `rn`, `pp_null` |
| Manufactured | `mms` (method of manufactured solutions) |

Checks are layered so that a wrong result cannot pass by construction:

- **Exact identities.** Each solution satisfies $G_{\mu\nu} = 8\pi T_{\mu\nu}$ with its declared
  physical source, and the source is separately proven non-vacuous where it should not be. A
  deliberately wrong coupling constant is visible to the reference, so the check is not vacuous.
- **Contracted Bianchi.** $\nabla_\mu G^{\mu\nu} = 0$ holds on every solution, and a non-conserved
  source is flagged by the same test.
- **Gauss–Codazzi and ADM evolution.** The Hamiltonian and momentum constraints equal the exact
  projections of the 4D Einstein tensor, and the $K_{ij}$ evolution equation — including the Lie
  derivative, shift and matter terms — holds on the exact solutions. Both checks are shown to be
  sensitive to a missing term.
- **BSSN.** Conformal decomposition identities are verified across six geometries (`mms`,
  `flat_disguised`, `kerr_bl`, `schw_pg`, `flrw_stiff`, `pp_vac`).
- **Initial data.** Brill–Lindquist time-symmetric data has a vanishing Hamiltonian constraint;
  Bowen–York data satisfies the momentum constraint on a puncture background. A wrong conformal
  weight of $K_{ij}$ violates the momentum constraint, so the gate discriminates.
- **Grid convergence.** Own-FD Hamiltonian and momentum residuals converge at the **design order** of
  each stencil — rate bands $[3.3, 4.7]$ for FD4 and $[4.6, 7.2]$ for FD6 on resolutions
  $n = 12, 16, 24, 32$.
- **Method-of-lines evolution.** A 1D relativistic gauge wave is evolved with RK4 and must match the
  exact solution at fourth order, with a gate that rejects a wrong gauge condition.

### 4D curvature from a metric (`TestOP11Curvature4D`)

`OP_11` computes $G_{\mu\nu} - 8\pi T_{\mu\nu}$ directly on a 4D grid. The suite exercises all three
native differentiation schemes (`fd4`, `fd6`, `fft`) and pins:

| Property | Gate |
| :--- | :--- |
| Flat spacetime | Exactly zero on every scheme |
| Vacuum metrics | All four health gates pass on exact vacuum solutions |
| Truncation vs. error | The residual on `flat_disguised` is FD4 *truncation*, not a defect |
| Derivative methods | Chain-rule and direct Christoffel-derivative paths agree in magnitude (ratio < 10) |
| Design order | FD4 → 4, FD6 → 6, asserted as an independent-scheme argument |
| Spectral convergence | Fourier residual collapses to $<10^{-9}$, rate $>8$ — far faster than any FD order |
| Matter coupling | $T_{\mu\nu}$ genuinely reaches the residual (no silent 3+1-only assembly) |
| Encapsulation | Only a sanitised `HSOResidualRecord` escapes; no arrays or registry state |
| Robustness | Non-finite metrics are rejected rather than silently zeroed; passing calls accumulate no diagnostics |
| Geometry | Curved, off-origin, one-sided grid with per-axis spacings |

The strongest of these is the convergence pair: because FD4, FD6 and Fourier are *independent*
discretisations of the same continuous residual, their agreement at their respective design orders
supports both consistency and the absence of any engine silently borrowing another's derivative.

### Unified multi-sector residuals (`test_ADM_validation.py`)

`OP_19` exposes four sectors through one entry point — `ADM_31`, `MAXWELL`, `SPIN2` and `Z4` — and the
suite pins four contract surfaces:

1. **Guard rails.** The $N=8$ coarse-stencil rule rejects FD6 below its cutoff *before* any stencil
   work (`ABIError`, not a silent downgrade); coordinate-mode aliases normalise; unknown coord modes,
   unknown sectors and unimplemented boundary modes all fail honestly rather than quietly downgrading.
2. **ADM physics.** $H$ and $M$ in the `ADM_31` sector are genuine `OP_03`/`OP_04` residuals, with the
   independent $16\pi$ / $8\pi$ matter couplings preserved. The constraints vanish on flat space and
   detect a non-solution.
3. **Encapsulation.** No arrays or registry state escape in the record; it serialises to RFC 8259 JSON.
4. **Residual schema.** Each sector emits *exactly* its documented key set, so a rename in the native
   layer fails here rather than in a downstream ingest:

| Sector | Documented residual keys | Native operator |
| :--- | :--- | :--- |
| `ADM_31` | `hamiltonian_max_abs`, `momentum_max_abs`, `momentum_invariant_max_abs`, `combined_max_abs` | `OP_14` (coupled union), fed by the `OP_03` Hamiltonian and `OP_04` momentum evaluators |
| `MAXWELL` | `ampere_maxwell_max_abs`, `faraday_max_abs`, `gauss_B_max_abs`, `gauss_E_max_abs`, `charge_max_abs`, `dt_gauss_e_max_abs`, `combined_max_abs` | `OP_10` (`evaluate_maxwell_plasma_boundary_from_fields`) |
| `SPIN2` | `wave_max_abs`, `trace_penalty_max_abs`, `divergence_penalty_max_abs`, `combined_max_abs` | `OP_09` |
| `Z4` | `theta_max_abs`, `z_i_max_abs`, `combined_max_abs` | `OP_08` (`swi_op_08_z4_auxiliary_constraint`) |

Each sector mints a distinct latent token, is individually addressable, and is verified to route
through **its own** native operator rather than through the ADM path — including a check that every
non-`ADM_31` sector responds to a broken extrinsic curvature with a non-zero residual.

### ADM differential geometry

The 3+1 tensor calculus that the constraint operators stand on is pinned separately:
Christoffel symbols vanish on flat space and are symmetric in the lower pair; the Ricci tensor vanishes
on flat space; covariant divergence contracts the upper index and annihilates a constant tensor; and
the lapse Hessian vanishes for constant lapse and is symmetric. `evaluate_adm_system_from_fields`
reports all three closures with its Hamiltonian slot matching `OP_03`.

---

## C ABI Specification (`libscro.dylib`)

The native core exports an unmanaged C ABI (version 1) with zero runtime dependencies beyond `libc` and `libm`. The export set is exactly 17 symbols, and none of them returns latent state:

```c
// Engine Lifecycle & Licensing
int32_t     scro_abi_version(void);
ScroEngine* scro_engine_new(double dx, int32_t target_dim, int32_t registry_max, int32_t emit_warnings);
ScroEngine* scro_engine_clone(const ScroEngine* engine);
void        scro_engine_free(ScroEngine* engine);
double      scro_engine_grid_spacing(const ScroEngine* engine);
int32_t     scro_licence_is_expired(int32_t year, int32_t month, int32_t day);

// Operator Evaluation & Differential Tools
int32_t     scro_swi_op(ScroEngine* engine, int32_t op_id, const ScroArray** inputs, int32_t num_inputs, ScroAuditRecord* out_record);
int32_t     scro_diff_tool(const ScroEngine* engine, int32_t tool_id, const ScroArray* in_arr, int32_t axis, ScroArray** out_arr);

// Latent Comparison (Token-Only) & Self-Check
int32_t     scro_compare_latent_states(ScroEngine* engine, const char* token_a, const char* token_b, double* out_fidelity, double* out_bures);
int32_t     scro_run_self_check(ScroEngine* engine, int32_t verbose, char** out_report_json);

// Memory & Error Management
void        scro_array_free(ScroArray* arr);
ScroArray*  scro_array_copy(const ScroArray* src);
int32_t     scro_array_ndim(const ScroArray* arr);
const int64_t* scro_array_shape(const ScroArray* arr);
void        scro_free_string(char* str);
int32_t     scro_last_error_code(void);
const char* scro_last_error_message(void);
```

---

## Quick Start & Installation

### Requirements

* macOS (Apple Silicon or Intel) or Linux (Ubuntu 22.04+, RHEL 9+)
* Python 3.10, 3.11, 3.12, or 3.14
* NumPy $\ge 1.22$
* pytest $\ge 7.0$ (for verification suite execution)

### 1. Verification of Native Library

Verify that `libscro.dylib` (or `libscro.so`) is present and matches its cryptographic digest:

```bash
# Check library integrity on macOS
shasum -a 256 libscro.dylib
# Expected: 78d7635e47b23b5d3fbc2c24fca71fd27a22e846a9e3e9460f491b4aed15f3e7
```

### 2. Basic Python Usage

```python
import numpy as np
from scro_harness import StandardGridSCRO, evaluate_adm_vacuum_hamiltonian

# Initialize SCRO engine with fundamental lattice spacing dx = 0.05
engine = StandardGridSCRO(dx=0.05, target_dim=9)

# 1. Synthesize 3+1 geometry fields on a 16^3 spatial lattice
N = 16
gamma = np.zeros((3, 3, N, N, N), dtype=np.float64)
K = np.zeros((3, 3, N, N, N), dtype=np.float64)
for i in range(3):
    gamma[i, i] = 1.0  # flat spatial slice

# 2. Evaluate the ADM vacuum Hamiltonian constraint (OP_03)
R_3 = np.zeros((N, N, N), dtype=np.float64)
K_trace = np.trace(K, axis1=0, axis2=1)
K_contract = np.sum(K * K, axis=(0, 1))

record = evaluate_adm_vacuum_hamiltonian(engine, R_3, K_trace, K_contract)

print(f"Operator: {record.operator_id}")
print(f"Mean Physical Residual: {record.mean_abs_residual:.4e} {record.units}")
print(f"Latent Von Neumann Entropy: {record.latent_entropy_nats:.4f} nats")
print(f"Latent Operator Token: {record.latent_operator_token}")
# Example output (the token suffix is random per call):
# Operator: OP_03_ADM_HAMILTONIAN_CONSTRAINT
# Mean Physical Residual: 0.0000e+00 geometric [L^-2]
# Latent Von Neumann Entropy: 0.0000 nats
# Latent Operator Token: HSO_OP03_e5b12a87c10f
```

### 3. Comparing Latent States (Token Interface)

Latent comparison needs operators whose residuals have more than one component. The scalar-valued
operators (`OP_03`, `OP_09`, `OP_10`) produce one-dimensional latent states, for which the distance is
identically zero. `OP_05` (a symmetric tensor residual) discriminates:

```python
from scro_harness import evaluate_spatial_metric_kinematics

alpha = np.ones((N, N, N), dtype=np.float64)
zero = np.zeros_like(gamma)

# Residual of the flat configuration
rec_flat = evaluate_spatial_metric_kinematics(engine, zero, zero, alpha, K)

# Introduce a small quadrupolar shear
K_perturbed = K.copy()
K_perturbed[0, 0] += 0.01
K_perturbed[1, 1] -= 0.01
rec_pert = evaluate_spatial_metric_kinematics(engine, zero, zero, alpha, K_perturbed)

# Compare states via opaque tokens (no matrix leaves the engine)
metrics = engine.compare_latent_states(
    rec_flat.latent_operator_token,
    rec_pert.latent_operator_token,
)

print(f"Uhlmann Root Fidelity: {metrics['uhlmann_fidelity']:.6f}")
print(f"Bures Geodesic Distance: {metrics['bures_distance']:.6f}")
```

Tokens are per-engine: a token minted by one engine cannot be compared on another, and a token evicted
from the bounded registry raises a key error rather than returning a stale result.

---

## Running the Verification Suites

The repository ships with an automated certification runner that validates the implementation against historical and contemporary standards:

```bash
# 1. Run the complete validation suites
pytest scro_validation/ -v

# 2. Run engine unit, harness, and ABI boundary tests
pytest tests/ -v

# 3. Run everything at once (this is the gate CI should enforce)
pytest scro_validation tests -q

# 4. Print the black-box V&V scorecard (no certificate written)
python scro_harness.py --audit-blackbox

# 5. Generate a signed validation certificate (JSON artifact)
python scro_harness.py --self-test --out cert.json

# 6. Re-verify an existing certificate's hash without re-running the suites
python scro_harness.py --self-test --verify

# 7. Strict type-check of the harness and the validation suite
python -m mypy --strict scro_harness.py scro_validation/
```

> **A note on `xfail`:** this repository deliberately ships a small number of
> `pytest.mark.xfail(strict=True)` gates. Each one records a *known, measured*
> architectural limitation of the engine (for example `OP_15` is an alias to
> the scalar Klein–Gordon `OP_09`, and `OP_10` is a static sheath gate rather
> than a time-dependent Maxwell operator). Strict `xfail` means the gate turns
> **red the moment the limitation is fixed**, forcing the test to be promoted
> to a real assertion. It also means a genuine regression cannot hide behind
> the marker. `xfailed` is a pass; `failed` is not.

### Expected Output (abridged; per-file dot counts are illustrative)

```text
============================= test session starts ==============================
platform darwin -- Python 3.14.10, pytest-9.2.0, pluggy-1.5.0
rootdir: /Users/.../SpectralContinuumResidualOperator
collected 853 items

scro_validation/test_historical_validation.py ............................        [ 7%]
scro_validation/test_present_validation.py ..............................         [ 12%]
scro_validation/test_independent_validation.py .........................          [ 23%]
scro_validation/test_einstein_validation.py .............................         [ 38%]
scro_validation/test_ADM_validation.py ..............................             [ 45%]
scro_validation/test_engine_agreement.py ...........................              [ 49%]
scro_validation/test_harness_discriminating.py ............................................... [ 54%]
scro_validation/test_literature_crossvalidation.py ...............                [ 56%]
scro_validation/test_symbolic_equations.py .......                                [ 57%]
scro_validation/test_dahlberg_plasma_validation.py ......                         [ 58%]
tests/ ...                                                                        [100%]

================== 845 passed, 5 skipped, 3 xfailed in 108.34s ===================
```

The suite is transport-parametrised. `--scro-transport` selects `direct` (typed API, the default),
`flat` (untyped dictionary dispatch through `scro_interface.py`) or `both`, which runs every OP_19
case twice and asserts the two transports produce identical records:

```bash
pytest --scro-transport=both scro_validation/test_ADM_validation.py -q   # 62 passed
```

### The black-box scorecard

`python scro_harness.py --audit-blackbox` prints a fourteen-row audit and exits
non-zero if any row is `FAIL`:

```text
[1] MATHEMATICAL STENCILS & DIFFERENTIATION
    - Stencil interior accuracy (FD4 vs analytic)      | PASS  | Error 3.9e-03
    - Multiaxial differentiation (Axes 0, 1, 2)        | PASS  | Max error 2.4e-04 across axes 0,1,2
    - Axial endpoint boundary treatment                | NOTE  | Interior O(h^4); edge planes also O(h^4) but ~10x larger constant
[2] LITERATURE BENCHMARKS (NON-CIRCULAR)
    - Pretorius (2005) Q_R Convergence                 | PASS  | Q_R = 2.00 (expected 2.0 for the OP_03 stencil)
    - Apples-with-Apples 1D Relativistic Gauge Wave    | PASS  | Kinematic error 7.8e-16
    - Dahlberg (2026) Plasma Observable Recovery       | PASS  | Phase constant recovered to 3.7e-06
    - Dahlberg (2026) Steps 2-5 Manufactured Solution  | PASS  | Residual converges at p = 4.00 (stencil order)
    - Dahlberg (2026) Band Sensitivity (step 4)        | PASS  | Uniform p = 4.00 across volume, interior, boundary band
    - Dahlberg (2026) Roundoff Floor (step 5)          | PASS  | Order withheld below 1e3*eps; never overclaimed
    - Dahlberg (2026) Dynamic Sheath Convergence       | XFAIL | OP_10 is a static sheath gate: omits eps_0 dE/dt and div(B)
[3] INFORMATION GEOMETRY (LATENT WORKSPACE)
    - Bures Metric Riemannian Triangle Inequality      | XFAIL | D_B is a pseudometric: it vanishes between distinct scalar fields (OP_09 is 1-D), so no strictly positive triangle inequality exists over mixed-dimension triads
    - Latent state invariants (unit trace, self-distance) | PASS  | |Tr(rho)-1| <= 0.0e+00, self-Bures <= 0.0e+00
[4] OPERATOR INTEGRITY AUDIT
    - Primitive SWI Operators                          | PASS  | 11 primitive operators exposed through the ABI (OP_01-OP_10, OP_14)
    - Aliased Operators (OP_15 Teukolsky, OP_12 Maxwell) | XFAIL | OP_15 (Teukolsky) aliases OP_09; OP_12 (Maxwell stress) aliases OP_07

AUDIT RESULT: 10 PASS, 3 XFAIL (DOCUMENTED ARCHITECTURAL LIMITS), 1 NOTE, 0 UNEXPECTED FAILURES
```

The scorecard's `Q_R = 2.00` is the value measured for the `OP_03` stencil in the Pretorius probe,
and it is reported as measured rather than rounded toward a design order. The fourth-order results in
`test_independent_validation.py` and in [Evidence statement](#evidence-statement) rows 2a–2b measure
different quantities (per-axis differentiation and exact-closed-form curvature error, respectively).
Each number is measured, not asserted.

---

## Integration

Every suite in this repository is pinned to the *shipped* artefacts — `scro_harness.py` and the compiled
image `libscro.dylib` — by importing them directly, never by re-deriving the physics in Python. This
section maps each public surface to the `test_*` functions that apply it, so a new integration can be
written against an already-proven contract.

### How the tests reach the application

| Layer | Where it lives | Tests reach it via |
| :--- | :--- | :--- |
| Native image | `libscro.dylib` / `.so` / `.dll` (override with `SCRO_LIB`, or `--build`) | `scro_harness._lib()` |
| CLI | `python scro_harness.py [--audit-blackbox \| --self-test \| --verify]` | `subprocess` running the real interpreter (`_run_cli` in `tests/test_harness_selftest.py`) |
| Python API | `StandardGridSCRO`, `HighOrderFD6SCRO`, `FourierSpectralSCRO`, `evaluate_*` | `import scro_harness as SCRO` (`scro_validation/__init__.py`) or `tests.conftest._load_harness()` |
| Shared fixtures | `tests/conftest.py` (`engine`, `any_engine`, `library`, `flat_metric`, `zeros`, `ones`), `scro_validation/conftest.py` (`lib`, `engine`, `symmetric3`, `symmetric4`) | pytest fixture injection |

The two `conftest` modules load the harness **by file path** (`spec_from_file_location`), so each suite
is independent: `tests/` can run without `scro_validation/` and vice versa. The validation suites use the
package-level import in `scro_validation/__init__.py`, which also pins `EXPECTED_ABI_VERSION` and the
17-symbol export set.

### Harness unit tests (`tests/`, 351 tests)

| Application surface | Pinned by | Representative tests |
| :--- | :--- | :--- |
| `AbstractSCRO` lifecycle, cloning, `__del__`, licence gate, `run_self_check` | `tests/test_harness_engine.py` (46) | `test_engines_are_independent`, `test_deepcopy_produces_a_working_engine`, `test_self_check_reports_every_documented_key`, `test_licence_is_still_live_today` |
| Raw-field `evaluate_*` entrypoints (`evaluate_hamiltonian_from_fields`, `evaluate_momentum_from_fields`, `evaluate_adm_system_from_fields`, …) | `tests/test_harness_fields.py` (47) | `test_hamiltonian_from_fields_returns_the_op03_operator`, `test_hamiltonian_from_fields_accepts_an_explicit_dx` |
| The eleven `swi_op_*` methods and `swi_op_coupled_adm_block_union` | `tests/test_harness_operators.py` (53) | Algebraic laws (homogeneity, additivity, vanishing constraints) for `OP_01`…`OP_10`, `OP_14` |
| Symbol resolution, ABI handshake, array marshalling, token opacity | `tests/test_harness_loading.py` (28) | `EXPECTED_SYMBOLS` in the module must equal the image export table |
| Error paths: missing `rustc`, licence failure, non-finite input, warning plumbing | `tests/test_harness_edges.py` (33) | Build-fallback and ABI/lifecycle failure paths |
| CLI contract | `tests/test_harness_cli.py` (11) | `test_cli_evaluates_the_four_documented_field_equations`, `test_cli_reports_each_operator_id` |
| Certificate builder / verifier (`build_validation_certificate`, `verify_validation_certificate`, `discover_validation_suites`) | `tests/test_harness_selftest.py` (50) | `test_every_shipped_suite_is_discovered`, `test_certificate_binary_hash_matches_the_file_on_disk`, `test_verification_rejects_a_tampered_verdict`, `test_cli_self_test_writes_a_verifiable_certificate` |
| Package wiring between `scro_validation` and the harness | `tests/test_validation_suite.py` (13) | `test_the_validation_package_transports_through_the_same_harness`, `test_the_validation_package_freezes_the_published_symbol_set`, `test_the_validation_package_passes_in_isolation` |

The modules above account for 281 of the 351 unit tests; the remainder live in further modules under
`tests/`, including `test_swi_op_16_envelope.py` (the 5 ABI-gated skips).

### Validation suites (`scro_validation/`, 502 tests)

| Application surface | Pinned by | Representative tests |
| :--- | :--- | :--- |
| Frozen SDK contract: 21 `evaluate_*` functions, 11 operators, residual-record schema, licence clause | `scro_validation/test_historical_validation.py` (66) | `test_image_actually_loads_and_reports_the_frozen_abi`, `test_image_exports_exactly_the_published_symbol_set` |
| Dual-record invariants, lift invariants, Pretorius `Q_R`, Z4 damping, coupled union | `scro_validation/test_present_validation.py` (42, 2 `xfail`) | `test_teukolsky_wave_residual_vanishes_for_a_source_free_tt_wave` *(xfail)*, `test_schwarzschild_static_slice_responds_to_the_mass_parameter` *(xfail)* |
| Scheme independence (FD4 / FD6 / Fourier), per-axis convergence, tensor calculus, latent metric axioms, dynamic range, threading | `scro_validation/test_independent_validation.py` (92) | `test_the_second_derivative_converges_at_fourth_order_on_every_axis` |
| External analytic benchmark: Dahlberg 7-step protocol (dispersion, manufactured solution, refinement order, band sensitivity, roundoff floor, sheath gate) | `scro_validation/test_dahlberg_plasma_validation.py` (6, 1 `xfail`) | `test_dahlberg_steps2_to5_dynamic_residual_converges_at_stencil_order`, `test_dahlberg_step4_band_sensitivity_reports_a_uniform_order`, `test_dahlberg_step5_order_is_withheld_below_the_roundoff_floor`, `test_dahlberg_step1_sheath_residual_converges_on_the_exact_wave` *(xfail)* |
| Exact-solution reference core, 4D curvature, BSSN, initial data | `scro_validation/test_einstein_validation.py` (133) | See [Einstein, 4D Curvature and ADM Validation](#einstein-4d-curvature-and-adm-validation) |
| `OP_19` sector contract and ADM differential geometry | `scro_validation/test_ADM_validation.py` (62) | See [Unified multi-sector residuals](#unified-multi-sector-residuals-test_adm_validationpy) |
| Cross-engine agreement, mutation gates, literature and symbolic cross-checks | `test_engine_agreement.py` (31), `test_harness_discriminating.py` (47), `test_literature_crossvalidation.py` (16), `test_symbolic_equations.py` (7) | Each mutation gate must *reject* a deliberately broken engine |

### Writing a new integration test

1. **Reuse the shared harness loader** — import `SCRO` from `scro_validation` (validation tests) or
   from `tests.conftest` (unit tests); do not import `scro_harness` under a second module name.
2. **Request the standard fixtures** — `engine` for a `StandardGridSCRO(dx=0.1, target_dim=9)` on a
   `4×4×4` grid, `any_engine` to exercise all three discretisations at once, and `library` / `lib` for
   raw ABI probes.
3. **Assert on the public record** — every operator returns a `SCROResidualRecord`; compare
   `mean_abs_residual`, `rms_residual`, `latent_entropy_nats`, and `latent_operator_token`, never any
   private `_hso_*` state inside the image.
4. **Register a strict `xfail`** for any documented architectural limit, so the gate turns red the moment
   the limit is fixed (see [Strict `xfail` gates](#strict-xfail-gates)).
5. **Run the gate** — `pytest tests scro_validation -q`, then confirm the new test appears in the
   `python scro_harness.py --self-test` enumeration and under `reported_tests` in `cert.json`.

---

## Cryptographic Provenance & Audit

Every certified build embeds immutable SHA-256 digests linking the test report to the exact source revisions:

```json
{
  "schema": "scro-validation-cert/2",
  "certificate_sha256": "<recomputed on every run>",
  "generated_utc": "<timestamp of the run>",
  "passed": true,
  "artifacts": {
    "libscro.dylib": "78d7635e47b23b5d3fbc2c24fca71fd27a22e846a9e3e9460f491b4aed15f3e7",
    "scro_harness.py": "bdc8c1832b0dfe229f0580cc1e977b77703c95f2dcf53a28000372223fcee289"
  },
  "library_self_check": {
    "fd4_max_error": 3.0930005782137115e-06,
    "max_self_bures_distance": 0.0,
    "max_trace_error": 0.0,
    "min_eigenvalue": 0.0,
    "registered_states": 0,
    "warnings_count": 0
  },
  "totals": {
    "suites": 11,
    "tests_passed": 818,
    "tests_failed": 0
  },
  "reported_tests": [
    {
      "suite": "independent_validation",
      "file": "scro_validation/test_independent_validation.py",
      "name": "scro_validation/test_independent_validation.py::test_the_second_derivative_converges_at_fourth_order_on_every_axis[1]",
      "outcome": "passed",
      "reason": ""
    }
  ]
}
```

`certificate_sha256` is recomputed from the certificate body on every run, so the README quotes the
structure rather than a fixed digest; `python scro_harness.py --self-test --verify` re-hashes an
existing `cert.json` and rejects any tampered field.

---

## Validated Behaviour

`cert.json` records **every test the run executed** under `reported_tests` — one object per test with
its suite, file, node id, outcome (`passed` / `failed` / `skipped` / `xfailed` / `xpassed`) and, where
pytest reports one, the reason. `python scro_harness.py --self-test` prints the same enumeration for the
validation tests, grouped by suite:

```
  VALIDATION TESTS EXECUTED
    historical_validation (66 tests: 66 passed)
      [✓] scro_validation/test_historical_validation.py::test_image_actually_loads_and_reports_the_frozen_abi
      ...
    Total: 502 validation tests executed (harness unit tests are recorded in the certificate but not listed here)
```

`--self-test` cannot run `test_cli_self_test_writes_a_verifiable_certificate`, which invokes
`--self-test` itself, so the harness deselects that one test to avoid unbounded recursion. The self-test
therefore sees 350 of the 351 unit tests. They are executed and recorded, but rolled into the
`harness_unit_tests` suite rather than enumerated under `VALIDATION TESTS EXECUTED`.

The two headline counts differ by construction, and both are correct for what they measure:

| Source | Scope | Passed | xfail | Skip |
| :--- | :--- | :---: | :---: | :---: |
| `cert.json` → `totals` | what `--self-test` recorded | 818 | 3 | 31 |
| `python -m pytest scro_validation tests` | every collected test | 845 | 3 | 5 |

The two runs do **not** describe the same skip set, so the counts should not be reconciled by
arithmetic:

- `pytest` reports **5** skips, all in `tests/test_swi_op_16_envelope.py`, because
  `swi_op_16_curvature_4d` is not yet on the ABI v1 engine surface.
- `--self-test` reports **31** skips because `_run_pytest_suite` sets `SCRO_SELFTEST_CHILD=1` in every
  child pytest process. That marker makes the fixture-backed certificate builder and
  `test_cli_self_test_writes_a_verifiable_certificate` `pytest.skip()` themselves, since a child that
  built another certificate would recurse without bound. Those 26 extra skips are the anti-recursion
  guard, not platform gates.

So `tests_passed` from the certificate (818) is deliberately lower than `pytest`'s total (845): the
certificate refuses to let a nested run certify itself. Neither number is wrong, and the certificate is
what the CI gate enforces.

The table below groups the behaviours of the historical, present, independent and Dahlberg suites by
area. Counts are per-area groupings and are **not** a partition of the 502 validation tests; the
Einstein, ADM, agreement, discriminating, literature and symbolic suites are described in
[Einstein, 4D Curvature and ADM Validation](#einstein-4d-curvature-and-adm-validation). Each row names
the behaviour that the cited tests establish, so any claim in this README can be traced to a runnable
assertion.

| Area | Tests | What is established |
| :--- | :---: | :--- |
| **Frozen ABI surface** | 5 | The source file is gone and `libscro.dylib` is the artefact; the image is a loadable Mach-O; it exports exactly the 17 published symbols and reports ABI version 1; no latent-workspace accessor is exported |
| **Residual record contract** | 3 | The record keeps its historical field set, serialises to stable JSON, and never carries a density matrix |
| **Historical operator arities** | 11 | `swi_op_01`…`swi_op_10` plus the coupled ADM block survive with their original argument counts |
| **Delegation to the engine** | 11 | Each primitive returns results *only* through `scro_swi_op`; the Python layer does not recompute them |
| **Classical field functions** | 31 | Every documented `evaluate_*` entry point is still present with its historical signature |
| **Operator availability** | 12 | Each field equation advertised in the docs is reachable through the harness |
| **Reconstruction schemes** | 6 | `StandardGridSCRO`, `HighOrderFD6SCRO` and `FourierSpectralSCRO` are constructible, agree on flat vacuum, and return an identical record contract |
| **Stencil accuracy (per axis)** | 12 | Linear and quadratic fields are differentiated exactly along axes 0/1/2; separable waves match the analytic Laplacian; convergence order is **4.00** in the interior *and* at the domain edge, on every axis |
| **Tensor calculus** | 5 | Christoffel symbols and the Ricci tensor vanish on flat space and are non-zero for a linearly growing metric; covariant divergence vanishes for a constant tensor; a linear lapse has a vanishing Hessian |
| **ADM constraints** | 8 | Hamiltonian and momentum constraints reduce to their algebraic form, include the matter source at exactly $8\pi\rho$, and are linear in the current |
| **Z4 damping** | 4 | The auxiliary constraint vanishes at $Z = 0$, damping preserves a satisfied Hamiltonian constraint, and the residual scales with the damping vector |
| **Pretorius convergence** | 4 | $Q_{\mathcal R}$ reports the design order for a second-order scheme, is zero for an $h$-independent residual, is positive under refinement, and tracks the measured stencil order |
| **Coupled ADM union** | 3 | The union dominates each constituent sector, scales linearly with both, and vanishes only when both are satisfied |
| **Boundary gate (`OP_10`)** | 5 | The gate confines the residual to the boundary band, an open gate admits the whole residual, a closed gate hides it completely, and no value outside the gate is reported |
| **Klein–Gordon / Maxwell** | 4 | A flat massless field is free, the residual responds to the potential gradient, the divergence vanishes on a solenoidal field, and component-major input is accepted |
| **Latent state (`compare_latent_states`)** | 14 | The distance is symmetric and self-identical, separates distinct *linear* residuals (`OP_01`–`OP_08`), is scale-invariant on them, and tracks residual *support* rather than magnitude; an unknown token is rejected. A companion test pins the **scope caveat**: on the scalar `OP_09`, $D_B \equiv 0$ between distinct fields, so `D_B` is a pseudometric, not a metric. Triangle inequality holds only over matching latent dimension |
| **Dynamic range** | 9 | Residuals stay finite and scale linearly across $10^{\pm150}$; NaN/Inf propagate and are never silently zeroed; a single contaminated degree of freedom is not diluted; the engine stays usable afterwards |
| **Threading / registry** | 3 | Calls above the registry bound are thread-safe, eviction does not break a later self-check, and the engine survives a well-above-bound workload |
| **Reproducibility** | 3 | Results are bitwise reproducible across engines, the grid spacing round-trips through the ABI, and cloning yields a working independent engine |
| **Argument validation** | 3 | Shape mismatch is rejected, a scalar is not accepted as a field, and a missing operand is a `TypeError` |
| **Library self-check** | 1 | `scro_run_self_check` covers every operator and reports a pass |

### Strict `xfail` gates

Three tests declare expected failures with `strict=True`, so the suite fails if the engine ever starts
passing them without the gate being removed:

1. `test_teukolsky_wave_residual_vanishes_for_a_source_free_tt_wave` — `OP_15` routes to scalar Klein–Gordon `OP_09`, so a genuine transverse-traceless $h_+$ wave does not produce a vanishing residual.
2. `test_schwarzschild_static_slice_responds_to_the_mass_parameter` — the Schwarzschild slice ignores $M_{\text{source}}$, so the residual does not scale with mass.
3. `test_dahlberg_step1_sheath_residual_converges_on_the_exact_wave` — `OP_10` is a static sheath gate, omitting $\varepsilon_0 \partial_t E$ and $\nabla \cdot B$.

The independent, runnable counterpart is `python scro_harness.py --audit-blackbox`, which probes the
same binary from outside and reports `10 PASS, 3 XFAIL, 1 NOTE, 0 UNEXPECTED FAILURES`.

---

## Evidence for Defect Detection and Convergence

Four questions are commonly asked of a residual framework. This section states exactly what is
established and what is not.

### Time reversal is a symmetry, not a blind spot

The Hamiltonian constraint is invariant under $t \to -t$, i.e. $K_{ij} \to -K_{ij}$:
$K^2$ and $K_{ij}K^{ij}$ are both quadratic, so $\pm K$ satisfy the *same* initial-value constraint.
`OP_03` therefore returns an identical residual for both, by construction. This is a property of
general relativity, not a weakness of the evaluator.

A pure sign flip of $K$ is nevertheless **detectable**, because the momentum constraint and the
extrinsic-curvature evolution are not quadratic in $K$. Planted sign and index errors are caught as:

| Injected defect (baseline residual $\approx 3\times10^{-18}$ on a constraint-satisfying set) | `OP_03` response |
| :--- | :---: |
| `R_3` sign flipped | $1.0\times10^{-1}$ |
| `K_contract` scaled ×10 (index) | $2.7\times10^{-1}$ |
| matter term dropped ($\rho \to 0$) | $3.0\times10^{-2}$ |
| `K_trace \to -K_trace` | $3.5\times10^{-18}$ — **invariant, as expected** |

Under `OP_04` (momentum), flipping the sign of the divergence term moves the residual from
$5.0\times10^{-2}$ to $1.5\times10^{-1}$ — the error is visible as soon as an operator that is
*linear* in $K$ is consulted. Full-system auditing through `evaluate_adm_system_from_fields` is
therefore necessary; no single scalar constraint is sufficient.

### Manufactured-solution convergence

`scro_validation/test_dahlberg_plasma_validation.py` drives an exact manufactured wave through
steps 2–5 of the Dahlberg protocol and asserts the observed order into the band $3.5 \le p \le 4.5$
(`test_dahlberg_steps2_to5_dynamic_residual_converges_at_stencil_order`), with a band-sensitivity
check at step 4. Step 5 is gated by
`test_dahlberg_step5_order_is_withheld_below_the_roundoff_floor`, which **refuses to report a
convergence order** once residuals reach machine roundoff. The suite states when it can no longer
measure order.

### External solver comparison — not yet performed

No output from a production relativity or plasma code has been audited. The planned protocol is
documented in the paper but **has not been executed**, and no claim to the contrary is made here.

### Reproducible source build — not provided

`libscro.dylib` ships as a prebuilt binary; the native source is not in this repository. Reproducing
the binary from source is therefore not possible from the public tree. The licence is the
BetaPrecision Source-Available License 1.0, which is **not** OSI-approved. Academic peer review of
the native source is available on request to
[admin@betaprecision.com](mailto:admin@betaprecision.com).

### Evidence statement

Each row states a claim, the executable check that supports it, and the measured value. Anything
without a passing check is marked **not established** and carries no claim. A numerical test on one
function demonstrates behaviour in that case; it does not prove a theorem, and the wording below
reflects that.

| # | Claim | Cited check | Measured |
| :---: | :--- | :--- | :--- |
| 1a | An independent solver carrying a defect is blind to it, while `OP_05` is not | `docs/experiments/defect_detection_experiment.py` arm A | solver self-check $0.0$; `OP_05` $4.0\times10^{-1}$ against a convention discrepancy of $4.0\times10^{-1}$ |
| 1b | A sign error in the Ricci operand is detected at a declared perturbation size | `docs/experiments/defect_detection_experiment.py` arm C | $3.5\times10^{-18} \to 1.0\times10^{-1}$ for $R_3 \to -R_3$ at $|R_3| = 5\times10^{-2}$ |
| 1c | An index error in the contraction term is detected | arm C | $3.5\times10^{-18} \to 2.7\times10^{-1}$ for `K_contract` ×10 |
| 1d | $\pm K_{ij}$ are indistinguishable under `OP_03` **by symmetry, not failure** | arm B; `test_independent_validation.py::test_schemes_agree_on_a_smooth_perturbation` | identical residual; $K^2$ and $K_{ij}K^{ij}$ both quadratic |
| 1e | Errors linear in $K$ are caught by `OP_05`, which is linear in $K$ | arm B | $1.2 \to 8.0\times10^{-1}$ for the flipped convention, both $\mathcal{O}(1)$ while `OP_03` is $3.5\times10^{-18}$ |
| 1f | A flip that `OP_04` registers leaves `OP_03` **bit-identical** — no single scalar constraint is sufficient | arm B | `OP_03` $3.469\times10^{-18}$ for both signs; `OP_04` reacts to the divergence operand, and is itself invariant to the pure $K$-sign flip |
| 2a | ADM curvature error converges at 4th order against the **exact** closed form $R_3 = \tfrac{A^2k^2(3A^2s^4+A^2s^2-7s^2+3)}{2(As-1)^2(As+1)^2}$, $s=\sin kz$ — not the $O(A^2)$ truncation $\tfrac{A^2k^2}{2}(3-7\sin^2 kz)$ | `docs/experiments/gauge_wave_convergence_experiment.py`; closed form proved independently in `docs/experiments/ricci_derivation.py` | $A=5\times10^{-2}$, $n=16\ldots256$: $1.41\times10^{-3}$, $9.30\times10^{-5}$, $5.89\times10^{-6}$, $3.69\times10^{-7}$, $2.31\times10^{-8}$; orders **3.926, 3.981, 3.995, 3.999** |
| 2b | `OP_06` is clean under the correct convention and detects wrong lapse, flipped $K$, flipped $K_{\rm trace}$, and a dropped matter source | same, `op_06_variants_n64` | correct $5.6\times10^{-17}$; defects $3.9\times10^{-1}$, $4.0\times10^{-1}$, $4.0\times10^{-1}$, $7.5\times10^{-1}$ |
| 2c | Errors are reported **per band**, not only as a bulk average. **This is not a boundary test.** | `test_dahlberg_plasma_validation.py::test_dahlberg_step4_band_sensitivity_reports_a_uniform_order` | full / interior / one-cell bands agree to every reported digit, because the domain is periodic (see below) |
| 2d | No order is claimed below the roundoff floor | `test_dahlberg_plasma_validation.py::test_dahlberg_step5_order_is_withheld_below_the_roundoff_floor` | gates on $10^3\varepsilon \approx 2.2\times10^{-13}$ |
| 3 | External solver comparison | — | **not established** |
| 4 | Source and reproducible build | — | **not established** |

### What rows 1 and 2 do not cover

**The "solver" in arms A and D is a stand-in, not a production code.** It is a short independent
evaluator written inside the experiment, so those two arms demonstrate the *logic* of shared-versus-
independent error — that a solver blind to a defect is not evidence, while an operator that does not
share the defect still catches it. They do **not** show SCRO catching a real solver's bug, and they
are not counted as such. Arms B and C are the arms that put a defect into an operand and measure
where the residual lands.

The demand-1 control is only meaningful if the reference evaluator is *independent* of the system
under test. Arm A supplies that independence for a solver, but **arm D states the limit**: when a
reference evaluator and a SCRO operator share the *same* wrong convention, both return zero and the
framework is exactly as blind as the solver. Row 1a therefore rests on the operators having been
transcribed correctly — an assumption that cannot be verified from inside the framework. Only an
external oracle (demand 3) or a symbolic derivation can close it.

Row 2 sits on the ADM operators, but the domain is **periodic by construction**: it is a half-open
lattice with exactly one wave period across the box and no ghost cells. The clean order in the
one-cell band of row 2c therefore lies inside the periodic wrap and does **not** exercise a physical
boundary closure. Both experiments write this caveat into their JSON output rather than leaving the
number unexplained. No boundary closure is validated anywhere in this repository, in either the
Dahlberg or the gauge-wave experiment.

The norm in rows 2a–2c is a **maximum absolute residual over the stated band**, not an auto-norm. The
interior band is `z ∈ [8, n-8)` while the one-cell radial and axial bands are measured separately, so a
boundary blow-up could not hide behind an interior average if one were present.

### Two implementation discrepancies found while building this

Both are recorded, not fixed, and neither is used as evidence above.

* `OP_04`'s reported `.expression` string reads `div - grad - 8*pi*j`, but the arithmetic it
  returns is `div + grad - 8*pi*j`. The display does not match the computation.
* `OP_14`'s combined-block statistic is a **component-wise maximum** over the packed block residual,
  not the $L^2$ union that the operator name and the paper's description imply. On a uniform probe
  field it reproduces the block Frobenius magnitude exactly, so for symmetric inputs the reported
  scalar is consistent with the paper's unnormalised-physical-statistics statement. What the
  implementation does **not** do is form a domain-wide $L^2$ norm: the reported scalar is the largest
  packed component, and for a non-symmetric block the anti-symmetric part is discarded. This is
  asserted on twelve component patterns in
  `gauge_wave_convergence_result.json → op_14_union_n32`.

Run both experiments with:

```bash
python3 docs/experiments/defect_detection_experiment.py
python3 docs/experiments/gauge_wave_convergence_experiment.py
```

Each asserts its own headline result and exits non-zero if the claim fails, so neither can silently
degrade into a description of itself.

---

## Figures

The three charts below are generated from live SCRO execution, not from the certificate ledger.
`cert.json` records test *outcomes* (`{file, name, outcome, reason, suite}`) and contains exactly one
floating-point measurement (`library_self_check.fd4_max_error`), so any Einstein-related quantity has
to be recomputed by running the library. Every number quoted in a caption below was produced by the
run that produced its figure.

### Einstein-equation diagnostics

| Figure | Script | What SCRO actually evaluates |
| --- | --- | --- |
| `fig_teukolsky_leakage.png` | `docs/experiments/isaacson_leakage.py` | 3-D Ricci scalar $R_3 = \gamma^{ij}R_{ij}$ for the linearised TT ansatz |
| `fig_einstein_waveform_constraint.png` | `docs/experiments/einstein_waveform_experiment.py` | ADM Hamiltonian constraint $\mathcal{H} = R + K^2 - K_{ij}K^{ij} - 16\pi\rho$ |
| `fig_einstein_defect_response.png` | `docs/experiments/einstein_waveform_experiment.py` | The same constraint under a deliberately corrupted extrinsic-curvature contraction |

### Isaacson second-order curvature leakage

![Isaacson O(A^2) leakage](docs/figures/fig_teukolsky_leakage.png)

For $\gamma_{ij}=\mathrm{diag}(1+H,1-H,1)$ with $H=A\sin(kz)$, the reconstructed Ricci scalar is

$$R_3 = \tfrac{A^2k^2}{2}\left(3-7\sin^2 kz\right) = A^2k^2\left(-\tfrac14+\tfrac74\cos 2kz\right),$$

whose dimensionless envelope is exactly $[-2,\tfrac32]$ with no term linear in $A$. Measured extrema are
$-2.000141$ / $1.499945$ against the exact $-2$ / $\tfrac32$ — a maximum absolute deviation of
$5.58\times10^{-7}$, consistent with fourth-order truncation on a $64^3$ lattice.

Regenerate with `python3 docs/experiments/isaacson_leakage.py`, which reuses the grid and engine
conventions of `scro_validation/test_literature_crossvalidation.py` so the plotted quantity is exactly
the one the validated test asserts on. Machine-readable output goes to
`docs/experiments/isaacson_leakage_result.json` with script and figure SHA-256s.

> **Scope.** This establishes second-order curvature leakage in the reconstructed ADM geometry. It does
> **not** display $\Psi_4$: the codebase builds no Weyl tensor, defines no null tetrad, and implements no
> spin-weighted derivative. `OP_15` is an alias of scalar `OP_09` and is `xfail` in strict mode. Do not
> read this figure as spin-2 Teukolsky verification.

### Hamiltonian constraint on a supplied gravitational-wave field

![Einstein waveform and Hamiltonian constraint](docs/figures/fig_einstein_waveform_constraint.png)

A linearised $h_+(t,r) = A\cos(2\pi F t)\,\exp\!\left(-((r-r_0)/w)^2\right)$ with $A=10^{-3}$,
$F=1.50$, $r_0=0.5$, $w=0.18$ is supplied to `OP_03` on a $129\times121$ grid, with $R_3 = 2\,\partial_r^2 h_+$
and a vacuum background ($K=0$, $\rho=0$).

- Baseline global $\max|\mathcal{H}| = 1.2346\times10^{-1}\,\mathrm{L}^{-2}$.
- The engine's `max_abs_residual` and the analytic reconstruction of `expression` agree **bit-identically**,
  which is what makes the plotted field genuinely the one SCRO computes rather than a proxy.

> **Scope.** $h_+$ is an *imposed* linearised perturbation on a fixed background, not a self-consistent
> nonlinear Einstein solution. Panel 3 shows temporal shape correspondence only. Because
> $\mathcal{H} \propto \partial_r^2 h_+$ for a Gaussian packet, the correlation coefficient is exactly
> $\pm1.000$ *by construction* and carries no causal meaning.

### Controlled defect response

![Defect response](docs/figures/fig_einstein_defect_response.png)

A single controlled perturbation — `K_ij K^ij` inflated by a factor of $1.25$, plus a small $\rho$ offset —
raises the global $\max|\mathcal{H}|$ from $1.2346\times10^{-1}$ to $2.6367\times10^{-1}\,\mathrm{L}^{-2}$,
a **2.14×** response. This is the fault-injection safeguard: the diagnostic demonstrably responds to a
known, independently introduced defect rather than merely returning a small number.

> **Scope.** This is a *single* controlled perturbation establishing responsiveness, not the shared-error
> control or the full fault-injection campaign described as future work in the paper. The defect is
> spatially uniform via the $16\pi\rho$ term, so interior and global norms coincide and no boundary
> contamination is characterised here.

---

## Licence and Evaluation Window

The core native library and Python evaluation harness operate under a time-boxed evaluation licence.

* **Active Window:** Valid through **1 June 2027** (`2027-06-01T23:59:59Z`).
* **Expiry Enforcement:** Instantiating `AbstractSCRO` (or any concrete grid) or invoking `scro_engine_new()` after this date raises a `LicenseError` with the message "Your liscence has expired." (spelling as emitted by the library). Contact admin@betaprecision.com for an extension.
* **Verification Impact:** A verification instrument that stops running in 2027 cannot be archived and re-checked in later peer review.
* **Grant scope:** Rights granted under the source licence are separate from, and do not extend, the runtime window. See [License](#license) for the full grant.

---

## Scientific Citations & Historical Lineage

### Citing this framework

```bibtex
@misc{Mullings2026SCRO,
  author       = {Mullings, Jason},
  title        = {Spectral Continuum Residual Operator: Dual-Record Verification
                  Architecture for Numerical Relativity},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {1.0.1},
  doi          = {10.5281/zenodo.24945497},
  url          = {https://doi.org/10.5281/zenodo.24945497}
}
```

* **Archived working paper (DOI):** <https://doi.org/10.5281/zenodo.24945497>
* **Overview article:** <https://www.linkedin.com/pulse/spectral-continuum-residual-operator-jason-mullings-d0lbf>

### Foundational literature

If you use SCRO to audit numerical simulations, please cite the foundational literature upon which this operator is constructed:

```bibtex
@article{Pretorius2005,
  author  = {Pretorius, Frans},
  title   = {Numerical relativity using a generalized harmonic decomposition},
  journal = {Classical and Quantum Gravity},
  volume  = {22},
  number  = {2},
  pages   = {425--451},
  year    = {2005},
  doi     = {10.1088/0264-9381/22/2/014}
}

@article{Babiuc2008Apples,
  author  = {Babiuc, M. C. and others},
  title   = {The Apples with Apples standard testbeds for numerical relativity codes},
  journal = {Classical and Quantum Gravity},
  volume  = {25},
  number  = {11},
  pages   = {114012},
  year    = {2008},
  doi     = {10.1088/0264-9381/25/11/114012}
}
```

---

## License

Released under the **[BetaPrecision Source-Available License, Version 1.0](LICENSE)** — a modified
Apache License 2.0 with a commercial market-capitalization threshold. Because of that added clause it
is **not** OSI-approved Open Source. Full terms are in [`LICENSE`](LICENSE).

**Free of charge, royalty-free** for:

* natural persons acting in an individual capacity;
* accredited academic and non-profit research institutions;
* any Legal Entity with aggregate market capitalization **strictly below $14,000,000 USD**.

**A separate written commercial license is required** — obtainable from <admin@betaprecision.com>
*before* downloading, compiling, linking, executing, deploying, or redistributing the Work — for any
Legal Entity at or above that threshold, aggregating parents, subsidiaries, and commonly controlled
affiliates. Section 10 controls over Sections 1–9 in any conflict.

Copyright 2026 BetaPrecision. "BetaPrecision" and "SCRO" are trademarks of the Licensor and are not
granted for use beyond customary descriptive reference.

> **Runtime window is separate.** The licence above governs copying and distribution of the source;
> `libscro.dylib` additionally enforces a time-boxed *evaluation* window that ends **1 June 2027**
> (see [Licence and Evaluation Window](#licence-and-evaluation-window)). Passing that date raises
> `LicenseError` regardless of the grant described here. Contact <admin@betaprecision.com> for a
> commercial licence or evaluation extension.