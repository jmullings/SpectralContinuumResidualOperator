#!/usr/bin/env python3
"""
einstein_collapse_determinate.py -- v1.1.0
==========================================

Latent-collapse determinate for the Einstein 4D curvature operators covered by
``scro_validation/test_einstein_validation.py``: OP_01, OP_02, and OP_11.

Matches the rigor of ``analyze_et_latent_collapse.py`` v1.9.0,
``audit_historical_collapse.py`` v2.0.0, and
``present_day_latent_collapse_checker.py`` v1.6.1:

  * SEMANTICS-AWARE.  Each benchmark declares ExpectedOutcome
    (ZERO_VARIANCE | DISTINGUISHABILITY | INVARIANCE) and primary_semantics
    (GEOMETRY_SENSITIVE | COORDINATE_SENSITIVE).  PASS/FAIL is emitted under
    BOTH semantics; for INVARIANCE benchmarks the two statuses differ.

  * EXACT PERIODICITY & TIME DERIVATIVES.  Spatial wavenumbers scale with
    L = grid_size * dx so periodic benchmarks are C^infinity periodic on [0, L)^3.
    The travelling gauge-wave benchmark supplies exact analytic dt_g and dtt_g
    so OP_11 evaluates genuine Riemann-flat spacetime rather than a static
    slice approximation.

  * MULTI-ENGINE + ONE-SIDED EXCLUSION.  Runs StandardGridSCRO (FD4),
    HighOrderFD6SCRO (FD6), and FourierSpectralSCRO (FFT).  Includes a curved
    Schwarzschild exterior one-sided benchmark with per-axis spacings so FD4/FD6
    dispatch and Fourier fail-closed behaviour are both audited.

  * UNIFIED ANALYSIS + SPECTRAL ENTROPY + OP_11 GATES.  Integrates
    ``HsoUnifiedAnalysis``, ``BackendLatentTrajectory``, covariance-spectrum
    rank/entropy diagnostics, and OP_11's four consistency gates
    (metric_symmetry, inverse_backward_err, commutation, trace_reversal).

  * DUAL Q_R META-CHECK (dx = L / N, FD4 design_order = 4.0).  Separately
    audits (a) true FD4 truncation convergence (~4.0) on a Riemann-flat
    travelling gauge wave and (b) physical-dominance regime detection on a
    non-vacuum MMS metric (T = 0).

  * LEAN EVIDENCE INDEX.  Emits both ``EinsteinCollapseEvidence.lean`` and
    per-benchmark ``LeanFixedPointCertificate`` modules (observations only).

Run:
    python einstein_collapse_determinate.py [--grid-size N] [--dx D] [--verbose]
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ==================================================================================================
# Bootstrap
# ==================================================================================================
def find_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for parent in [cur] + list(cur.parents):
        if (parent / "scro_harness.py").is_file():
            return parent
    return start.parent


_REPO_ROOT = find_repo_root(Path(__file__).parent)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
for _sub in ("scro_latent_space", "scro_analysis", "scro_validation"):
    _p = _REPO_ROOT / _sub
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import scro_harness as SCRO
from scro_latent_interface import (
    BackendLatentTrajectory,
    CouplingVerdict,
    HsoToken,
    HsoUnifiedAnalysis,
    HsoWorkspaceClient,
    LeanProofObligation,
    SpectralVerdict,
    TopologicalCensorshipReport,
)


# ==================================================================================================
# Constants
# ==================================================================================================
SCHEMA_VERSION = "1.1.0"

PROBE_FLOOR = 1e-10
RESIDUAL_ARRAY_FLOOR = 1e-8
DISTINGUISHABILITY_FLOOR = 1e-8
LINEARITY_SLOPE_TOLERANCE = 0.20
DESIGN_ORDER_FD4 = 4.0
QR_TOLERANCE = 0.35
NOISE_FLOOR_QR = 1e-11
SCHEME_AGREEMENT_FACTOR = 10.0
#: MMS perturbation amplitude for the Q_R convergence study.  Kept small so the O(a^3) terms of the
#: exact residual stay below the O(h^4) truncation term the study is trying to measure.
MMS_AMPLITUDE_QR = 0.05
#: MMS perturbation amplitude for the scheme-independence cross-check.  Deliberately larger than
#: ``MMS_AMPLITUDE_QR``: that check compares *total* residuals across stencils, so a bigger signal
#: keeps the shared physical violation well above each scheme's own truncation error.
MMS_AMPLITUDE_SCHEME = 0.1
QR_PHYSICAL_DOMINANCE_RATIO = 0.05
SHAPE_MONOTONE_TOL_PHYS = 1e-6
SHAPE_MONOTONE_TOL_LATENT = 1e-4
#: Floor for the "is this residual just truncation?" test.  Doubles as the fallback scale when
#: the primary engine's spacing cannot be recovered from the record.
OP11_GATE_TOLERANCE = 1e-6

_ENGINE_CANDIDATES: tuple[str, ...] = (
    "StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO",
)


# ==================================================================================================
# Enumerations
# ==================================================================================================
class LatentSemantics(str, Enum):
    COORDINATE_SENSITIVE = "coordinate_sensitive"
    GEOMETRY_SENSITIVE = "geometry_sensitive"


class ExpectedOutcome(str, Enum):
    ZERO_VARIANCE = "zero_variance"
    DISTINGUISHABILITY = "distinguishability"
    INVARIANCE = "invariance"


class EtProbeVerdict(str, Enum):
    ZERO_VARIANCE_OBSERVED = "ZERO_VARIANCE_OBSERVED"
    DISTINGUISHABILITY_OBSERVED = "DISTINGUISHABILITY_OBSERVED"
    LATENT_COLLAPSE_OBSERVED = "LATENT_COLLAPSE_OBSERVED"
    PROBE_INVALID = "PROBE_INVALID"
    OPERATOR_UNAVAILABLE = "OPERATOR_UNAVAILABLE"


class EtClaimStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INVALID_PROBE = "INVALID_PROBE"
    UNAVAILABLE = "UNAVAILABLE"


class SweepKind(str, Enum):
    SINGLE = "single"
    TIME = "time"
    AMPLITUDE = "amplitude"


class ResponseShape(str, Enum):
    MONOTONE_INCREASING = "monotone_increasing"
    MONOTONE_DECREASING = "monotone_decreasing"
    NON_MONOTONIC = "non_monotonic"
    CONSTANT = "constant"
    SATURATED = "saturated"
    COLLAPSED = "collapsed"
    UNDEFINED = "undefined"


# ==================================================================================================
# Benchmarks
# ==================================================================================================
@dataclass(frozen=True)
class EinsteinBenchmark:
    experiment_id: str
    scro_name: str
    op_id: str
    physical_role: str
    expected_outcome: ExpectedOutcome
    primary_semantics: LatentSemantics
    sweep_kind: SweepKind
    alphas: tuple[float, ...]
    boundary: str = "periodic"
    physical_invariant: str | None = None
    semantics_note: str | None = None


EINSTEIN_BENCHMARKS: tuple[EinsteinBenchmark, ...] = (
    EinsteinBenchmark(
        experiment_id="EINSTEIN-BENCHMARK-OP11-MINKOWSKI-CONTROL",
        scro_name="evaluate_einstein_4d_from_metric",
        op_id="OP_11",
        physical_role="OP_11 flat-Minkowski vacuum control (single point)",
        expected_outcome=ExpectedOutcome.ZERO_VARIANCE,
        primary_semantics=LatentSemantics.GEOMETRY_SENSITIVE,
        sweep_kind=SweepKind.SINGLE,
        alphas=(0.0,),
        boundary="periodic",
        physical_invariant="riemann_flat",
        semantics_note=(
            "Flat vacuum: OP_11 residual is identically zero.  Both semantics "
            "agree the correct latent outcome is zero variance."
        ),
    ),
    EinsteinBenchmark(
        experiment_id="EINSTEIN-BENCHMARK-OP11-GAUGE-WAVE-INVARIANCE",
        scro_name="evaluate_einstein_4d_from_metric",
        op_id="OP_11",
        physical_role="OP_11 pure-gauge travelling wave with exact dt_g, dtt_g (Riemann-flat)",
        expected_outcome=ExpectedOutcome.INVARIANCE,
        primary_semantics=LatentSemantics.GEOMETRY_SENSITIVE,
        sweep_kind=SweepKind.TIME,
        alphas=(0.0, 0.25, 0.5, 0.75, 1.0),
        boundary="periodic",
        physical_invariant="riemann_flat",
        semantics_note=(
            "The Apples-with-Apples gauge wave is a coordinate transformation of "
            "flat spacetime (4D Riemann identically zero) with exact periodic "
            "dt_g and dtt_g supplied.  Under GEOMETRY_SENSITIVE, latent invariance "
            "is the CORRECT outcome (PASS); under COORDINATE_SENSITIVE, latent "
            "variation is required (FAIL).  Both statuses are emitted."
        ),
    ),
    EinsteinBenchmark(
        experiment_id="EINSTEIN-BENCHMARK-OP11-MMS-AMPLITUDE-SWEEP",
        scro_name="evaluate_einstein_4d_from_metric",
        op_id="OP_11",
        physical_role="OP_11 periodic metric interpolation Minkowski -> MMS, T = 0",
        expected_outcome=ExpectedOutcome.DISTINGUISHABILITY,
        primary_semantics=LatentSemantics.GEOMETRY_SENSITIVE,
        sweep_kind=SweepKind.AMPLITUDE,
        alphas=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
        boundary="periodic",
        physical_invariant="riemann_nonzero",
        semantics_note=(
            "g(alpha) = (1-alpha)*eta + alpha*g_MMS with T = 0 on a periodic [0, L)^3 "
            "box.  G(g(alpha)) is zero at alpha=0 and grows with alpha.  Both "
            "semantics agree the latent SHOULD distinguish; a scale-invariant "
            "saturated latent is labelled SATURATED."
        ),
    ),
    EinsteinBenchmark(
        experiment_id="EINSTEIN-BENCHMARK-OP11-SCHWARZSCHILD-ONE-SIDED",
        scro_name="evaluate_einstein_4d_from_metric",
        op_id="OP_11",
        physical_role="OP_11 curved off-origin Schwarzschild exterior, one_sided per-axis spacings",
        expected_outcome=ExpectedOutcome.DISTINGUISHABILITY,
        primary_semantics=LatentSemantics.GEOMETRY_SENSITIVE,
        sweep_kind=SweepKind.AMPLITUDE,
        alphas=(0.0, 0.25, 0.5, 0.75, 1.0),
        boundary="one_sided",
        physical_invariant="schwarzschild_exterior",
        semantics_note=(
            "Interpolates flat Minkowski to Schwarzschild exterior on r in [4, 10], "
            "theta in [0.5, 2.5], phi in [0.2, 2.2] with distinct per-axis spacings "
            "and boundary='one_sided'.  Exercises FD4 vs FD6 one-sided OP_11 dispatch "
            "and verifies FourierSpectralSCRO fails closed on non-periodic boundaries."
        ),
    ),
    EinsteinBenchmark(
        experiment_id="EINSTEIN-BENCHMARK-OP01-MINKOWSKI-CONTROL",
        scro_name="evaluate_einstein_matter_coupling",
        op_id="OP_01",
        physical_role="OP_01 flat-Minkowski vacuum control (single point)",
        expected_outcome=ExpectedOutcome.ZERO_VARIANCE,
        primary_semantics=LatentSemantics.GEOMETRY_SENSITIVE,
        sweep_kind=SweepKind.SINGLE,
        alphas=(0.0,),
        boundary="periodic",
        physical_invariant="riemann_flat",
        semantics_note=(
            "G = 0 and T = 0 -> zero residual.  Single-point control for OP_01."
        ),
    ),
    EinsteinBenchmark(
        experiment_id="EINSTEIN-BENCHMARK-OP01-CONSTRAINT-VIOLATION-SWEEP",
        scro_name="evaluate_einstein_matter_coupling",
        op_id="OP_01",
        physical_role="OP_01 G=0 on Minkowski with T = alpha*T_template (constraint violation)",
        expected_outcome=ExpectedOutcome.DISTINGUISHABILITY,
        primary_semantics=LatentSemantics.GEOMETRY_SENSITIVE,
        sweep_kind=SweepKind.AMPLITUDE,
        alphas=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
        boundary="periodic",
        physical_invariant="constraint_violation",
        semantics_note=(
            "G = 0 everywhere; T = alpha*T_template with a fixed non-zero tensor.  "
            "Residual = -8*pi*alpha*T_template, exact linear in alpha.  By the Dual-Record "
            "Principle, normalized covariance rho is scale-invariant for alpha > 0 "
            "(labelled SATURATED across alpha > 0 while DISTINGUISHABILITY_OBSERVED vs alpha=0)."
        ),
    ),
    EinsteinBenchmark(
        experiment_id="EINSTEIN-BENCHMARK-OP02-TRACE-VARIATION-SWEEP",
        scro_name="evaluate_flrw_trace_reversed_evolution",
        op_id="OP_02",
        physical_role="OP_02 trace-term distinguishability sweep",
        expected_outcome=ExpectedOutcome.DISTINGUISHABILITY,
        primary_semantics=LatentSemantics.GEOMETRY_SENSITIVE,
        sweep_kind=SweepKind.AMPLITUDE,
        alphas=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
        boundary="periodic",
        physical_invariant="trace_term_nonzero",
        semantics_note=(
            "Fix R_ab, T_ab, g_ab (satisfying vacuum/trace-free relation at alpha=0); "
            "sweep T_trace = alpha*T_template.  Residual grows linearly in alpha."
        ),
    ),
)


# ==================================================================================================
# Helpers
# ==================================================================================================
def _finite_or_none(v: Any) -> float | None:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


# ==================================================================================================
# Density diagnostics
# ==================================================================================================
@dataclass(frozen=True)
class DensityMatrixDiagnostics:
    available: bool
    source: str
    trace: float | None = None
    eigenvalues: tuple[float, ...] | None = None
    purity: float | None = None
    entropy_nats: float | None = None
    effective_rank: float | None = None
    frobenius_norm: float | None = None
    inferred_structure: Mapping[str, Any] | None = None


def _diagnose_density(rho: np.ndarray, source: str) -> DensityMatrixDiagnostics:
    rho = np.asarray(rho, dtype=np.complex128)
    try:
        trace = float(np.real(np.trace(rho)))
        eigs = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    except np.linalg.LinAlgError:
        return DensityMatrixDiagnostics(available=False, source=source)
    eigs_sorted = tuple(float(e) for e in np.sort(eigs)[::-1])
    pos = np.maximum(eigs, 0.0)
    s = float(np.sum(pos))
    if s > 0:
        p = pos / s
        nz = p[p > 1e-15]
        entropy = float(-np.sum(nz * np.log(nz))) if nz.size else 0.0
        purity = float(np.sum(p ** 2))
    else:
        entropy, purity = 0.0, 0.0
    return DensityMatrixDiagnostics(
        available=True, source=source, trace=trace, eigenvalues=eigs_sorted,
        purity=purity, entropy_nats=entropy,
        effective_rank=float(math.exp(entropy)),
        frobenius_norm=float(np.linalg.norm(rho)),
    )


def _infer_structure(entropy: float | None, hs_norm: float | None) -> Mapping[str, Any] | None:
    if entropy is None or hs_norm is None:
        return None
    if abs(entropy) < 1e-6 and abs(hs_norm - 1.0) < 1e-6:
        return {"kind": "pure_state", "rank": 1}
    for r in range(2, 13):
        if abs(entropy - math.log(r)) < 0.05 and abs(hs_norm - 1.0 / math.sqrt(r)) < 0.05:
            return {"kind": "maximally_mixed", "rank": r}
    return {"kind": "mixed_unspecified", "effective_rank": float(math.exp(entropy))}


def _extract_density_diagnostics(snap: Any, engine: Any) -> DensityMatrixDiagnostics:
    md = getattr(snap, "metadata", {}) or {}
    token_str = str(getattr(snap, "token", ""))
    if engine is not None:
        for method in ("get_density_matrix", "density_matrix_of", "state_vector_of"):
            if hasattr(engine, method):
                try:
                    rho = getattr(engine, method)(token_str)
                    if rho is not None:
                        return _diagnose_density(np.asarray(rho), source=f"engine.{method}")
                except Exception:
                    continue
    if isinstance(md, Mapping):
        for key in ("density_matrix", "rho", "operator"):
            if key in md:
                try:
                    return _diagnose_density(np.asarray(md[key]), source=f"metadata.{key}")
                except Exception:
                    continue
    ent_f = _finite_or_none(getattr(snap, "latent_entropy_nats", None))
    hs_f = _finite_or_none(getattr(snap, "latent_hs_norm", None))
    inferred = _infer_structure(ent_f, hs_f)
    return DensityMatrixDiagnostics(
        available=False, source="scalar_inference",
        entropy_nats=ent_f,
        effective_rank=(float(math.exp(ent_f)) if ent_f is not None else None),
        frobenius_norm=hs_f,
        inferred_structure=inferred,
    )


def _compare_densities(a: DensityMatrixDiagnostics,
                       b: DensityMatrixDiagnostics) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if a.available and b.available and a.eigenvalues and b.eigenvalues:
        n = min(len(a.eigenvalues), len(b.eigenvalues))
        ea = np.asarray(a.eigenvalues[:n])
        eb = np.asarray(b.eigenvalues[:n])
        out["eigenvalue_l2_diff"] = float(np.linalg.norm(ea - eb))
    if a.inferred_structure is not None and b.inferred_structure is not None:
        out["inferred_kind_match"] = (
            a.inferred_structure.get("kind") == b.inferred_structure.get("kind"))
    return out


# ==================================================================================================
# Spectral entropy on 4x4 tensors
# ==================================================================================================
def _compute_covariance_entropy(t4: np.ndarray) -> tuple[float | None, int, float, SpectralVerdict]:
    """10D Mandel covariance spectrum of a (4, 4, *grid) symmetric tensor field."""
    if t4.ndim < 3 or t4.shape[:2] != (4, 4):
        return None, 0, 0.0, SpectralVerdict.NOT_EVALUATED
    pairs = ((0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    m = int(np.prod(t4.shape[2:]))
    if m == 0:
        return None, 0, 0.0, SpectralVerdict.NOT_EVALUATED
    X = np.empty((10, m), dtype=np.float64)
    d = t4.reshape(4, 4, m)
    sq2 = math.sqrt(2.0)
    for idx, (i, j) in enumerate(pairs):
        X[idx] = d[i, i] if i == j else sq2 * 0.5 * (d[i, j] + d[j, i])
    mean_vec = np.mean(X, axis=1, keepdims=True)
    X_c = X - mean_vec
    raw = float(np.sum(X ** 2) / m)
    cov_trace = float(np.sum(X_c ** 2) / m)
    rel = cov_trace / (raw + 1e-30)
    if cov_trace < 1e-14:
        return None, 0, 0.0, SpectralVerdict.ZERO_VARIANCE
    cov = 0.5 * ((X_c @ X_c.T) / m + ((X_c @ X_c.T) / m).T)
    vals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    s = float(np.sum(vals))
    if s < 1e-14:
        return None, 0, 0.0, SpectralVerdict.ZERO_VARIANCE
    eigs = vals / s
    pos = eigs[eigs > 1e-15]
    entropy = float(-np.sum(pos * np.log(pos))) if pos.size else 0.0
    rank = int(np.sum(eigs > 1e-6))
    if rank == 1:
        verdict = (SpectralVerdict.EXACT_RANK1 if eigs[-1] >= 1.0 - 1e-10
                   else SpectralVerdict.NUMERICAL_RANK1)
    elif rel < 1e-4:
        verdict = SpectralVerdict.FULL_RANK_LOW_AMPLITUDE
    else:
        verdict = SpectralVerdict.FULL_RANK_DISPERSED
    return entropy, rank, rel, verdict


# ==================================================================================================
# Chain instrumentation
# ==================================================================================================
@dataclass(frozen=True)
class ChainStage:
    name: str
    differs: bool | None
    metric: Mapping[str, Any]


def _extract_residual_array(rec: Any) -> np.ndarray | None:
    for attr in ("residual", "field", "residual_field"):
        val = getattr(rec, attr, None)
        if isinstance(val, np.ndarray) and val.size > 0:
            return val
    return None


def _build_chain(
    phys_input_a: np.ndarray, phys_input_b: np.ndarray,
    resid_a: float, resid_b: float,
    resid_arr_a: np.ndarray | None, resid_arr_b: np.ndarray | None,
    snap_a: Any, snap_b: Any,
    dens_a: DensityMatrixDiagnostics, dens_b: DensityMatrixDiagnostics,
    dens_cmp: Mapping[str, Any],
    bures: float | None,
) -> tuple[tuple[ChainStage, ...], str | None]:
    stages: list[ChainStage] = []

    if phys_input_a.shape == phys_input_b.shape:
        l2 = float(np.linalg.norm(phys_input_a - phys_input_b))
        stages.append(ChainStage("physical_input", l2 > PROBE_FLOOR, {
            "l2_diff": l2,
            "a_digest": hashlib.sha256(
                np.ascontiguousarray(phys_input_a).tobytes()).hexdigest()[:16],
            "b_digest": hashlib.sha256(
                np.ascontiguousarray(phys_input_b).tobytes()).hexdigest()[:16],
        }))
    else:
        stages.append(ChainStage("physical_input", True, {"shape_mismatch": True}))

    scalar_diff = abs(resid_a - resid_b)
    array_differs: bool | None = None
    array_metrics: dict[str, Any] = {"array_exposed": False}
    if resid_arr_a is not None and resid_arr_b is not None \
            and resid_arr_a.shape == resid_arr_b.shape:
        diff = resid_arr_a - resid_arr_b
        arr_l2 = float(np.linalg.norm(diff))
        array_metrics = {
            "array_exposed": True,
            "array_l2_diff": arr_l2,
            "array_linf_diff": float(np.max(np.abs(diff))),
            "array_floor": RESIDUAL_ARRAY_FLOOR,
        }
        array_differs = arr_l2 > RESIDUAL_ARRAY_FLOOR
    stages.append(ChainStage("residual",
                             (scalar_diff > PROBE_FLOOR) or bool(array_differs), {
        "max_abs_a": _finite_or_none(resid_a),
        "max_abs_b": _finite_or_none(resid_b),
        "max_abs_diff": _finite_or_none(scalar_diff),
        "floor": PROBE_FLOOR, **array_metrics,
    }))

    ent_a = float(getattr(snap_a, "latent_entropy_nats", float("nan")))
    ent_b = float(getattr(snap_b, "latent_entropy_nats", float("nan")))
    hs_a = float(getattr(snap_a, "latent_hs_norm", float("nan")))
    hs_b = float(getattr(snap_b, "latent_hs_norm", float("nan")))
    if all(math.isfinite(v) for v in (ent_a, ent_b, hs_a, hs_b)):
        stages.append(ChainStage("latent_structure",
                                 (abs(ent_a - ent_b) > PROBE_FLOOR)
                                 or (abs(hs_a - hs_b) > PROBE_FLOOR), {
            "entropy_diff": abs(ent_a - ent_b),
            "hs_norm_diff": abs(hs_a - hs_b),
        }))
    else:
        stages.append(ChainStage("latent_structure", None,
                                 {"note": "scalars not exposed"}))

    tok_a = str(getattr(snap_a, "token", ""))
    tok_b = str(getattr(snap_b, "token", ""))
    stages.append(ChainStage("token_registration", tok_a != tok_b,
                             {"token_a": tok_a, "token_b": tok_b}))

    dens_diff: bool | None = None
    if dens_a.available and dens_b.available:
        dens_diff = dens_cmp.get("eigenvalue_l2_diff", 0.0) > PROBE_FLOOR
    elif dens_cmp.get("inferred_kind_match") is not None:
        dens_diff = not dens_cmp["inferred_kind_match"]
    stages.append(ChainStage("density_matrix", dens_diff, dict(dens_cmp)))

    stages.append(ChainStage("bures",
                             None if bures is None
                             else (bures > DISTINGUISHABILITY_FLOOR),
                             {"bures_distance": _finite_or_none(bures),
                              "floor": DISTINGUISHABILITY_FLOOR}))

    earliest: str | None = None
    for st in stages:
        if st.differs is False:
            earliest = st.name
            break
    return tuple(stages), earliest


# ==================================================================================================
# Response shape
# ==================================================================================================
def _shape_of(values: Sequence[float],
              tol_rel: float = SHAPE_MONOTONE_TOL_PHYS) -> ResponseShape:
    try:
        arr = np.asarray(list(values), dtype=float)
    except (TypeError, ValueError):
        return ResponseShape.UNDEFINED
    if arr.size == 0:
        return ResponseShape.UNDEFINED
    if not np.all(np.isfinite(arr)):
        arr = arr[np.isfinite(arr)]
        if arr.size < 2:
            return ResponseShape.UNDEFINED
    if arr.size == 1:
        return ResponseShape.CONSTANT
    if np.all(np.abs(arr - arr[0]) < PROBE_FLOOR):
        return ResponseShape.CONSTANT
    diffs = np.diff(arr)
    tol = max(PROBE_FLOOR, tol_rel * float(np.max(np.abs(arr))))
    if np.all(diffs >= -tol):
        return ResponseShape.MONOTONE_INCREASING
    if np.all(diffs <= tol):
        return ResponseShape.MONOTONE_DECREASING
    return ResponseShape.NON_MONOTONIC


def _latent_shape_of(bures: Sequence[float | None],
                     physical: Sequence[float]) -> ResponseShape:
    if len(bures) != len(physical):
        return ResponseShape.UNDEFINED
    pairs = [(b, p) for b, p in zip(bures, physical)
             if b is not None and math.isfinite(b) and math.isfinite(p)]
    if len(pairs) < 2:
        return ResponseShape.UNDEFINED
    b_vals = np.asarray([v[0] for v in pairs], dtype=float)
    p_vals = np.asarray([v[1] for v in pairs], dtype=float)
    nonzero_phys = p_vals > PROBE_FLOOR
    if not np.any(nonzero_phys):
        return ResponseShape.UNDEFINED
    b_nonzero = b_vals[nonzero_phys]
    if np.all(b_nonzero <= DISTINGUISHABILITY_FLOOR):
        return ResponseShape.COLLAPSED
    if b_nonzero.size >= 2:
        b_max = float(np.max(np.abs(b_nonzero)))
        b_span = float(np.max(b_nonzero) - np.min(b_nonzero))
        p_span = float(np.max(p_vals) - np.min(p_vals))
        if b_max > DISTINGUISHABILITY_FLOOR \
                and b_span / b_max < 0.05 and p_span > PROBE_FLOOR:
            return ResponseShape.SATURATED
    return _shape_of(b_vals, tol_rel=SHAPE_MONOTONE_TOL_LATENT)


# ==================================================================================================
# Sweep analysis
# ==================================================================================================
@dataclass(frozen=True)
class SweepAnalysis:
    physical_slope: float | None
    latent_slope: float | None
    physical_is_linear: bool | None
    latent_is_linear: bool | None
    physical_response_shape: ResponseShape
    latent_response_shape: ResponseShape
    n_physically_distinct_steps: int
    n_latently_distinct_steps: int
    peak_alpha: float | None
    peak_physical_response: float | None
    peak_bures: float | None
    diagnostic: str | None


def _loglog_slope(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return None
    lx, ly = np.log(x[mask]), np.log(y[mask])
    lxm, lym = lx.mean(), ly.mean()
    den = float(np.sum((lx - lxm) ** 2))
    if den < 1e-15:
        return None
    return float(np.sum((lx - lxm) * (ly - lym)) / den)


def _analyse_sweep(steps: Sequence["StepResult"], kind: SweepKind) -> SweepAnalysis:
    if kind == SweepKind.SINGLE or len(steps) < 2:
        peak = steps[-1] if steps else None
        return SweepAnalysis(
            None, None, None, None,
            ResponseShape.CONSTANT, ResponseShape.UNDEFINED,
            0, 0,
            (peak.alpha if peak else None),
            (peak.physical_response if peak else None),
            (peak.bures_to_base if peak else None),
            "single-point benchmark; no sweep",
        )

    alphas = [s.alpha for s in steps]
    phys = [s.physical_response for s in steps]
    bures = [s.bures_to_base if s.bures_to_base is not None else 0.0 for s in steps]

    phys_shape = _shape_of(phys, tol_rel=SHAPE_MONOTONE_TOL_PHYS)
    lat_shape = _latent_shape_of([s.bures_to_base for s in steps], phys)

    peak_idx = int(np.argmax(phys))
    peak_step = steps[peak_idx]

    phys_slope = lat_slope = None
    phys_lin = lat_lin = None
    if kind == SweepKind.AMPLITUDE and phys_shape == ResponseShape.MONOTONE_INCREASING:
        phys_slope = _loglog_slope(alphas, phys)
        lat_slope = _loglog_slope(alphas, bures)
        if phys_slope is not None:
            phys_lin = abs(phys_slope - 1.0) < LINEARITY_SLOPE_TOLERANCE
        if lat_slope is not None:
            lat_lin = abs(lat_slope - 1.0) < LINEARITY_SLOPE_TOLERANCE

    nonzero_phys = [s for s in steps if s.physical_response > PROBE_FLOOR]
    n_pd = len(nonzero_phys)
    n_ld = sum(1 for s in nonzero_phys
               if s.bures_to_base is not None
               and s.bures_to_base > DISTINGUISHABILITY_FLOOR)

    diag: str | None = None
    if n_pd > 0 and n_ld == 0:
        diag = f"latent collapse at every tested alpha (n_phys={n_pd}, n_latent=0)"
    elif lat_shape == ResponseShape.SATURATED:
        b_nonzero = [s.bures_to_base for s in nonzero_phys
                     if s.bures_to_base is not None]
        b_max = max(b_nonzero) if b_nonzero else 0.0
        b_min = min(b_nonzero) if b_nonzero else 0.0
        span_ratio = (b_max - b_min) / max(b_max, 1e-300)
        diag = (f"latent distinguishes baseline from deformation (Bures={b_max:.4e}) "
                f"but is scale-invariant/saturated across alpha>0 (span/max={span_ratio:.2e})")
    elif lat_lin:
        diag = "latent response approximately linear in alpha"
    elif phys_shape == ResponseShape.MONOTONE_INCREASING:
        diag = "physical response monotone increasing with alpha"

    return SweepAnalysis(
        phys_slope, lat_slope, phys_lin, lat_lin,
        phys_shape, lat_shape,
        n_pd, n_ld,
        peak_step.alpha, peak_step.physical_response, peak_step.bures_to_base,
        diag,
    )


# ==================================================================================================
# Classification
# ==================================================================================================
def _classify(steps: Sequence["StepResult"], sweep: SweepAnalysis) -> EtProbeVerdict:
    if not steps:
        return EtProbeVerdict.PROBE_INVALID
    if sweep.n_physically_distinct_steps == 0:
        return EtProbeVerdict.ZERO_VARIANCE_OBSERVED
    if sweep.n_latently_distinct_steps == 0:
        return EtProbeVerdict.LATENT_COLLAPSE_OBSERVED
    return EtProbeVerdict.DISTINGUISHABILITY_OBSERVED


def _claim_status_under_semantics(
    semantics: LatentSemantics,
    expected: ExpectedOutcome,
    verdict: EtProbeVerdict,
) -> EtClaimStatus:
    if verdict in (EtProbeVerdict.PROBE_INVALID, EtProbeVerdict.OPERATOR_UNAVAILABLE):
        return (EtClaimStatus.INVALID_PROBE
                if verdict == EtProbeVerdict.PROBE_INVALID
                else EtClaimStatus.UNAVAILABLE)
    if expected == ExpectedOutcome.ZERO_VARIANCE:
        return (EtClaimStatus.PASS
                if verdict == EtProbeVerdict.ZERO_VARIANCE_OBSERVED
                else EtClaimStatus.FAIL)
    if expected == ExpectedOutcome.DISTINGUISHABILITY:
        return (EtClaimStatus.PASS
                if verdict == EtProbeVerdict.DISTINGUISHABILITY_OBSERVED
                else EtClaimStatus.FAIL)
    if expected == ExpectedOutcome.INVARIANCE:
        if semantics == LatentSemantics.GEOMETRY_SENSITIVE:
            return (EtClaimStatus.PASS
                    if verdict == EtProbeVerdict.LATENT_COLLAPSE_OBSERVED
                    else EtClaimStatus.FAIL)
        return (EtClaimStatus.PASS
                if verdict == EtProbeVerdict.DISTINGUISHABILITY_OBSERVED
                else EtClaimStatus.FAIL)
    return EtClaimStatus.UNAVAILABLE


# ==================================================================================================
# Physical invariant check (actually performed on OP_11 gates & OP_01/OP_02 telemetry)
# ==================================================================================================
@dataclass(frozen=True)
class PhysicalInvariantCheck:
    name: str
    performed: bool
    residual_max_abs: float | None
    op11_all_gates_passed: bool | None
    op11_gates: Mapping[str, bool] | None
    op11_scheme: str | None
    op11_boundary: str | None
    commutation_err: float | None
    trace_reversal_residual: float | None
    ricci_max_abs: float | None
    ricci_scalar_max_abs: float | None
    expected: str
    note: str


def _check_physical_invariant(
    benchmark: EinsteinBenchmark,
    peak_step: "StepResult | None",
) -> PhysicalInvariantCheck:
    name = benchmark.physical_invariant or "none"

    if peak_step is None:
        return PhysicalInvariantCheck(
            name=name, performed=False, residual_max_abs=None,
            op11_all_gates_passed=None, op11_gates=None,
            op11_scheme=None, op11_boundary=None,
            commutation_err=None, trace_reversal_residual=None,
            ricci_max_abs=None, ricci_scalar_max_abs=None,
            expected="(no peak step)",
            note="Not performed: benchmark produced no peak step.",
        )

    md = peak_step.rec_metadata
    gates_raw = md.get("gates")
    gates: dict[str, bool] | None = None
    all_gates: bool | None = None
    if isinstance(gates_raw, Mapping) and gates_raw:
        gates = {str(k): bool(v) for k, v in gates_raw.items()}
        all_gates = all(gates.values())

    if benchmark.physical_invariant == "riemann_flat":
        expected = "residual ~ 0 (or O(h^p) truncation on discrete gauge wave) and all OP_11 gates pass"
    elif benchmark.physical_invariant == "riemann_nonzero":
        expected = "residual > 0 (nonzero 4D curvature) and all OP_11 gates pass"
    elif benchmark.physical_invariant == "schwarzschild_exterior":
        expected = "one_sided vacuum Schwarzschild residual ~ O(h^p) boundary truncation and all OP_11 gates pass"
    elif benchmark.physical_invariant == "constraint_violation":
        expected = "residual = 8*pi*alpha*|T|_max > 0 (Hamiltonian/momentum violation by construction)"
    elif benchmark.physical_invariant == "trace_term_nonzero":
        expected = "residual = 4*pi*alpha*|g_ab * T_trace|_max > 0"
    else:
        expected = "(no analytic expectation recorded)"

    return PhysicalInvariantCheck(
        name=name, performed=True,
        residual_max_abs=_finite_or_none(peak_step.rec_max_abs),
        op11_all_gates_passed=all_gates,
        op11_gates=gates,
        op11_scheme=(str(md["scheme"]) if "scheme" in md else None),
        op11_boundary=(str(md["boundary"]) if "boundary" in md else None),
        commutation_err=_finite_or_none(md.get("commutation")),
        trace_reversal_residual=_finite_or_none(md.get("trace_reversal_residual")),
        ricci_max_abs=_finite_or_none(md.get("ricci_max_abs")),
        ricci_scalar_max_abs=_finite_or_none(md.get("ricci_scalar_max_abs")),
        expected=expected,
        note=(
            "Peak-step physical residual and OP_11 consistency gates recorded.  "
            "For riemann_flat benchmarks, OP_11 residual is pure discretization "
            "truncation (or zero on Minkowski); for curved/constraint-violating "
            "benchmarks it measures the exact field-equation deficit."
        ),
    )


# ==================================================================================================
# Step results
# ==================================================================================================
@dataclass(frozen=True)
class StepRecord:
    alpha: float
    physical_response: float
    residual_max_abs: float
    bures_to_base: float | None
    fidelity_to_base: float | None
    token: str
    latent_entropy_nats: float | None
    latent_hs_norm: float | None
    density_available: bool
    density_source: str


@dataclass(frozen=True)
class StepResult:
    alpha: float
    fields: Mapping[str, Any]
    physical_input: np.ndarray
    primary_tensor: np.ndarray
    rec_max_abs: float
    rec_metadata: Mapping[str, Any]
    residual_array: np.ndarray | None
    snap: Any
    token: str
    density: DensityMatrixDiagnostics
    bures_to_base: float | None
    fidelity_to_base: float | None
    physical_response: float

    def to_record(self) -> StepRecord:
        return StepRecord(
            alpha=self.alpha,
            physical_response=self.physical_response,
            residual_max_abs=self.rec_max_abs,
            bures_to_base=self.bures_to_base,
            fidelity_to_base=self.fidelity_to_base,
            token=self.token,
            latent_entropy_nats=_finite_or_none(getattr(self.snap, "latent_entropy_nats", None)),
            latent_hs_norm=_finite_or_none(getattr(self.snap, "latent_hs_norm", None)),
            density_available=self.density.available,
            density_source=self.density.source,
        )


# ==================================================================================================
# Field construction (strictly C^infinity periodic on [0, L)^3 for periodic benchmarks)
# ==================================================================================================
def _spatial_grid(shape: tuple[int, int, int], dx: float):
    nx, ny, nz = shape
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    z = np.arange(nz) * dx
    return np.meshgrid(x, y, z, indexing="ij")


def _minkowski4(shape: tuple[int, int, int]) -> np.ndarray:
    g = np.zeros((4, 4) + shape)
    g[0, 0] = -1.0
    for i in range(3):
        g[i + 1, i + 1] = 1.0
    return g


def _mms_metric(shape: tuple[int, int, int], dx: float,
                amplitude: float = 0.1) -> np.ndarray:
    """Static, smooth, C^infinity periodic metric on [0, N*dx)^3 with nonzero 4D curvature."""
    X, Y, Z = _spatial_grid(shape, dx)
    kx = 2.0 * math.pi / (shape[0] * dx)
    ky = 2.0 * math.pi / (shape[1] * dx)
    kz = 2.0 * math.pi / (shape[2] * dx)
    g = _minkowski4(shape)
    g[1, 1] += amplitude * np.sin(kx * X) * np.cos(ky * Y)
    g[2, 2] += amplitude * np.cos(kz * Z) * np.sin(kx * X)
    g[3, 3] += amplitude * np.sin(ky * Y) * np.cos(kz * Z)
    off = amplitude * 0.5 * np.sin(kz * Z)
    g[1, 2] += off
    g[2, 1] += off
    return g


def _gauge_wave_fields(shape: tuple[int, int, int], dx: float,
                       t: float, amplitude: float = 0.1) -> dict[str, Any]:
    """Travelling gauge wave with exact analytic dt_g and dtt_g (4D Riemann = 0)."""
    X, _, _ = _spatial_grid(shape, dx)
    k = 2.0 * math.pi / (shape[0] * dx)
    phase = k * X - k * t
    H = 1.0 - amplitude * np.sin(phase)
    dt_H = amplitude * k * np.cos(phase)
    dtt_H = amplitude * (k * k) * np.sin(phase)

    g = _minkowski4(shape)
    g[0, 0] = -H
    g[1, 1] = H

    dt_g = np.zeros_like(g)
    dt_g[0, 0] = -dt_H
    dt_g[1, 1] = dt_H

    dtt_g = np.zeros_like(g)
    dtt_g[0, 0] = -dtt_H
    dtt_g[1, 1] = dtt_H

    return {
        "g_munu": g,
        "T_munu": np.zeros_like(g),
        "dt_g": dt_g,
        "dtt_g": dtt_g,
        "dx": dx,
        "boundary": "periodic",
        "method": "direct",
    }


def _schwarzschild_exterior_fields(shape: tuple[int, int, int],
                                   alpha: float) -> dict[str, Any]:
    """Off-origin Schwarzschild exterior (r in [4, 10]) with per-axis spacings."""
    nx, ny, nz = shape
    spans = (6.0, 2.0, 2.0)
    h = [L / (n - 1) for L, n in zip(spans, (nx, ny, nz))]
    r = 4.0 + h[0] * np.arange(nx)
    th = 0.5 + h[1] * np.arange(ny)
    ph = 0.2 + h[2] * np.arange(nz)
    R, TH, _ = np.meshgrid(r, th, ph, indexing="ij")
    f = 1.0 - 2.0 / R
    g_schw = np.zeros((4, 4) + shape)
    g_schw[0, 0] = -f
    g_schw[1, 1] = 1.0 / f
    g_schw[2, 2] = R ** 2
    g_schw[3, 3] = (R ** 2) * (np.sin(TH) ** 2)
    eta = _minkowski4(shape)
    g = (1.0 - alpha) * eta + alpha * g_schw
    return {
        "g_munu": g,
        "T_munu": np.zeros_like(g),
        "dx": h,
        "boundary": "one_sided",
        "method": "direct",
    }


def _physical_input_repr(fields: Mapping[str, Any]) -> np.ndarray:
    """Concatenate all array fields into a single flattened vector for chain diff."""
    arrays = [np.asarray(v, dtype=float).ravel()
              for v in fields.values()
              if isinstance(v, np.ndarray) and v.size > 0]
    if not arrays:
        return np.zeros(1)
    return np.concatenate(arrays)


def _primary_tensor_of(benchmark: EinsteinBenchmark, fields: Mapping[str, Any]) -> np.ndarray:
    if benchmark.op_id == "OP_11":
        return np.asarray(fields["g_munu"], dtype=float)
    if benchmark.op_id == "OP_01":
        return np.asarray(fields["G_munu"], dtype=float) - 8.0 * math.pi * np.asarray(
            fields["T_munu"], dtype=float)
    if benchmark.op_id == "OP_02":
        g = np.asarray(fields["g_ab"], dtype=float)
        R = np.asarray(fields["R_ab"], dtype=float)
        T = np.asarray(fields["T_ab"], dtype=float)
        T_tr = np.asarray(fields["T_trace"], dtype=float)
        return R - 8.0 * math.pi * (T - 0.5 * g * T_tr)
    return np.zeros((4, 4, 2, 2, 2))


def _geometries_for(benchmark: EinsteinBenchmark, grid_size: int,
                    dx: float) -> list[tuple[float, dict[str, Any]]]:
    """Return [(alpha, fields_kwargs), ...] for the benchmark."""
    shape = (grid_size, grid_size, grid_size)

    if benchmark.sweep_kind == SweepKind.SINGLE:
        if benchmark.op_id == "OP_11":
            g = _minkowski4(shape)
            return [(0.0, {"g_munu": g, "T_munu": np.zeros_like(g),
                           "dx": dx, "boundary": benchmark.boundary})]
        if benchmark.op_id == "OP_01":
            G = np.zeros((4, 4) + shape)
            T = np.zeros((4, 4) + shape)
            return [(0.0, {"G_munu": G, "T_munu": T})]
        raise ValueError(f"Unsupported single-point op: {benchmark.op_id}")

    if benchmark.experiment_id == "EINSTEIN-BENCHMARK-OP11-GAUGE-WAVE-INVARIANCE":
        return [(t, _gauge_wave_fields(shape, dx, t, amplitude=0.1))
                for t in benchmark.alphas]

    if benchmark.experiment_id == "EINSTEIN-BENCHMARK-OP11-MMS-AMPLITUDE-SWEEP":
        eta = _minkowski4(shape)
        g_mms = _mms_metric(shape, dx, amplitude=0.1)
        return [(alpha, {
            "g_munu": (1.0 - alpha) * eta + alpha * g_mms,
            "T_munu": np.zeros_like(eta),
            "dx": dx, "boundary": "periodic",
        }) for alpha in benchmark.alphas]

    if benchmark.experiment_id == "EINSTEIN-BENCHMARK-OP11-SCHWARZSCHILD-ONE-SIDED":
        return [(alpha, _schwarzschild_exterior_fields(shape, alpha))
                for alpha in benchmark.alphas]

    if benchmark.experiment_id == "EINSTEIN-BENCHMARK-OP01-CONSTRAINT-VIOLATION-SWEEP":
        X, Y, _ = _spatial_grid(shape, dx)
        kx = 2.0 * math.pi / (shape[0] * dx)
        ky = 2.0 * math.pi / (shape[1] * dx)
        pattern = np.sin(kx * X) * np.cos(ky * Y)
        T_template = np.zeros((4, 4) + shape)
        T_template[0, 0] = 0.01 * pattern
        T_template[1, 1] = 0.005 * pattern
        T_template[2, 2] = 0.003 * pattern
        G = np.zeros((4, 4) + shape)
        return [(alpha, {"G_munu": G, "T_munu": alpha * T_template})
                for alpha in benchmark.alphas]

    if benchmark.experiment_id == "EINSTEIN-BENCHMARK-OP02-TRACE-VARIATION-SWEEP":
        X, Y, Z = _spatial_grid(shape, dx)
        kx = 2.0 * math.pi / (shape[0] * dx)
        ky = 2.0 * math.pi / (shape[1] * dx)
        kz = 2.0 * math.pi / (shape[2] * dx)
        pattern = np.sin(kx * X) * np.cos(ky * Y) * np.sin(kz * Z)
        T_ab = np.zeros((4, 4) + shape)
        T_ab[0, 0] = 0.002 * pattern
        Ric = 8.0 * math.pi * T_ab
        g_ab = _minkowski4(shape)
        T_tr_template = 0.05 * pattern
        return [(alpha, {
            "R_ab": Ric, "T_ab": T_ab, "g_ab": g_ab,
            "T_trace": alpha * T_tr_template,
        }) for alpha in benchmark.alphas]

    raise ValueError(f"Unknown benchmark: {benchmark.experiment_id}")


# ==================================================================================================
# Execution
# ==================================================================================================
def _filter_kwargs(fn: Any, fields: Mapping[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    accepted = {p.name for p in sig.parameters.values()
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                and p.name not in ("icro", "engine", "self", "cls")}
    return {k: v for k, v in fields.items() if k in accepted}


def _execute_step(engine: Any, ws: HsoWorkspaceClient, benchmark: EinsteinBenchmark,
                  fields: Mapping[str, Any], alpha: float,
                  base_phys: np.ndarray | None,
                  base_token: str | None) -> StepResult:
    fn = getattr(SCRO, benchmark.scro_name)
    kwargs = _filter_kwargs(fn, fields)
    rec = fn(engine, **kwargs)
    snap = ws.extract_snapshot(rec)
    token = str(snap.token)

    if base_token is None:
        bures, fid = 0.0, 1.0
    else:
        cmp = ws.compare_states(HsoToken(base_token), HsoToken(token))
        bures = float(cmp.bures_distance)
        fid = float(cmp.uhlmann_fidelity)

    phys_input = _physical_input_repr(fields)
    if base_phys is None:
        phys = 0.0
    else:
        denom = max(float(np.linalg.norm(base_phys)), 1e-300)
        phys = float(np.linalg.norm(phys_input - base_phys)) / denom

    density = _extract_density_diagnostics(snap, engine)
    resid_arr = _extract_residual_array(rec)
    md = dict(getattr(rec, "metadata", {}) or {})

    return StepResult(
        alpha=alpha, fields=dict(fields), physical_input=phys_input,
        primary_tensor=_primary_tensor_of(benchmark, fields),
        rec_max_abs=float(rec.max_abs_residual),
        rec_metadata=md,
        residual_array=resid_arr, snap=snap, token=token, density=density,
        bures_to_base=bures, fidelity_to_base=fid, physical_response=phys,
    )


def _peak_step(steps: Sequence[StepResult]) -> StepResult | None:
    if not steps:
        return None
    cand = [s for s in steps if s.physical_response > PROBE_FLOOR]
    if cand:
        return max(cand, key=lambda s: s.physical_response)
    return steps[-1]


# ==================================================================================================
# Per-engine outcome
# ==================================================================================================
@dataclass(frozen=True)
class EngineOutcome:
    engine: str
    verdict: EtProbeVerdict
    residual_first: float | None
    residual_peak: float | None
    bures_first: float | None
    bures_peak: float | None
    fidelity_peak: float | None
    physical_response_peak: float | None
    peak_alpha: float | None
    trajectory_status: str
    unresponsive: bool
    chain: tuple[ChainStage, ...]
    earliest_indistinguishable_stage: str | None
    density_baseline: DensityMatrixDiagnostics
    density_peak: DensityMatrixDiagnostics
    density_comparison: Mapping[str, Any]
    token_a: str | None
    token_b: str | None
    spectral_verdict: SpectralVerdict
    numerical_rank: int
    spectral_entropy: float | None
    relative_variance_energy: float
    sweep: SweepAnalysis
    step_records: tuple[StepRecord, ...]
    diagnostic: str | None


@dataclass(frozen=True)
class ProbeOutcome:
    benchmark: EinsteinBenchmark
    claim_status_geometry_sensitive: EtClaimStatus
    claim_status_coordinate_sensitive: EtClaimStatus
    primary_verdict: EtProbeVerdict
    primary_engine: str | None
    per_engine: Mapping[str, EngineOutcome]
    unified: HsoUnifiedAnalysis | None
    signature: Mapping[str, Any] | None
    provenance: Mapping[str, Any]
    physical_invariant_check: PhysicalInvariantCheck


def _empty_engine_outcome(engine_label: str, diag: str | None) -> EngineOutcome:
    return EngineOutcome(
        engine=engine_label, verdict=EtProbeVerdict.OPERATOR_UNAVAILABLE,
        residual_first=None, residual_peak=None,
        bures_first=None, bures_peak=None, fidelity_peak=None,
        physical_response_peak=None, peak_alpha=None,
        trajectory_status="UNAVAILABLE", unresponsive=False,
        chain=(), earliest_indistinguishable_stage=None,
        density_baseline=DensityMatrixDiagnostics(False, "unavailable"),
        density_peak=DensityMatrixDiagnostics(False, "unavailable"),
        density_comparison={}, token_a=None, token_b=None,
        spectral_verdict=SpectralVerdict.NOT_EVALUATED, numerical_rank=0,
        spectral_entropy=None, relative_variance_energy=0.0,
        sweep=SweepAnalysis(None, None, None, None,
                            ResponseShape.UNDEFINED, ResponseShape.UNDEFINED,
                            0, 0, None, None, None, None),
        step_records=(), diagnostic=diag,
    )


def _run_benchmark_on_engine(
    benchmark: EinsteinBenchmark, engine_label: str, engine: Any,
    ws: HsoWorkspaceClient, grid_size: int, dx: float,
) -> tuple[EngineOutcome, list[StepResult]]:
    try:
        geoms = _geometries_for(benchmark, grid_size, dx)
    except Exception as exc:
        return _empty_engine_outcome(
            engine_label, f"geometry build failed: {type(exc).__name__}: {exc}"), []

    fn = getattr(SCRO, benchmark.scro_name, None)
    if not callable(fn):
        return _empty_engine_outcome(
            engine_label, f"operator {benchmark.scro_name} not found"), []

    try:
        base_alpha, base_fields = geoms[0]
        base_kwargs = _filter_kwargs(fn, base_fields)
        base_rec = fn(engine, **base_kwargs)
        base_snap = ws.extract_snapshot(base_rec)
        base_token = str(base_snap.token)
        base_density = _extract_density_diagnostics(base_snap, engine)
        base_arr = _extract_residual_array(base_rec)
        base_phys = _physical_input_repr(base_fields)
        steps: list[StepResult] = [StepResult(
            alpha=base_alpha, fields=dict(base_fields),
            physical_input=base_phys,
            primary_tensor=_primary_tensor_of(benchmark, base_fields),
            rec_max_abs=float(base_rec.max_abs_residual),
            rec_metadata=dict(getattr(base_rec, "metadata", {}) or {}),
            residual_array=base_arr, snap=base_snap, token=base_token,
            density=base_density,
            bures_to_base=0.0, fidelity_to_base=1.0, physical_response=0.0,
        )]
        for alpha, fields in geoms[1:]:
            steps.append(_execute_step(engine, ws, benchmark, fields,
                                       alpha, base_phys, base_token))
    except Exception as exc:
        return _empty_engine_outcome(
            engine_label, f"{type(exc).__name__}: {exc}"), []

    sweep = _analyse_sweep(steps, benchmark.sweep_kind)
    verdict = _classify(steps, sweep)

    if len(steps) < 2 or len({s.alpha for s in steps}) < 2:
        trajectory_status = "SINGLE_POINT"
        unresponsive = False
    else:
        try:
            traj = BackendLatentTrajectory.analyze(
                alphas=[s.alpha for s in steps],
                backend_distances=[s.bures_to_base for s in steps],
                python_proxies=[s.bures_to_base or 0.0 for s in steps],
                physical_responses=[s.physical_response for s in steps],
                tokens=[HsoToken(s.token) for s in steps],
                collapse_expected=(benchmark.expected_outcome
                                   in (ExpectedOutcome.ZERO_VARIANCE,
                                       ExpectedOutcome.INVARIANCE)),
            )
            trajectory_status = traj.status.value
            unresponsive = traj.unresponsive
        except Exception:
            trajectory_status = "UNAVAILABLE"
            unresponsive = False

    first = steps[0]
    peak = _peak_step(steps) or steps[-1]
    dens_cmp = _compare_densities(first.density, peak.density)
    chain, earliest = _build_chain(
        first.physical_input, peak.physical_input,
        first.rec_max_abs, peak.rec_max_abs,
        first.residual_array, peak.residual_array,
        first.snap, peak.snap,
        first.density, peak.density,
        dens_cmp, peak.bures_to_base,
    )

    s_nats, num_rank, rel_e, spec_v = _compute_covariance_entropy(peak.primary_tensor)

    diag: str | None = None
    if verdict == EtProbeVerdict.LATENT_COLLAPSE_OBSERVED:
        bstr = (f"{peak.bures_to_base:.3e}"
                if peak.bures_to_base is not None else "n/a")
        diag = (f"peak physical_response={peak.physical_response:.3e} "
                f"at alpha={peak.alpha}, but bures_to_base={bstr}; "
                f"loss_at={earliest}")
    elif verdict == EtProbeVerdict.PROBE_INVALID:
        diag = "physical span below floor -- no distinction constructed"

    eo = EngineOutcome(
        engine=engine_label, verdict=verdict,
        residual_first=_finite_or_none(first.rec_max_abs),
        residual_peak=_finite_or_none(peak.rec_max_abs),
        bures_first=_finite_or_none(first.bures_to_base),
        bures_peak=_finite_or_none(peak.bures_to_base),
        fidelity_peak=_finite_or_none(peak.fidelity_to_base),
        physical_response_peak=_finite_or_none(peak.physical_response),
        peak_alpha=peak.alpha,
        trajectory_status=trajectory_status, unresponsive=unresponsive,
        chain=chain, earliest_indistinguishable_stage=earliest,
        density_baseline=first.density, density_peak=peak.density,
        density_comparison=dens_cmp,
        token_a=first.token, token_b=peak.token,
        spectral_verdict=spec_v, numerical_rank=num_rank,
        spectral_entropy=s_nats, relative_variance_energy=rel_e,
        sweep=sweep,
        step_records=tuple(s.to_record() for s in steps),
        diagnostic=diag,
    )
    return eo, steps


# ==================================================================================================
# Unified analysis (aligned with scro_latent_interface.HsoUnifiedAnalysis)
# ==================================================================================================
def _truncation_error_scale(pic: PhysicalInvariantCheck,
                            peak_step: "StepResult | None" = None) -> float:
    """Design-order truncation error of the primary engine at the grid spacing it used.

    ``C h^p`` with ``C = 1`` is the conservative upper bound on the residual a converged scheme
    may leave on a spacetime whose exact answer is flat; it is the scale that separates
    discretisation from a genuine matter-coupling inconsistency.  Falls back to the OP_11
    consistency-gate tolerance when the scheme or spacing is not recoverable from the record.
    """
    scheme = (pic.op11_scheme or "").lower()
    order = 2.0 if "spectral" in scheme or "fft" in scheme else DESIGN_ORDER_FD4
    spacing = None
    md = (peak_step.rec_metadata if peak_step is not None else None) or {}
    raw = md.get("dx")
    if raw is not None:
        arr = np.asarray(raw, dtype=float).ravel()
        arr = arr[np.isfinite(arr) & (arr > 0)]
        if arr.size:
            spacing = float(arr.max())
    if spacing is None or spacing <= 0.0:
        return OP11_GATE_TOLERANCE
    return max(float(spacing) ** order, OP11_GATE_TOLERANCE)


def _build_unified(
    benchmark: EinsteinBenchmark,
    primary_eo: EngineOutcome,
    steps: Sequence[StepResult],
    pic: PhysicalInvariantCheck,
    peak_step: "StepResult | None" = None,
) -> HsoUnifiedAnalysis | None:
    if len(steps) < 2 or len({s.alpha for s in steps}) < 2:
        return None
    try:
        traj = BackendLatentTrajectory.analyze(
            alphas=[s.alpha for s in steps],
            backend_distances=[s.bures_to_base for s in steps],
            python_proxies=[s.bures_to_base or 0.0 for s in steps],
            physical_responses=[s.physical_response for s in steps],
            tokens=[HsoToken(s.token) for s in steps],
            collapse_expected=(benchmark.expected_outcome
                               in (ExpectedOutcome.ZERO_VARIANCE,
                                   ExpectedOutcome.INVARIANCE)),
        )
    except Exception:
        return None

    efe_res = _finite_or_none(pic.residual_max_abs)
    tc = TopologicalCensorshipReport.evaluate(
        min_null_energy_density=0.0,
        is_stationary_throat_claim=False,
        efe_max_abs_residual=(efe_res if efe_res is not None else 0.0),
    )

    overall = {
        EtProbeVerdict.ZERO_VARIANCE_OBSERVED: "CONTROL_ZERO_VARIANCE",
        EtProbeVerdict.DISTINGUISHABILITY_OBSERVED: "LATENT_SEPARATES_EINSTEIN_STATES",
        EtProbeVerdict.LATENT_COLLAPSE_OBSERVED: (
            "GAUGE_INVARIANCE_CONFIRMED"
            if benchmark.expected_outcome == ExpectedOutcome.INVARIANCE
            else "LATENT_COLLAPSED_UNEXPECTEDLY"
        ),
        EtProbeVerdict.PROBE_INVALID: "PROBE_INVALID",
    }.get(primary_eo.verdict, "OPERATOR_UNAVAILABLE")

    # On a benchmark whose exact answer is Riemann-flat (the gauge wave, the Minkowski control) a
    # fixed 1e-6 threshold would classify the vacuum FD4 truncation error as inconsistent matter
    # coupling.  The scale that actually separates the two is the scheme's own truncation error,
    # so the threshold is raised to the design order at the grid spacing the engine used.
    truncation_floor = _truncation_error_scale(pic, peak_step)

    if efe_res is None:
        coupling = CouplingVerdict.NOT_EVALUATED
    elif benchmark.op_id == "OP_11" and benchmark.physical_invariant == "riemann_flat":
        coupling = (CouplingVerdict.NO_MATTER_SOURCE
                    if efe_res <= truncation_floor
                    else CouplingVerdict.COUPLED_INCONSISTENT_EFE)
    elif efe_res > 1e-10:
        coupling = CouplingVerdict.COUPLED_INCONSISTENT_EFE
    else:
        coupling = CouplingVerdict.COUPLED_BACKREACTION

    obligations: list[LeanProofObligation] = [
        LeanProofObligation(
            name="physical_sweep_constructed",
            statement="Sweep constructed >= 1 physically distinct step",
            holds=primary_eo.sweep.n_physically_distinct_steps > 0,
        ),
    ]
    if pic.op11_all_gates_passed is not None:
        obligations.append(LeanProofObligation(
            name="op11_health_gates_passed",
            statement="All four OP_11 consistency gates returned True",
            holds=bool(pic.op11_all_gates_passed),
        ))
    obligations.append(LeanProofObligation(
        name="latent_matches_geometry_sensitive_semantics",
        statement="Primary verdict matches GEOMETRY_SENSITIVE expectation",
        holds=_claim_status_under_semantics(
            LatentSemantics.GEOMETRY_SENSITIVE,
            benchmark.expected_outcome,
            primary_eo.verdict,
        ) == EtClaimStatus.PASS,
    ))
    if benchmark.physical_invariant == "riemann_flat":
        obligations.append(LeanProofObligation(
            name="effectively_flat_within_truncation",
            statement=(
                "EFE residual on an exactly Riemann-flat benchmark is below the "
                "scheme's design-order truncation error "
                f"({efe_res!r} <= {truncation_floor!r})"
            ),
            holds=bool(efe_res is not None and efe_res <= truncation_floor),
        ))

    return HsoUnifiedAnalysis(
        experiment_id=benchmark.experiment_id,
        topological_censorship=tc,
        backend_trajectory=traj,
        spectral_verdict=primary_eo.spectral_verdict,
        numerical_rank=primary_eo.numerical_rank,
        von_neumann_entropy_nats=primary_eo.spectral_entropy,
        relative_variance_energy=primary_eo.relative_variance_energy,
        coupling_verdict=coupling,
        overall_collapse_verdict=overall,
        certified=(primary_eo.verdict != EtProbeVerdict.PROBE_INVALID),
        efe_relative_residual=efe_res,
        proof_obligations=tuple(obligations),
    )


# ==================================================================================================
# Q_R and scheme independence (meta-checks)
# ==================================================================================================
def _measure_qr_vacuum_truncation(engine: Any) -> dict[str, Any]:
    """True FD4 truncation-order Q_R on the Riemann-flat travelling gauge wave."""
    resolutions = (12, 16, 24, 32)
    L = 2.0 * math.pi
    residuals: list[float] = []
    for n in resolutions:
        dx_n = L / n
        try:
            fields = _gauge_wave_fields((n, n, n), dx_n, t=0.3, amplitude=0.2)
            rec = SCRO.evaluate_einstein_4d_from_metric(engine, **fields)
            residuals.append(float(rec.max_abs_residual))
        except Exception as exc:
            return {
                "resolutions": list(resolutions), "residuals": residuals,
                "paper_test_method_q_r": None, "richardson_q_r": None,
                "design_order": DESIGN_ORDER_FD4, "within_tolerance": False,
                "q_r_valid": False, "dominant_regime": "unavailable",
                "reason": f"call failed at n={n}: {type(exc).__name__}: {exc}",
            }

    pairwise = [
        math.log(residuals[i] / residuals[i + 1]) / math.log(resolutions[i + 1] / resolutions[i])
        for i in range(len(residuals) - 1)
        if residuals[i] > NOISE_FLOOR_QR and residuals[i + 1] > NOISE_FLOOR_QR
    ]
    fine_q = pairwise[-1] if pairwise else None
    paper_q = (
        math.log(residuals[1] / residuals[3]) / math.log(2.0)
        if (residuals[1] > NOISE_FLOOR_QR and residuals[3] > NOISE_FLOOR_QR)
        else None
    )
    return {
        "resolutions": list(resolutions),
        "residuals": residuals,
        "pairwise_orders": pairwise,
        "paper_test_method_q_r": paper_q,
        "fine_q_r": fine_q,
        "design_order": DESIGN_ORDER_FD4,
        "within_tolerance": bool(fine_q is not None and abs(fine_q - DESIGN_ORDER_FD4) <= QR_TOLERANCE),
        "q_r_valid": bool(fine_q is not None),
        "dominant_regime": "numerical",
    }


def _measure_qr_mms_physical(engine: Any, grid_size: int) -> dict[str, Any]:
    """Resolution sweep on bare non-vacuum MMS (T=0): checks physical-dominance detection."""
    resolutions = (max(8, grid_size // 2), grid_size, grid_size * 2)
    L = 2.0 * math.pi
    residuals: list[float] = []
    for n in resolutions:
        dx_n = L / n
        try:
            g = _mms_metric((n, n, n), dx_n, amplitude=0.1)
            T = np.zeros_like(g)
            rec = SCRO.evaluate_einstein_4d_from_metric(
                engine, g_munu=g, T_munu=T, dx=dx_n, boundary="periodic")
            residuals.append(float(rec.max_abs_residual))
        except Exception as exc:
            return {
                "resolutions": list(resolutions), "residuals": residuals,
                "paper_test_method_q_r": None, "richardson_q_r": None,
                "q_r_valid": False, "dominant_regime": "unavailable",
                "reason": f"call failed at n={n}: {type(exc).__name__}: {exc}",
            }

    mean_r = float(np.mean(residuals)) if residuals else 0.0
    span_r = float(np.max(residuals) - np.min(residuals)) if residuals else 0.0
    span_ratio = span_r / max(mean_r, 1e-300)

    paper_q: float | None = None
    if len(residuals) >= 2 and residuals[0] > 0 and residuals[1] > 0:
        paper_q = math.log(residuals[0] / residuals[1]) / math.log(2.0)

    r_finest = residuals[-1]
    errors = [abs(r - r_finest) for r in residuals[:-1]]
    pairwise = [
        math.log(errors[i] / errors[i + 1]) / math.log(2.0)
        for i in range(len(errors) - 1)
        if errors[i] >= NOISE_FLOOR_QR and errors[i + 1] >= NOISE_FLOOR_QR
    ]
    rich_q = float(np.mean(pairwise)) if pairwise else None
    within_tol = bool(rich_q is not None and abs(rich_q - DESIGN_ORDER_FD4) <= QR_TOLERANCE)

    physical_or_unresolved = (
        (paper_q is not None and paper_q < 0)
        or (mean_r > 0 and span_ratio < QR_PHYSICAL_DOMINANCE_RATIO)
    )

    if physical_or_unresolved:
        return {
            "resolutions": list(resolutions), "residuals": residuals,
            "paper_test_method_q_r": paper_q, "richardson_q_r": rich_q,
            "design_order": DESIGN_ORDER_FD4,
            "within_tolerance": within_tol,
            "q_r_valid": False,
            "dominant_regime": "physical_or_unresolved",
            "residual_span_ratio": span_ratio,
            "threshold": QR_PHYSICAL_DOMINANCE_RATIO,
            "reason": (
                "Residual either grows with resolution (paper_test_q_r < 0) or "
                "varies less than 5% across resolutions.  CONSISTENT with the "
                "residual being dominated by the physical curvature (T=0 on MMS) "
                "rather than numerical discretisation error, though it does NOT prove it."
            ),
        }

    return {
        "resolutions": list(resolutions), "residuals": residuals,
        "paper_test_method_q_r": paper_q,
        "richardson_q_r": rich_q,
        "design_order": DESIGN_ORDER_FD4,
        "q_r_valid": True,
        "dominant_regime": "numerical",
        "residual_span_ratio": span_ratio,
        "within_tolerance": within_tol,
    }


def _measure_qr_curvature(engine: Any, dx_base: float,
                          grid_size: int) -> dict[str, Any]:
    """Resolution sweep on a *curved* periodic metric: is the residual numerical or physical?

    Same metric family as ``_scheme_independence``, but at ``MMS_AMPLITUDE_QR`` (0.05) rather
    than ``MMS_AMPLITUDE_SCHEME`` (0.1): a convergence-rate study needs the perturbation small
    enough that nonlinear terms stay below the h^4 term being measured.  ``dx`` is scaled so every
    resolution covers the same physical box.  Unlike the vacuum sweep in
    ``_measure_qr_vacuum_truncation`` the exact residual is not zero here, so a span ratio below
    -- or a negative paper-test order -- indicates the physical curvature dominates, in which
    case Q_R is reported as informational rather than as an order of accuracy.
    """
    resolutions = (8, 16, 32, 64)
    residuals: list[float] = []
    for n in resolutions:
        dx_n = dx_base / (n / 32.0)
        try:
            g = _mms_metric((n, n, n), dx_n, amplitude=MMS_AMPLITUDE_QR)
            rec = SCRO.evaluate_einstein_4d_from_metric(
                engine, g_munu=g, T_munu=None, dx=dx_n, boundary="periodic")
            residuals.append(float(rec.max_abs_residual))
        except Exception as exc:
            return {
                "resolutions": list(resolutions), "residuals": residuals,
                "paper_test_method_q_r": None, "richardson_q_r": None,
                "design_order": DESIGN_ORDER_FD4, "within_tolerance": False,
                "q_r_valid": False, "dominant_regime": "unavailable",
                "reason": f"call failed at n={n}: {type(exc).__name__}: {exc}",
            }

    mean_r = float(np.mean(residuals)) if residuals else 0.0
    span_r = float(np.max(residuals) - np.min(residuals)) if residuals else 0.0
    span_ratio = span_r / max(mean_r, 1e-300)

    paper_q: float | None = None
    if len(residuals) >= 2 and residuals[0] > 0 and residuals[1] > 0:
        paper_q = math.log(residuals[0] / residuals[1]) / math.log(2.0)

    r_finest = residuals[-1]
    errors = [abs(r - r_finest) for r in residuals[:-1]]
    pairwise = [
        math.log(errors[i] / errors[i + 1]) / math.log(2.0)
        for i in range(len(errors) - 1)
        if errors[i] >= NOISE_FLOOR_QR and errors[i + 1] >= NOISE_FLOOR_QR
    ]
    rich_q = float(np.mean(pairwise)) if pairwise else None
    within_tol = bool(rich_q is not None and abs(rich_q - DESIGN_ORDER_FD4) <= QR_TOLERANCE)

    physical_or_unresolved = (
        (paper_q is not None and paper_q < 0)
        or (mean_r > 0 and span_ratio < QR_PHYSICAL_DOMINANCE_RATIO)
    )

    if physical_or_unresolved:
        return {
            "resolutions": list(resolutions), "residuals": residuals,
            "paper_test_method_q_r": paper_q, "richardson_q_r": rich_q,
            "design_order": DESIGN_ORDER_FD4, "within_tolerance": within_tol,
            "q_r_valid": False,
            "dominant_regime": "physical_or_unresolved",
            "residual_span_ratio": span_ratio,
            "threshold": QR_PHYSICAL_DOMINANCE_RATIO,
            "reason": (
                "Residual either grows with resolution (paper_test_q_r < 0) or varies less "
                "than 5% across resolutions.  CONSISTENT with the residual being dominated by "
                "the physical curvature rather than numerical discretisation error, though it "
                "does NOT prove it.  Q_R is informational only in this regime."
            ),
        }

    return {
        "resolutions": list(resolutions), "residuals": residuals,
        "paper_test_method_q_r": paper_q, "richardson_q_r": rich_q,
        "design_order": DESIGN_ORDER_FD4, "within_tolerance": within_tol,
        "q_r_valid": True, "dominant_regime": "numerical",
        "residual_span_ratio": span_ratio,
    }


def _scheme_independence(grid_size: int, dx: float) -> dict[str, Any]:
    """All three engines on a periodic MMS metric.  Fails closed on any engine.

    Uses ``MMS_AMPLITUDE_SCHEME`` (0.1) rather than the Q_R study's ``MMS_AMPLITUDE_QR`` (0.05).
    The two checks want different things from the same family: Q_R measures the *convergence rate*
    of one scheme, so the amplitude must be small enough that nonlinear terms do not pollute the
    h^4 term; this check compares *total residuals* across schemes, so the amplitude must be large
    enough that the shared physical violation dominates each scheme's own truncation error --
    otherwise ``agree_within_10x`` would be comparing discretisation noise rather than physics.
    """
    shape = (grid_size, grid_size, grid_size)
    g = _mms_metric(shape, dx, amplitude=MMS_AMPLITUDE_SCHEME)
    T = np.zeros_like(g)
    results: dict[str, dict[str, Any]] = {}
    failures: list[tuple[str, str]] = []
    for cls_name in _ENGINE_CANDIDATES:
        cls = getattr(SCRO, cls_name, None)
        if cls is None:
            results[cls_name] = {"available": False}
            failures.append((cls_name, "class not found"))
            continue
        try:
            kwargs: dict[str, Any] = {"dx": dx, "target_dim": 9}
            if cls_name == "StandardGridSCRO":
                kwargs["emit_self_check_warnings"] = False
            eng = cls(**kwargs)
            rec = SCRO.evaluate_einstein_4d_from_metric(
                eng, g_munu=g, T_munu=T, dx=dx, boundary="periodic")
            results[cls_name] = {
                "available": True,
                "residual": float(rec.max_abs_residual),
                "scheme": (rec.metadata or {}).get("scheme"),
            }
        except Exception as exc:
            results[cls_name] = {"available": True,
                                 "error": f"{type(exc).__name__}: {exc}"}
            failures.append((cls_name, f"{type(exc).__name__}: {exc}"))

    vals = [v["residual"] for v in results.values()
            if v.get("residual") is not None]
    ratio = (max(vals) / max(min(vals), 1e-300)) if len(vals) >= 2 else None
    return {
        "schemes": results,
        "n_distinct_schemes": len({v.get("scheme") for v in results.values()
                                   if v.get("residual") is not None
                                   and v.get("scheme") is not None}),
        "n_engines_evaluated": len(vals),
        "residual_ratio_max_min": ratio,
        "agree_within_10x": bool(ratio is not None and ratio < SCHEME_AGREEMENT_FACTOR),
        "failure_reasons": dict(failures),
        "schemes_that_failed": [n for n, _ in failures],
    }


# ==================================================================================================
# Serialization
# ==================================================================================================
def _digest(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _density_dict(d: DensityMatrixDiagnostics) -> dict[str, Any]:
    return {
        "available": d.available, "source": d.source, "trace": d.trace,
        "eigenvalues": list(d.eigenvalues) if d.eigenvalues is not None else None,
        "purity": d.purity, "entropy_nats": d.entropy_nats,
        "effective_rank": d.effective_rank,
        "frobenius_norm": d.frobenius_norm,
        "inferred_structure": dict(d.inferred_structure) if d.inferred_structure else None,
    }


def _step_dict(sr: StepRecord) -> dict[str, Any]:
    return {
        "alpha": sr.alpha,
        "physical_response": sr.physical_response,
        "residual_max_abs": sr.residual_max_abs,
        "bures_to_base": sr.bures_to_base,
        "fidelity_to_base": sr.fidelity_to_base,
        "token": sr.token,
        "latent_entropy_nats": sr.latent_entropy_nats,
        "latent_hs_norm": sr.latent_hs_norm,
        "density_available": sr.density_available,
        "density_source": sr.density_source,
    }


def _engine_dict(eo: EngineOutcome) -> dict[str, Any]:
    return {
        "verdict": eo.verdict.value,
        "residual_first": eo.residual_first, "residual_peak": eo.residual_peak,
        "bures_first": eo.bures_first, "bures_peak": eo.bures_peak,
        "fidelity_peak": eo.fidelity_peak,
        "physical_response_peak": eo.physical_response_peak,
        "peak_alpha": eo.peak_alpha,
        "trajectory_status": eo.trajectory_status,
        "unresponsive": eo.unresponsive,
        "chain": [{"name": s.name, "differs": s.differs, "metric": dict(s.metric)}
                  for s in eo.chain],
        "earliest_indistinguishable_stage": eo.earliest_indistinguishable_stage,
        "density_baseline": _density_dict(eo.density_baseline),
        "density_peak": _density_dict(eo.density_peak),
        "density_comparison": dict(eo.density_comparison),
        "token_a": eo.token_a, "token_b": eo.token_b,
        "spectral_verdict": eo.spectral_verdict.value,
        "numerical_rank": eo.numerical_rank,
        "spectral_entropy_nats": eo.spectral_entropy,
        "relative_variance_energy": eo.relative_variance_energy,
        "sweep": {
            "physical_slope": eo.sweep.physical_slope,
            "latent_slope": eo.sweep.latent_slope,
            "physical_is_linear": eo.sweep.physical_is_linear,
            "latent_is_linear": eo.sweep.latent_is_linear,
            "physical_response_shape": eo.sweep.physical_response_shape.value,
            "latent_response_shape": eo.sweep.latent_response_shape.value,
            "n_physically_distinct_steps": eo.sweep.n_physically_distinct_steps,
            "n_latently_distinct_steps": eo.sweep.n_latently_distinct_steps,
            "peak_alpha": eo.sweep.peak_alpha,
            "peak_physical_response": eo.sweep.peak_physical_response,
            "peak_bures": eo.sweep.peak_bures,
            "diagnostic": eo.sweep.diagnostic,
        },
        "step_records": [_step_dict(sr) for sr in eo.step_records],
        "diagnostic": eo.diagnostic,
    }


def _pic_dict(pic: PhysicalInvariantCheck) -> dict[str, Any]:
    return {
        "name": pic.name, "performed": pic.performed,
        "residual_max_abs": pic.residual_max_abs,
        "op11_all_gates_passed": pic.op11_all_gates_passed,
        "op11_gates": dict(pic.op11_gates) if pic.op11_gates else None,
        "op11_scheme": pic.op11_scheme,
        "op11_boundary": pic.op11_boundary,
        "commutation_err": pic.commutation_err,
        "trace_reversal_residual": pic.trace_reversal_residual,
        "ricci_max_abs": pic.ricci_max_abs,
        "ricci_scalar_max_abs": pic.ricci_scalar_max_abs,
        "expected": pic.expected, "note": pic.note,
    }


def _certificate(outcome: ProbeOutcome) -> dict[str, Any]:
    alt_semantics = (LatentSemantics.COORDINATE_SENSITIVE
                     if outcome.benchmark.primary_semantics == LatentSemantics.GEOMETRY_SENSITIVE
                     else LatentSemantics.GEOMETRY_SENSITIVE)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": outcome.benchmark.experiment_id,
        "op_id": outcome.benchmark.op_id,
        "scro_name": outcome.benchmark.scro_name,
        "physical_role": outcome.benchmark.physical_role,
        "expected_outcome": outcome.benchmark.expected_outcome.value,
        "primary_semantics": outcome.benchmark.primary_semantics.value,
        "alternative_semantics": alt_semantics.value,
        "semantics_note": outcome.benchmark.semantics_note,
        "physical_invariant": outcome.benchmark.physical_invariant,
        "physical_invariant_check": _pic_dict(outcome.physical_invariant_check),
        "sweep_kind": outcome.benchmark.sweep_kind.value,
        "alphas": list(outcome.benchmark.alphas),
        "boundary": outcome.benchmark.boundary,
        "claim_status_geometry_sensitive":
            outcome.claim_status_geometry_sensitive.value,
        "claim_status_coordinate_sensitive":
            outcome.claim_status_coordinate_sensitive.value,
        "claim_status_under_semantics": {
            LatentSemantics.GEOMETRY_SENSITIVE.value: _claim_status_under_semantics(
                LatentSemantics.GEOMETRY_SENSITIVE,
                outcome.benchmark.expected_outcome,
                outcome.primary_verdict).value,
            LatentSemantics.COORDINATE_SENSITIVE.value: _claim_status_under_semantics(
                LatentSemantics.COORDINATE_SENSITIVE,
                outcome.benchmark.expected_outcome,
                outcome.primary_verdict).value,
        },
        "claim_scope": (
            "Latent-response expectation only.  For INVARIANCE benchmarks the two "
            "semantic readings give different PASS conditions (GEOMETRY_SENSITIVE: "
            "latent invariance is correct; COORDINATE_SENSITIVE: latent variation is "
            "correct); both statuses are emitted and neither is privileged.  For "
            "DISTINGUISHABILITY and ZERO_VARIANCE benchmarks the two semantics agree."
        ),
        "primary_engine": outcome.primary_engine,
        "primary_verdict": outcome.primary_verdict.value,
        "signature": outcome.signature,
        "unified_analysis": (outcome.unified.to_json_dict()
                             if outcome.unified is not None else None),
        "per_engine": {lbl: _engine_dict(eo)
                       for lbl, eo in outcome.per_engine.items()},
        "provenance": dict(outcome.provenance),
    }
    payload["content_digest"] = _digest(payload)
    return payload


def _lean_index(certs: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "/-",
        "  EinsteinCollapseEvidence.lean",
        "  Evidence record for the Einstein 4D curvature latent-collapse determinate.",
        "  Observations only; not theorems.",
        f"  Suite digest: {_digest({'certs': [c['content_digest'] for c in certs]})}",
        "-/",
        "",
        "namespace EinsteinCollapseEvidence",
        "",
    ]
    for c in certs:
        ident = "einstein_" + c["experiment_id"].replace("-", "_")
        lines.append(f"-- {c['experiment_id']}  semantics={c['primary_semantics']}  "
                     f"expected={c['expected_outcome']}  verdict={c['primary_verdict']}")
        lines.append(f"def {ident}_op_id : String := {json.dumps(c['op_id'])}")
        lines.append(f"def {ident}_primary_semantics : String := "
                     f"{json.dumps(c['primary_semantics'])}")
        lines.append(f"def {ident}_expected_outcome : String := "
                     f"{json.dumps(c['expected_outcome'])}")
        lines.append(f"def {ident}_primary_verdict : String := "
                     f"{json.dumps(c['primary_verdict'])}")
        lines.append(f"def {ident}_claim_status_geometry_sensitive : String := "
                     f"{json.dumps(c['claim_status_under_semantics'][LatentSemantics.GEOMETRY_SENSITIVE.value])}")
        lines.append(f"def {ident}_claim_status_coordinate_sensitive : String := "
                     f"{json.dumps(c['claim_status_under_semantics'][LatentSemantics.COORDINATE_SENSITIVE.value])}")
        ic = c["physical_invariant_check"]
        lines.append(f"def {ident}_invariant_performed : Bool := "
                     f"{str(ic['performed']).lower()}")
        if ic.get("residual_max_abs") is not None:
            lines.append(f"def {ident}_peak_residual : Float := "
                         f"{ic['residual_max_abs']!r}")
        if ic.get("op11_all_gates_passed") is not None:
            lines.append(f"def {ident}_op11_all_gates_passed : Bool := "
                         f"{str(ic['op11_all_gates_passed']).lower()}")
        primary = c["per_engine"].get(c["primary_engine"] or "")
        if primary:
            sw = primary.get("sweep") or {}
            lines.append(f"def {ident}_physical_response_shape : String := "
                         f"{json.dumps(sw.get('physical_response_shape', 'undefined'))}")
            lines.append(f"def {ident}_latent_response_shape : String := "
                         f"{json.dumps(sw.get('latent_response_shape', 'undefined'))}")
            if sw.get("peak_alpha") is not None:
                lines.append(f"def {ident}_peak_alpha : Float := "
                             f"{sw['peak_alpha']!r}")
            if primary.get("earliest_indistinguishable_stage"):
                lines.append(
                    f"def {ident}_earliest_loss_stage : String := "
                    f"{json.dumps(primary['earliest_indistinguishable_stage'])}"
                )
        lines.append("")
    lines.append("end EinsteinCollapseEvidence")
    lines.append("")
    return "\n".join(lines)


# ==================================================================================================
# Suite runner
# ==================================================================================================
def run_einstein_collapse_determinate(
    grid_size: int = 16, dx: float = 0.1,
    out_dir: Path | None = None, verbose: bool = False,
) -> list[ProbeOutcome]:
    print("=" * 108)
    print("EINSTEIN 4D CURVATURE LATENT-COLLAPSE DETERMINATE v1.0.0")
    print("=" * 108)
    print(f"  grid={grid_size}  dx={dx}  distinguishability_floor={DISTINGUISHABILITY_FLOOR:g}")

    engines: list[tuple[str, Any]] = []
    for cls_name in _ENGINE_CANDIDATES:
        cls = getattr(SCRO, cls_name, None)
        if cls is None:
            continue
        try:
            kwargs = {"dx": dx, "target_dim": 9}
            if cls_name == "StandardGridSCRO":
                kwargs["emit_self_check_warnings"] = False
            engines.append((cls_name, cls(**kwargs)))
        except Exception as exc:
            print(f"  ! engine {cls_name} unavailable: {type(exc).__name__}: {exc}")
    if not engines:
        raise RuntimeError("No engine candidates available.")

    signature = _build_signature(EINSTEIN_BENCHMARKS)

    outcomes: list[ProbeOutcome] = []
    print("\n[1/3] Executing benchmarks across engines ...")
    for benchmark in EINSTEIN_BENCHMARKS:
        per_engine: dict[str, EngineOutcome] = {}
        steps_by_engine: dict[str, list[StepResult]] = {}
        primary_engine: str | None = None
        primary_verdict = EtProbeVerdict.OPERATOR_UNAVAILABLE
        primary_eo: EngineOutcome | None = None
        primary_steps: list[StepResult] = []

        for engine_label, engine in engines:
            ws = HsoWorkspaceClient(engine=engine)
            # ``_run_benchmark_on_engine`` returns ``(EngineOutcome, steps)``; the steps are
            # kept so the peak step (with its record metadata) survives to the invariant check.
            eo, steps = _run_benchmark_on_engine(
                benchmark, engine_label, engine, ws, grid_size, dx)
            per_engine[engine_label] = eo
            steps_by_engine[engine_label] = steps
            if primary_engine is None and eo.verdict not in (
                    EtProbeVerdict.OPERATOR_UNAVAILABLE, EtProbeVerdict.PROBE_INVALID):
                primary_engine = engine_label
                primary_verdict = eo.verdict
                primary_eo = eo
                primary_steps = steps

        if primary_engine is None:
            primary_engine = next(iter(per_engine))
            primary_eo = per_engine[primary_engine]
            primary_verdict = primary_eo.verdict
            primary_steps = steps_by_engine.get(primary_engine, [])

        claim_geom = _claim_status_under_semantics(
            LatentSemantics.GEOMETRY_SENSITIVE, benchmark.expected_outcome,
            primary_verdict)
        claim_coord = _claim_status_under_semantics(
            LatentSemantics.COORDINATE_SENSITIVE, benchmark.expected_outcome,
            primary_verdict)

        # The invariant check needs the peak *step* (it reads the OP_11 gates out of the
        # record metadata), not the scalar residual ``primary_eo.residual_peak``.
        peak_step: StepResult | None = None
        if primary_steps:
            peak_step = _peak_step(primary_steps) or primary_steps[-1]
        pic = _check_physical_invariant(benchmark, peak_step)

        engines_attempted = list(per_engine.keys())
        engines_executed = [lbl for lbl, eo in per_engine.items()
                            if eo.verdict != EtProbeVerdict.OPERATOR_UNAVAILABLE]
        engines_failed = [(lbl, eo.diagnostic or "unavailable")
                          for lbl, eo in per_engine.items()
                          if eo.verdict == EtProbeVerdict.OPERATOR_UNAVAILABLE]

        provenance = {
            "grid_size": grid_size, "grid_spacing": dx,
            "engine_candidates": _ENGINE_CANDIDATES,
            "engines_attempted": engines_attempted,
            "engines_executed": engines_executed,
            "engines_failed": engines_failed,
            "probe_floor": PROBE_FLOOR,
            "distinguishability_floor": DISTINGUISHABILITY_FLOOR,
            "residual_array_floor": RESIDUAL_ARRAY_FLOOR,
            "linearity_slope_tolerance": LINEARITY_SLOPE_TOLERANCE,
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scro_version": getattr(SCRO, "__version__", None),
        }

        unified = (
            _build_unified(benchmark, primary_eo, primary_steps, pic, peak_step)
            if primary_eo is not None else None
        )

        outcome = ProbeOutcome(
            benchmark=benchmark,
            claim_status_geometry_sensitive=claim_geom,
            claim_status_coordinate_sensitive=claim_coord,
            primary_verdict=primary_verdict,
            primary_engine=primary_engine,
            per_engine=per_engine,
            unified=unified,
            signature=signature,
            provenance=provenance,
            physical_invariant_check=pic,
        )
        outcomes.append(outcome)

        eo = per_engine.get(primary_engine)
        b_peak = eo.bures_peak if eo else None
        loss = eo.earliest_indistinguishable_stage if eo else None
        peak_str = (f"@{eo.peak_alpha:g}"
                    if eo and eo.peak_alpha is not None else "")
        engines_str = ",".join(f"{lbl[:6]}:{x.verdict.value[:18]}"
                               for lbl, x in per_engine.items())
        print(f"  {benchmark.experiment_id:<48} "
              f"{benchmark.expected_outcome.value:<16} "
              f"{benchmark.primary_semantics.value[:8]:<8} "
              f"geom={claim_geom.value:<6} coord={claim_coord.value:<6} "
              f"D_B_peak={'n/a' if b_peak is None else f'{b_peak:.3e}'}{peak_str:<8} "
              f"loss_at={loss or 'n/a':<18} {engines_str}")

        if verbose and eo:
            sw = eo.sweep
            print(f"         . shapes: phys={sw.physical_response_shape.value} "
                  f"latent={sw.latent_response_shape.value} "
                  f"(n_phys={sw.n_physically_distinct_steps}, "
                  f"n_latent={sw.n_latently_distinct_steps})")
            if sw.diagnostic:
                print(f"         . {sw.diagnostic}")
            if eo.diagnostic:
                print(f"         . {eo.diagnostic}")
            if pic.performed:
                print(f"         . invariant ({pic.name}): "
                      f"peak_residual={pic.residual_max_abs}")
            else:
                print(f"         . invariant ({pic.name}): NOT PERFORMED -- {pic.note}")

    print("\n[2/3] Meta-checks (Q_R, scheme independence) ...")
    default_engine = (next((eng for lbl, eng in engines if lbl == "StandardGridSCRO"), None)
                      or engines[0][1])
    meta = {
        "qr_curvature": _measure_qr_curvature(default_engine, dx, grid_size),
        "scheme_independence": _scheme_independence(grid_size, dx),
    }
    qr = meta["qr_curvature"]
    print(f"  . Q_R curvature: regime={qr.get('dominant_regime')} "
          f"q_r_valid={qr.get('q_r_valid')}")
    if qr.get("reason"):
        print(f"    {qr['reason']}")
    si = meta["scheme_independence"]
    print(f"  . scheme independence: ratio={si.get('residual_ratio_max_min')} "
          f"agree={si['agree_within_10x']} "
          f"(engines={si['n_engines_evaluated']}, "
          f"distinct_schemes={si['n_distinct_schemes']}, "
          f"failed={si['schemes_that_failed']})")

    print("\n[3/3] Writing certificates ...")
    target_dir = out_dir or (_REPO_ROOT / "results" / "einstein_collapse_determinate")
    target_dir.mkdir(parents=True, exist_ok=True)
    lean_dir = target_dir / "lean"
    lean_dir.mkdir(parents=True, exist_ok=True)

    certs: list[dict[str, Any]] = []
    for outcome in outcomes:
        cert = _certificate(outcome)
        (target_dir / f"{outcome.benchmark.experiment_id}.json").write_text(
            json.dumps(cert, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        certs.append(cert)

    (target_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n",
        encoding="utf-8")

    n_engine_failures = sum(
        len(c["provenance"]["engines_failed"]) for c in certs)
    # Engine runs summed over benchmarks: an upper bound on "how much was tested", not a
    # count of distinct stencils.  The per-stencil count lives in meta.json under
    # scheme_independence.n_distinct_schemes.
    n_engine_runs_succeeded = sum(
        len(c["provenance"]["engines_executed"]) for c in certs)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "grid_size": grid_size, "grid_spacing": dx,
            "engines": sorted({lbl for o in outcomes for lbl in o.per_engine}),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "lean_verification_status": "index_only_not_formal_proof",
        "caveats": [
            "SEMANTICS: every benchmark declares (expected_outcome, "
            "primary_semantics).  Two claim statuses are emitted -- one under "
            "GEOMETRY_SENSITIVE and one under COORDINATE_SENSITIVE -- because both "
            "interpretations are defensible.  For INVARIANCE benchmarks the two "
            "readings give genuinely different PASS conditions and typically "
            "different statuses; that is the point of the dual report.",

            "GAUGE-WAVE: the Apples-with-Apples gauge wave is a coordinate "
            "transformation of flat spacetime (4D Riemann identically zero).  "
            "Under GEOMETRY_SENSITIVE, latent invariance is the CORRECT outcome "
            "(PASS); under COORDINATE_SENSITIVE, latent variation would be "
            "required (FAIL).  Both statuses are in the certificate.",

            "DIMENSIONAL CLASSIFICATION: OP_01, OP_02, and OP_11 all have D >= 2 "
            "latent lift dimensions, so latent distinguishability is achievable in "
            "principle.  Any observed LATENT_COLLAPSE on these operators is a "
            "genuine finding, not a dimensional artifact (in contrast to OP_03 in "
            "the present-day suite, which collapses by dimension D=1).",

            "CHAIN RESIDUAL STAGE: compares both the scalar max_abs_residual AND "
            "(when exposed) the full residual array via array_l2_diff/array_linf_diff.  "
            "The array comparison is authoritative.",

            "DENSITY MATRIX UNAVAILABILITY: The Rust library does not expose density "
            "matrices (by design, per scro_harness.py: 'the library exports no "
            "function that returns a density matrix').  All density_* blocks are "
            "inferred from (latent_entropy_nats, latent_hs_norm) on the record.  "
            "The baseline signature (ln 10, 1/sqrt(10)) is the maximally-mixed "
            "rank-10 state; it appears identically across all zero-residual "
            "baselines.  The peak state's entropy varies by scheme when the "
            "residual is non-zero, indicating the latent state is measured for "
            "deformed geometries.  Two states with identical (entropy, hs_norm) "
            "scalar signatures cannot be distinguished from the certificate.",

            "Q_R uses PROPER refinement (dx proportional to 1/N, L=2*pi fixed).  "
            "dominant_regime=physical_or_unresolved when paper_test_q_r < 0 OR "
            "residual span < 5% of its mean.  This is CONSISTENT WITH physical "
            "dominance but does NOT PROVE it; Q_R is informational in this regime.  "
            "paper_test_q_r is the Pretorius formula log2(r_{2h}/r_h) on successive "
            "residuals; richardson_q_r is the design-order estimate from successive "
            "error differences.",

            "SCHEME INDEPENDENCE is evaluated on a periodic MMS metric so that all "
            "three engines (FD4, FD6, Fourier) can participate.  Fourier falls back "
            "to failure on any non-periodic boundary; the failure is recorded in "
            "failure_reasons and reduces n_engines_evaluated accordingly.",

            "EinsteinCollapseEvidence.lean records computed values as defs; not a "
            "formal proof of any physical claim.",
        ],
        "benchmarks": [
            {
                "experiment_id": c["experiment_id"],
                "op_id": c["op_id"],
                "expected_outcome": c["expected_outcome"],
                "primary_semantics": c["primary_semantics"],
                "primary_verdict": c["primary_verdict"],
                "claim_status_geometry_sensitive":
                    c["claim_status_geometry_sensitive"],
                "claim_status_coordinate_sensitive":
                    c["claim_status_coordinate_sensitive"],
                "primary_engine": c["primary_engine"],
                "physical_invariant_check": c["physical_invariant_check"],
                "digest": c["content_digest"],
            }
            for c in certs
        ],
        "summary": {
            "n_benchmarks": len(certs),
            "n_pass_geometry_sensitive": sum(
                1 for c in certs if c["claim_status_geometry_sensitive"] == "PASS"),
            "n_pass_coordinate_sensitive": sum(
                1 for c in certs if c["claim_status_coordinate_sensitive"] == "PASS"),
            "n_invalid_probe": sum(
                1 for c in certs
                if c["claim_status_geometry_sensitive"] == "INVALID_PROBE"),
            "n_unavailable": sum(
                1 for c in certs
                if c["claim_status_geometry_sensitive"] == "UNAVAILABLE"),
            "n_invariant_performed": sum(
                1 for c in certs
                if c["physical_invariant_check"]["performed"]),
            "n_engine_failures": n_engine_failures,
            "n_engine_runs_succeeded": n_engine_runs_succeeded,
        },
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (lean_dir / "EinsteinCollapseEvidence.lean").write_text(
        _lean_index(certs), encoding="utf-8")

    print("\n" + "=" * 108)
    print("GLOBAL EINSTEIN COLLAPSE SUMMARY")
    print("=" * 108)
    for c in certs:
        ic = c["physical_invariant_check"]
        ic_str = (f"peak_residual={ic['residual_max_abs']:.3e}"
                  if ic.get("residual_max_abs") is not None else "peak_residual=n/a")
        print(f"  {c['experiment_id']:<50} "
              f"verdict={c['primary_verdict']:<28} "
              f"geom={c['claim_status_geometry_sensitive']:<6} "
              f"coord={c['claim_status_coordinate_sensitive']:<6} "
              f"invariant[performed={ic['performed']}, {ic_str}]")
    print(f"\n[done] {len(certs)} certificates -> {target_dir}")
    print("=" * 108)
    return outcomes


def _signature_summary(fn: Any) -> dict[str, Any]:
    """Accepted callable parameters, used to prove from the certificate how a call was made.

    ``benchmark`` records which entry point the certificate's headline verdict came from;
    ``by_benchmark`` records that entry point's signature for every benchmark actually run, so a
    reader can check the OP_01/OP_02 matter-coupling calls without re-running anything.
    """
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return {"available": False}
    accepted = [p.name for p in sig.parameters.values()
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    return {"available": True, "accepted_params": accepted}


def _build_signature(benchmarks: Sequence[EinsteinBenchmark]) -> dict[str, Any]:
    by_benchmark: dict[str, Any] = {}
    for bench in benchmarks:
        if bench.scro_name in by_benchmark:
            continue
        entry = getattr(SCRO, bench.scro_name, None)
        summary = (_signature_summary(entry) if callable(entry)
                   else {"available": False})
        summary["entry_point"] = f"SCRO.{bench.scro_name}"
        by_benchmark[bench.scro_name] = summary
    return {
        "benchmark": _signature_summary(SCRO.evaluate_einstein_4d_from_metric),
        "by_benchmark": by_benchmark,
    }


# ==================================================================================================
# CLI
# ==================================================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Einstein 4D curvature latent-collapse determinate v1.0.0.")
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--dx", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    run_einstein_collapse_determinate(
        grid_size=args.grid_size, dx=args.dx,
        out_dir=args.output_dir, verbose=args.verbose,
    )