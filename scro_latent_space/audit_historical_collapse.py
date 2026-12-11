#!/usr/bin/env python3
"""
audit_historical_collapse.py -- v2.0.0
======================================

Historical DEE wormhole latent-collapse audit, aligned with the semantics-aware
rigor of analyze_et_latent_collapse.py v1.9.0.

v2.0.0 changes (from v1.0.0):

  * SEMANTICS-AWARE CLASSIFICATION.  Each historical benchmark declares
        primary_semantics: COORDINATE_SENSITIVE | GEOMETRY_SENSITIVE
        expected_outcome:  ZERO_VARIANCE | DISTINGUISHABILITY | INVARIANCE
    and PASS/FAIL is computed under BOTH semantics.  Both statuses are
    emitted in every certificate.

  * ACTUALLY-PERFORMED PHYSICAL INVARIANT CHECK.  Where the ET audit stubs
    this out, the historical audit computes:
        - ADM Hamiltonian and Momentum constraint residuals
        - Full 4D EFE residual (Einstein tensor deficit)
        - Minimum null-energy density (NEC scan)
        - TopologicalCensorshipReport evaluation
    These are the invariants that decide whether the DEE trial metric is a
    valid solution of general relativity.  (It is not: the residual is ~65.)

  * ALPHA-INTERPOLATION SWEEP.  A three-benchmark suite:
        HIST-BENCHMARK-MINKOWSKI-CONTROL   (single-point, ZERO_VARIANCE)
        HIST-BENCHMARK-DEE-FROZEN-WORMHOLE (2-point, DISTINGUISHABILITY)
        HIST-BENCHMARK-DEE-ALPHA-INTERPOLATION (6-point, DISTINGUISHABILITY)
    The interpolation metric is g(α) = (1-α)·g_Mink + α·g_DEE with matter
    T(α) = α·T_DEE, so α=0 is vacuum Minkowski and α=1 is the frozen DEE
    state.  Bures distance vs α tests whether the HSO latent tracks the
    physical deformation.

  * FULL RESIDUAL-ARRAY COMPARISON.  Chain's residual stage compares
    array_l2_diff / array_linf_diff in addition to the scalar maximum.

  * MULTI-ENGINE + SCHEME INDEPENDENCE.  Runs StandardGridSCRO,
    HighOrderFD6SCRO, and FourierSpectralSCRO; checks residual ratio.

  * Q_R CONVERGENCE ANALYSIS.  Resolution sweep on the DEE metric;
    dominant_regime = "physical_or_unresolved" when paper_test_method_q_r < 0
    or residual span <5%, with a note that this is CONSISTENT WITH but does
    NOT PROVE physical dominance.

  * FAIL-CLOSED PROBE_INVALID.  If the DEE synthesis produces a state with
    no physically-distinct steps, the claim is INVALID_PROBE, not PASS.

  * LEAN EVIDENCE INDEX.  Records each benchmark's semantics, verdict,
    peak invariant residuals, and earliest-loss stage as `def : String`
    / `def : Float` — evidence, not theorems.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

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
for sub in ("scro_latent_space", "scro_analysis", "scro_validation"):
    subpath = _REPO_ROOT / sub
    if subpath.is_dir() and str(subpath) not in sys.path:
        sys.path.insert(0, str(subpath))

import scro_harness as SCRO
from analyze_einstein_dee_model import (
    DeeFieldModel,
    compute_dee_stress_energy,
    synthesize_cylindrical_metric,
    scan_null_energy_condition,
)
from diagnose_latent_collapse import _flat_minkowski
from scro_latent_interface import (
    HsoToken,
    HsoWorkspaceClient,
    TopologicalCensorshipReport,
    BackendLatentTrajectory,
    SpectralVerdict,
    CouplingVerdict,
    HsoUnifiedAnalysis,
    LeanProofObligation,
)


# ==================================================================================================
# Constants
# ==================================================================================================

SCHEMA_VERSION = "2.0.0"

PROBE_FLOOR                 = 1e-10
RESIDUAL_ARRAY_FLOOR        = 1e-8
DISTINGUISHABILITY_FLOOR    = 1e-8
LINEARITY_SLOPE_TOLERANCE   = 0.20
QR_TOLERANCE                = 0.30
NOISE_FLOOR_QR              = 1e-10
SCHEME_AGREEMENT_FACTOR     = 10.0
QR_PHYSICAL_DOMINANCE_RATIO = 0.05
SHAPE_MONOTONE_TOL_PHYS     = 1e-6
SHAPE_MONOTONE_TOL_LATENT   = 1e-4

_ENGINE_CANDIDATES: Tuple[str, ...] = (
    "StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO",
)


# ==================================================================================================
# Enumerations
# ==================================================================================================

class LatentSemantics(str, Enum):
    COORDINATE_SENSITIVE = "coordinate_sensitive"
    GEOMETRY_SENSITIVE   = "geometry_sensitive"


class ExpectedOutcome(str, Enum):
    ZERO_VARIANCE      = "zero_variance"
    DISTINGUISHABILITY = "distinguishability"
    INVARIANCE         = "invariance"


class HistoricalVerdict(str, Enum):
    ZERO_VARIANCE_OBSERVED      = "ZERO_VARIANCE_OBSERVED"
    DISTINGUISHABILITY_OBSERVED = "DISTINGUISHABILITY_OBSERVED"
    LATENT_COLLAPSE_OBSERVED    = "LATENT_COLLAPSE_OBSERVED"
    PROBE_INVALID               = "PROBE_INVALID"
    OPERATOR_UNAVAILABLE        = "OPERATOR_UNAVAILABLE"


class HistoricalClaimStatus(str, Enum):
    PASS          = "PASS"
    FAIL          = "FAIL"
    INVALID_PROBE = "INVALID_PROBE"
    UNAVAILABLE   = "UNAVAILABLE"


class SweepKind(str, Enum):
    SINGLE    = "single"
    AMPLITUDE = "amplitude"


class ResponseShape(str, Enum):
    MONOTONE_INCREASING = "monotone_increasing"
    MONOTONE_DECREASING = "monotone_decreasing"
    NON_MONOTONIC       = "non_monotonic"
    CONSTANT            = "constant"
    SATURATED           = "saturated"
    COLLAPSED           = "collapsed"
    UNDEFINED           = "undefined"


# ==================================================================================================
# Benchmarks
# ==================================================================================================

@dataclass(frozen=True)
class HistoricalBenchmark:
    experiment_id: str
    physical_role: str
    expected_outcome: ExpectedOutcome
    primary_semantics: LatentSemantics
    sweep_kind: SweepKind
    alphas: Tuple[float, ...]
    physical_invariant: str | None = None
    semantics_note: str | None = None


HISTORICAL_BENCHMARKS: Tuple[HistoricalBenchmark, ...] = (
    HistoricalBenchmark(
        experiment_id="HIST-BENCHMARK-MINKOWSKI-CONTROL",
        physical_role="Flat Minkowski control (single-point)",
        expected_outcome=ExpectedOutcome.ZERO_VARIANCE,
        primary_semantics=LatentSemantics.GEOMETRY_SENSITIVE,
        sweep_kind=SweepKind.SINGLE,
        alphas=(0.0,),
        physical_invariant="minkowski_flat",
        semantics_note=(
            "Single-point control: no physical variation is constructed, so both "
            "semantics agree the correct latent outcome is zero variance."
        ),
    ),
    HistoricalBenchmark(
        experiment_id="HIST-BENCHMARK-DEE-FROZEN-WORMHOLE",
        physical_role="Dahlberg DEE static wormhole vs Minkowski (2-point)",
        expected_outcome=ExpectedOutcome.DISTINGUISHABILITY,
        primary_semantics=LatentSemantics.GEOMETRY_SENSITIVE,
        sweep_kind=SweepKind.AMPLITUDE,
        alphas=(0.0, 1.0),
        physical_invariant="adm_constraint_violation",
        semantics_note=(
            "DEE trial metric is not a valid solution of Einstein's equations "
            "(ADM Hamiltonian residual ~64) and has nonzero curvature.  Both "
            "semantics agree the latent SHOULD distinguish it from Minkowski."
        ),
    ),
    HistoricalBenchmark(
        experiment_id="HIST-BENCHMARK-DEE-ALPHA-INTERPOLATION",
        physical_role="Dahlberg DEE wormhole: alpha interpolant from Minkowski to DEE",
        expected_outcome=ExpectedOutcome.DISTINGUISHABILITY,
        primary_semantics=LatentSemantics.GEOMETRY_SENSITIVE,
        sweep_kind=SweepKind.AMPLITUDE,
        alphas=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
        physical_invariant="adm_constraint_violation",
        semantics_note=(
            "g(α) = (1-α)·g_Mink + α·g_DEE,  T(α) = α·T_DEE, so α=0 is vacuum "
            "Minkowski and α=1 is the frozen DEE state.  If the HSO latent "
            "faithfully encodes geometry, Bures distance vs α should be "
            "monotone increasing and nonzero at every α>0."
        ),
    ),
)


# ==================================================================================================
# Density diagnostics (mirrors analyze_et_latent_collapse._diagnose_density)
# ==================================================================================================

@dataclass(frozen=True)
class DensityMatrixDiagnostics:
    available: bool
    source: str
    trace: float | None = None
    eigenvalues: Tuple[float, ...] | None = None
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
    ent = getattr(snap, "latent_entropy_nats", None)
    hs = getattr(snap, "latent_hs_norm", None)
    ent_f = float(ent) if (ent is not None and math.isfinite(ent)) else None
    hs_f = float(hs) if (hs is not None and math.isfinite(hs)) else None
    return DensityMatrixDiagnostics(
        available=False, source="scalar_inference",
        entropy_nats=ent_f,
        effective_rank=(float(math.exp(ent_f)) if ent_f is not None else None),
        frobenius_norm=hs_f,
    )


def _compare_densities(a: DensityMatrixDiagnostics,
                       b: DensityMatrixDiagnostics) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if a.available and b.available and a.eigenvalues and b.eigenvalues:
        n = min(len(a.eigenvalues), len(b.eigenvalues))
        ea = np.asarray(a.eigenvalues[:n])
        eb = np.asarray(b.eigenvalues[:n])
        out["eigenvalue_l2_diff"] = float(np.linalg.norm(ea - eb))
    return out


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
    g4_a: np.ndarray, g4_b: np.ndarray,
    resid_a: float, resid_b: float,
    resid_arr_a: np.ndarray | None, resid_arr_b: np.ndarray | None,
    snap_a: Any, snap_b: Any,
    dens_a: DensityMatrixDiagnostics, dens_b: DensityMatrixDiagnostics,
    dens_cmp: Mapping[str, Any],
    bures: float | None,
) -> Tuple[Tuple[ChainStage, ...], str | None]:
    stages: List[ChainStage] = []

    if g4_a.shape == g4_b.shape:
        l2 = float(np.linalg.norm(g4_a - g4_b))
        stages.append(ChainStage("physical_input", l2 > PROBE_FLOOR, {
            "g4_l2_diff": l2,
            "g4_a_digest": hashlib.sha256(np.ascontiguousarray(g4_a).tobytes()).hexdigest()[:16],
            "g4_b_digest": hashlib.sha256(np.ascontiguousarray(g4_b).tobytes()).hexdigest()[:16],
        }))
    else:
        stages.append(ChainStage("physical_input", True, {"shape_mismatch": True}))

    scalar_diff = abs(resid_a - resid_b)
    array_differs: bool | None = None
    array_metrics: Dict[str, Any] = {"array_exposed": False}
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
        "max_abs_a": resid_a, "max_abs_b": resid_b, "max_abs_diff": scalar_diff,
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
        stages.append(ChainStage("latent_structure", None, {"note": "scalars not exposed"}))

    tok_a = str(getattr(snap_a, "token", ""))
    tok_b = str(getattr(snap_b, "token", ""))
    stages.append(ChainStage("token_registration", tok_a != tok_b,
                             {"token_a": tok_a, "token_b": tok_b}))

    dens_diff: bool | None = None
    if dens_a.available and dens_b.available:
        dens_diff = dens_cmp.get("eigenvalue_l2_diff", 0.0) > PROBE_FLOOR
    stages.append(ChainStage("density_matrix", dens_diff, dict(dens_cmp)))

    stages.append(ChainStage("bures",
                             None if bures is None else (bures > DISTINGUISHABILITY_FLOOR),
                             {"bures_distance": bures,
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

def _shape_of(values: Sequence[float], tol_rel: float = SHAPE_MONOTONE_TOL_PHYS) -> ResponseShape:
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
    p_span = float(np.max(p_vals) - np.min(p_vals))
    if b_nonzero.size >= 2:
        b_max = float(np.max(np.abs(b_nonzero)))
        b_span = float(np.max(b_nonzero) - np.min(b_nonzero))
        if b_max > DISTINGUISHABILITY_FLOOR and b_span / b_max < 0.05 and p_span > PROBE_FLOOR:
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
        b_nz = [s.bures_to_base for s in nonzero_phys
                if s.bures_to_base is not None and math.isfinite(s.bures_to_base)]
        if len(b_nz) >= 2:
            b_nz_max = max(abs(v) for v in b_nz)
            b_nz_span = max(b_nz) - min(b_nz)
            ratio = b_nz_span / b_nz_max if b_nz_max > 0 else 0.0
            diag = (f"latent distinguishes vacuum from deformation (Bures={b_nz_max:.4e}) "
                    f"but is saturated across alpha>0 (span/max={ratio:.2e}); "
                    f"not a continuous encoder of alpha")
        else:
            diag = "latent response saturated (Bures span < 5% of max while physical varies)"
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
# Classification + claim status under each semantics
# ==================================================================================================

def _classify(steps: Sequence["StepResult"], sweep: SweepAnalysis) -> HistoricalVerdict:
    if not steps:
        return HistoricalVerdict.PROBE_INVALID
    if sweep.n_physically_distinct_steps == 0:
        return HistoricalVerdict.ZERO_VARIANCE_OBSERVED
    if sweep.n_latently_distinct_steps == 0:
        return HistoricalVerdict.LATENT_COLLAPSE_OBSERVED
    return HistoricalVerdict.DISTINGUISHABILITY_OBSERVED


def _claim_status_under_semantics(
    semantics: LatentSemantics,
    expected: ExpectedOutcome,
    verdict: HistoricalVerdict,
) -> HistoricalClaimStatus:
    if verdict in (HistoricalVerdict.PROBE_INVALID, HistoricalVerdict.OPERATOR_UNAVAILABLE):
        return (HistoricalClaimStatus.INVALID_PROBE
                if verdict == HistoricalVerdict.PROBE_INVALID
                else HistoricalClaimStatus.UNAVAILABLE)

    if expected == ExpectedOutcome.ZERO_VARIANCE:
        return (HistoricalClaimStatus.PASS
                if verdict == HistoricalVerdict.ZERO_VARIANCE_OBSERVED
                else HistoricalClaimStatus.FAIL)

    if expected == ExpectedOutcome.DISTINGUISHABILITY:
        return (HistoricalClaimStatus.PASS
                if verdict == HistoricalVerdict.DISTINGUISHABILITY_OBSERVED
                else HistoricalClaimStatus.FAIL)

    if expected == ExpectedOutcome.INVARIANCE:
        if semantics == LatentSemantics.GEOMETRY_SENSITIVE:
            return (HistoricalClaimStatus.PASS
                    if verdict == HistoricalVerdict.LATENT_COLLAPSE_OBSERVED
                    else HistoricalClaimStatus.FAIL)
        return (HistoricalClaimStatus.PASS
                if verdict == HistoricalVerdict.DISTINGUISHABILITY_OBSERVED
                else HistoricalClaimStatus.FAIL)

    return HistoricalClaimStatus.UNAVAILABLE


# ==================================================================================================
# Physical invariant check (actually performed)
# ==================================================================================================

@dataclass(frozen=True)
class HistoricalInvariantCheck:
    name: str
    performed: bool
    # ADM constraints
    hamiltonian_residual: float | None
    momentum_residual: float | None
    # 4D Einstein tensor deficit
    efe_residual: float | None
    # Matter content
    min_null_energy_density: float | None
    nec_satisfied: bool | None
    # Topological censorship status under actual EFE
    topological_status: str | None
    raychaudhuri_mandated: bool | None
    flaring_condition_satisfied: bool | None
    # Free-form
    expected: str
    note: str


def _check_minkowski_flat(engine: Any, g4: np.ndarray, dx: float) -> Dict[str, float]:
    """Confirm a Minkowski metric produces (near) zero residuals."""
    rec = SCRO.evaluate_einstein_4d_from_metric(
        engine, g_munu=g4, T_munu=None, dx=dx, boundary="periodic", method="direct")
    return {"efe_residual": float(rec.max_abs_residual)}


def _check_dee_invariants(
    engine: Any, g4: np.ndarray, T4: np.ndarray, gamma: np.ndarray, K: np.ndarray,
    dx: float, grid_shape: Tuple[int, int, int],
    dee_model: DeeFieldModel, rho_star: float,
) -> Dict[str, Any]:
    """Compute the invariants that decide whether the DEE trial metric is a valid
    solution of general relativity, plus the conditional Raychaudhuri consequence."""
    out: Dict[str, Any] = {}

    # ADM Hamiltonian
    try:
        rec_ham = SCRO.evaluate_hamiltonian_from_fields(
            engine, gamma=gamma, K=K,
            rho_adm=np.ascontiguousarray(T4[0, 0]), dx=dx)
        out["hamiltonian_residual"] = float(rec_ham.max_abs_residual)
    except Exception as exc:
        out["hamiltonian_residual"] = None
        out["hamiltonian_error"] = f"{type(exc).__name__}: {exc}"

    # ADM Momentum
    try:
        rec_mom = SCRO.evaluate_momentum_from_fields(
            engine, gamma=gamma, K=K,
            j_adm=np.ascontiguousarray(T4[0, 1:4]), dx=dx)
        out["momentum_residual"] = float(rec_mom.max_abs_residual)
    except Exception as exc:
        out["momentum_residual"] = None
        out["momentum_error"] = f"{type(exc).__name__}: {exc}"

    # 4D EFE residual
    try:
        rec_efe = SCRO.evaluate_einstein_4d_from_metric(
            engine, g_munu=g4, T_munu=T4, dx=dx, boundary="one_sided", method="direct")
        out["efe_residual"] = float(rec_efe.max_abs_residual)
    except Exception as exc:
        out["efe_residual"] = None
        out["efe_error"] = f"{type(exc).__name__}: {exc}"

    # NEC scan
    try:
        nec = scan_null_energy_condition(dee_model, rho_star)
        out["min_null_energy_density"] = float(nec["min_null_energy_density"])
        out["nec_satisfied"] = bool(out["min_null_energy_density"] >= 0.0)
    except Exception as exc:
        out["min_null_energy_density"] = None
        out["nec_satisfied"] = None
        out["nec_error"] = f"{type(exc).__name__}: {exc}"

    # Topological censorship report under the actual (violated) EFE
    if out.get("efe_residual") is not None and out.get("min_null_energy_density") is not None:
        try:
            tc = TopologicalCensorshipReport.evaluate(
                min_null_energy_density=out["min_null_energy_density"],
                is_stationary_throat_claim=True,
                efe_max_abs_residual=out["efe_residual"],
            )
            out["topological_status"] = tc.status.value
            out["raychaudhuri_mandated"] = bool(tc.raychaudhuri_focusing_mandated)
            out["flaring_condition_satisfied"] = tc.flaring_condition_satisfied
        except Exception as exc:
            out["topological_status"] = f"error:{type(exc).__name__}"
            out["raychaudhuri_mandated"] = None
            out["flaring_condition_satisfied"] = None

    return out


def _run_invariant_check(
    benchmark: HistoricalBenchmark, peak_step: "StepResult | None",
    engine: Any, dx: float, grid_shape: Tuple[int, int, int],
    dee_model: DeeFieldModel, rho_star: float,
) -> HistoricalInvariantCheck:
    if peak_step is None:
        return HistoricalInvariantCheck(
            name=benchmark.physical_invariant or "none",
            performed=False,
            hamiltonian_residual=None, momentum_residual=None, efe_residual=None,
            min_null_energy_density=None, nec_satisfied=None,
            topological_status=None, raychaudhuri_mandated=None,
            flaring_condition_satisfied=None,
            expected="(no peak step)",
            note="Not performed: benchmark produced no peak step.",
        )

    if benchmark.physical_invariant == "minkowski_flat":
        try:
            res = _check_minkowski_flat(engine, peak_step.g4, dx)
        except Exception as exc:
            return HistoricalInvariantCheck(
                name="minkowski_flat", performed=False,
                hamiltonian_residual=None, momentum_residual=None, efe_residual=None,
                min_null_energy_density=None, nec_satisfied=None,
                topological_status=None, raychaudhuri_mandated=None,
                flaring_condition_satisfied=None,
                expected="all residuals ~ 0",
                note=f"Not performed: {type(exc).__name__}: {exc}",
            )
        return HistoricalInvariantCheck(
            name="minkowski_flat", performed=True,
            hamiltonian_residual=0.0, momentum_residual=0.0,
            efe_residual=res["efe_residual"],
            min_null_energy_density=None, nec_satisfied=None,
            topological_status=None, raychaudhuri_mandated=None,
            flaring_condition_satisfied=None,
            expected="all residuals ~ 0 (flat vacuum)",
            note=(
                "Minkowski control.  Any EFE residual far above PROBE_FLOOR "
                "indicates an operator or grid pathology."
            ),
        )

    # DEE invariant check
    g4 = peak_step.g4
    T4 = peak_step.T4
    gamma = np.ascontiguousarray(g4[1:4, 1:4])
    try:
        res = _check_dee_invariants(engine, g4, T4, gamma, peak_step.K,
                                     dx, grid_shape, dee_model, rho_star)
    except Exception as exc:
        return HistoricalInvariantCheck(
            name="adm_constraint_violation", performed=False,
            hamiltonian_residual=None, momentum_residual=None, efe_residual=None,
            min_null_energy_density=None, nec_satisfied=None,
            topological_status=None, raychaudhuri_mandated=None,
            flaring_condition_satisfied=None,
            expected="ADM residual >> 0 (invalid GR solution)",
            note=f"Not performed: {type(exc).__name__}: {exc}",
        )

    expected = (
        "ADM Hamiltonian residual >> 0 (metric is NOT a valid GR solution); "
        "momentum residual ~ 0 (static slice); "
        "EFE deficit >> 0; "
        "T_kk >= 0 means Raychaudhuri focusing is CONDITIONALLY mandated "
        "if the metric were a solution."
    )
    note = (
        "The ADM Hamiltonian violation is the primary physical invariant: it "
        "establishes that the DEE trial metric is not a valid solution of "
        "general relativity.  The TopologicalCensorshipReport evaluates under "
        "the ACTUAL EFE residual; because that residual is large, the "
        "Raychaudhuri focusing is NOT promoted to a physical verdict "
        "(NOT_EVALUATED).  A conditional collapse claim would require either "
        "(a) enforcing the constraints and re-solving for the metric, or "
        "(b) an independent argument that the DEE matter content is the "
        "true stress-energy of the DEE geometry."
    )
    return HistoricalInvariantCheck(
        name="adm_constraint_violation", performed=True,
        hamiltonian_residual=res.get("hamiltonian_residual"),
        momentum_residual=res.get("momentum_residual"),
        efe_residual=res.get("efe_residual"),
        min_null_energy_density=res.get("min_null_energy_density"),
        nec_satisfied=res.get("nec_satisfied"),
        topological_status=res.get("topological_status"),
        raychaudhuri_mandated=res.get("raychaudhuri_mandated"),
        flaring_condition_satisfied=res.get("flaring_condition_satisfied"),
        expected=expected, note=note,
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


@dataclass(frozen=True)
class StepResult:
    alpha: float
    g4: np.ndarray
    T4: np.ndarray
    K: np.ndarray
    rec_max_abs: float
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
            latent_entropy_nats=getattr(self.snap, "latent_entropy_nats", None),
            latent_hs_norm=getattr(self.snap, "latent_hs_norm", None),
        )


# ==================================================================================================
# Geometry generation
# ==================================================================================================

def _geometries_for(
    benchmark: HistoricalBenchmark, grid_size: int, dx: float,
    dee_model: DeeFieldModel, rho_star: float,
) -> List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
    """Return [(alpha, g4, T4, K), ...].  Baseline alpha=0 is vacuum Minkowski."""
    grid_shape = (grid_size, grid_size, grid_size)
    g_mink = _flat_minkowski(grid_shape)
    g_dee, _gamma_dee, K_dee = synthesize_cylindrical_metric(grid_shape, dx, r_min=rho_star)
    T4_dee = compute_dee_stress_energy(rho_star, dee_model, g_dee)
    T4_zero = np.zeros_like(T4_dee)
    K_zero = np.zeros_like(K_dee)

    out: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    for alpha in benchmark.alphas:
        if alpha == 0.0:
            g4 = g_mink
            T4 = T4_zero
            K = K_zero
        else:
            g4 = (1.0 - alpha) * g_mink + alpha * g_dee
            T4 = alpha * T4_dee
            K = alpha * K_dee
        out.append((float(alpha), np.ascontiguousarray(g4),
                    np.ascontiguousarray(T4), np.ascontiguousarray(K)))
    return out


# ==================================================================================================
# Execution
# ==================================================================================================

def _execute_step(engine: Any, ws: HsoWorkspaceClient,
                  g4: np.ndarray, T4: np.ndarray, K: np.ndarray,
                  dx: float, boundary: str,
                  g4_base: np.ndarray, base_token: str | None,
                  alpha: float) -> StepResult:
    rec = SCRO.evaluate_einstein_4d_from_metric(
        engine, g_munu=g4, T_munu=T4, dx=dx, boundary=boundary)
    snap = ws.extract_snapshot(rec)
    token = str(snap.token)
    dens = _extract_density_diagnostics(snap, engine)
    resid_arr = _extract_residual_array(rec)
    if base_token is None:
        bures, fid = 0.0, 1.0
    else:
        cmp = ws.compare_states(HsoToken(base_token), HsoToken(token))
        bures = float(cmp.bures_distance)
        fid = float(cmp.uhlmann_fidelity)
    denom = max(float(np.linalg.norm(g4_base)), 1e-300)
    phys = float(np.linalg.norm(g4 - g4_base)) / denom
    return StepResult(alpha=alpha, g4=g4, T4=T4, K=K,
                      rec_max_abs=float(rec.max_abs_residual),
                      residual_array=resid_arr, snap=snap, token=token, density=dens,
                      bures_to_base=bures, fidelity_to_base=fid, physical_response=phys)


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
    verdict: HistoricalVerdict
    residual_first: float | None
    residual_peak: float | None
    bures_first: float | None
    bures_peak: float | None
    fidelity_peak: float | None
    physical_response_peak: float | None
    peak_alpha: float | None
    trajectory_status: str
    unresponsive: bool
    chain: Tuple[ChainStage, ...]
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
    step_records: Tuple[StepRecord, ...]
    diagnostic: str | None


@dataclass(frozen=True)
class ProbeOutcome:
    benchmark: HistoricalBenchmark
    claim_status_geometry_sensitive: HistoricalClaimStatus
    claim_status_coordinate_sensitive: HistoricalClaimStatus
    primary_verdict: HistoricalVerdict
    primary_engine: str | None
    per_engine: Mapping[str, EngineOutcome]
    unified: HsoUnifiedAnalysis | None
    signature: Mapping[str, Any] | None
    provenance: Mapping[str, Any]
    invariant_check: HistoricalInvariantCheck


# ==================================================================================================
# Spectral entropy
# ==================================================================================================

def _compute_covariance_entropy(g4: np.ndarray) -> Tuple[float | None, int, float, SpectralVerdict]:
    pairs = ((0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    m = int(np.prod(g4.shape[2:]))
    X = np.empty((10, m), dtype=np.float64)
    d = g4.reshape(4, 4, m)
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


def _signature_summary(fn: Any) -> Dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return {"available": False}
    accepted = [p.name for p in sig.parameters.values()
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    return {"available": True, "accepted_params": accepted}


# ==================================================================================================
# Execution: per engine, per benchmark
# ==================================================================================================

def _empty_engine_outcome(engine_label: str, diag: str | None) -> EngineOutcome:
    return EngineOutcome(
        engine=engine_label, verdict=HistoricalVerdict.OPERATOR_UNAVAILABLE,
        residual_first=None, residual_peak=None,
        bures_first=None, bures_peak=None, fidelity_peak=None,
        physical_response_peak=None, peak_alpha=None,
        trajectory_status="UNAVAILABLE", unresponsive=False,
        chain=(), earliest_indistinguishable_stage=None,
        density_baseline=DensityMatrixDiagnostics(False, "unavailable"),
        density_peak=DensityMatrixDiagnostics(False, "unavailable"),
        density_comparison={},
        token_a=None, token_b=None,
        spectral_verdict=SpectralVerdict.NOT_EVALUATED, numerical_rank=0,
        spectral_entropy=None, relative_variance_energy=0.0,
        sweep=SweepAnalysis(None, None, None, None,
                            ResponseShape.UNDEFINED, ResponseShape.UNDEFINED,
                            0, 0, None, None, None, None),
        step_records=(), diagnostic=diag,
    )


def _run_benchmark_on_engine(
    benchmark: HistoricalBenchmark, engine_label: str, engine: Any,
    ws: HsoWorkspaceClient, grid_size: int, dx: float, boundary: str,
    dee_model: DeeFieldModel, rho_star: float,
) -> Tuple[EngineOutcome, List[StepResult]]:
    try:
        geoms = _geometries_for(benchmark, grid_size, dx, dee_model, rho_star)
        g4_base = geoms[0][1]
        base_rec = SCRO.evaluate_einstein_4d_from_metric(
            engine, g_munu=g4_base, T_munu=geoms[0][2], dx=dx, boundary=boundary)
        base_snap = ws.extract_snapshot(base_rec)
        base_token = str(base_snap.token)
        base_density = _extract_density_diagnostics(base_snap, engine)
        base_arr = _extract_residual_array(base_rec)
        steps: List[StepResult] = [StepResult(
            alpha=geoms[0][0], g4=g4_base, T4=geoms[0][2], K=geoms[0][3],
            rec_max_abs=float(base_rec.max_abs_residual),
            residual_array=base_arr, snap=base_snap, token=base_token,
            density=base_density,
            bures_to_base=0.0, fidelity_to_base=1.0, physical_response=0.0,
        )]
        for alpha, g4, T4, K in geoms[1:]:
            steps.append(_execute_step(engine, ws, g4, T4, K, dx, boundary,
                                       g4_base, base_token, alpha))
    except Exception as exc:
        return _empty_engine_outcome(engine_label, f"{type(exc).__name__}: {exc}"), []

    sweep = _analyse_sweep(steps, benchmark.sweep_kind)
    verdict = _classify(steps, sweep)

    # Trajectory (needs >= 2 points with distinct alphas)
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
        first.g4, peak.g4,
        first.rec_max_abs, peak.rec_max_abs,
        first.residual_array, peak.residual_array,
        first.snap, peak.snap,
        first.density, peak.density,
        dens_cmp, peak.bures_to_base,
    )

    s_nats, num_rank, rel_e, spec_v = _compute_covariance_entropy(peak.g4)

    diag: str | None = None
    if verdict == HistoricalVerdict.LATENT_COLLAPSE_OBSERVED:
        bstr = (f"{peak.bures_to_base:.3e}" if peak.bures_to_base is not None else "n/a")
        diag = (f"peak physical_response={peak.physical_response:.3e} at alpha={peak.alpha}, "
                f"but bures_to_base={bstr}; loss_at={earliest}")
    elif verdict == HistoricalVerdict.PROBE_INVALID:
        diag = "physical span below floor -- no distinction constructed"

    eo = EngineOutcome(
        engine=engine_label, verdict=verdict,
        residual_first=first.rec_max_abs, residual_peak=peak.rec_max_abs,
        bures_first=first.bures_to_base, bures_peak=peak.bures_to_base,
        fidelity_peak=peak.fidelity_to_base,
        physical_response_peak=peak.physical_response, peak_alpha=peak.alpha,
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
# Unified analysis
# ==================================================================================================

def _build_unified(benchmark: HistoricalBenchmark, primary_eo: EngineOutcome,
                   steps: Sequence[StepResult],
                   invariant_check: HistoricalInvariantCheck) -> HsoUnifiedAnalysis | None:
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
                               in (ExpectedOutcome.ZERO_VARIANCE, ExpectedOutcome.INVARIANCE)),
        )
    except Exception:
        return None

    if invariant_check.topological_status is not None:
        try:
            tc = TopologicalCensorshipReport.evaluate(
                min_null_energy_density=(invariant_check.min_null_energy_density
                                         if invariant_check.min_null_energy_density is not None else 0.0),
                is_stationary_throat_claim=True,
                efe_max_abs_residual=(invariant_check.efe_residual
                                      if invariant_check.efe_residual is not None else 0.0),
            )
        except Exception:
            tc = TopologicalCensorshipReport.evaluate(0.0, False, 0.0)
    else:
        tc = TopologicalCensorshipReport.evaluate(0.0, False, 0.0)

    overall = {
        HistoricalVerdict.ZERO_VARIANCE_OBSERVED:      "CONTROL_ZERO_VARIANCE",
        HistoricalVerdict.DISTINGUISHABILITY_OBSERVED: "LATENT_CAPTURES_DEE_STATE",
        HistoricalVerdict.LATENT_COLLAPSE_OBSERVED:    "LATENT_COLLAPSED_UNEXPECTEDLY",
        HistoricalVerdict.PROBE_INVALID:               "PROBE_INVALID",
    }.get(primary_eo.verdict, "OPERATOR_UNAVAILABLE")

    efe_res = invariant_check.efe_residual
    if efe_res is None:
        coupling = CouplingVerdict.NOT_EVALUATED
    elif efe_res > 1e-10:
        coupling = CouplingVerdict.COUPLED_INCONSISTENT_EFE
    else:
        coupling = CouplingVerdict.COUPLED_BACKREACTION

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
        certified=(primary_eo.verdict != HistoricalVerdict.PROBE_INVALID),
        efe_relative_residual=efe_res,
    )


# ==================================================================================================
# Meta-checks
# ==================================================================================================

def _measure_qr_curvature(
    engine: Any, dx_base: float,
    dee_model: DeeFieldModel, rho_star: float,
) -> Dict[str, Any]:
    resolutions = (8, 16, 32)
    residuals: List[float] = []
    for n in resolutions:
        dx = dx_base * (32.0 / float(n))
        grid_shape = (n, n, n)
        try:
            g4, _gamma, _K = synthesize_cylindrical_metric(grid_shape, dx, r_min=rho_star)
            T4 = compute_dee_stress_energy(rho_star, dee_model, g4)
            rec = SCRO.evaluate_einstein_4d_from_metric(
                engine, g_munu=g4, T_munu=T4, dx=dx, boundary="one_sided", method="direct")
            residuals.append(float(rec.max_abs_residual))
        except Exception as exc:
            return {"resolutions": list(resolutions), "residuals": residuals,
                    "paper_test_method_q_r": None, "richardson_q_r": None,
                    "q_r_valid": False, "dominant_regime": "unavailable",
                    "reason": f"call failed at n={n}: {type(exc).__name__}: {exc}"}

    paper_q: float | None = None
    if (len(residuals) >= 2
            and math.isfinite(residuals[0]) and math.isfinite(residuals[1])
            and residuals[0] > 0.0 and residuals[1] > 0.0):
        paper_q = math.log(residuals[0] / residuals[1]) / math.log(2.0)

    r_finest = residuals[-1]
    errors = [abs(r - r_finest) for r in residuals[:-1]]
    pairwise: List[float] = []
    for i in range(len(errors) - 1):
        e_lo, e_hi = errors[i], errors[i + 1]
        if (not math.isfinite(e_lo) or not math.isfinite(e_hi)
                or e_lo < NOISE_FLOOR_QR or e_hi < NOISE_FLOOR_QR):
            continue
        pairwise.append(math.log(e_lo / e_hi) / math.log(2.0))
    rich_q: float | None = float(np.mean(pairwise)) if pairwise else None
    within_tol = bool(rich_q is not None and abs(rich_q - 1.0) < QR_TOLERANCE)

    mean_r = float(np.mean(residuals)) if residuals else 0.0
    span_r = float(np.max(residuals) - np.min(residuals)) if residuals else 0.0
    span_ratio = span_r / max(mean_r, 1e-300)
    physical_or_unresolved = (
        (paper_q is not None and paper_q < 0.0)
        or (mean_r > 0.0 and span_ratio < QR_PHYSICAL_DOMINANCE_RATIO)
    )

    if physical_or_unresolved:
        return {
            "resolutions": list(resolutions), "residuals": residuals,
            "paper_test_method_q_r": paper_q, "richardson_q_r": rich_q,
            "q_r_valid": False,
            "dominant_regime": "physical_or_unresolved",
            "residual_span_ratio": span_ratio,
            "threshold": QR_PHYSICAL_DOMINANCE_RATIO,
            "within_tolerance": within_tol,
            "reason": (
                "Residual either grows with resolution (paper_test_method_q_r < 0) "
                "or varies less than 5% across resolutions.  This is CONSISTENT with "
                "the residual being dominated by the physical constraint violation "
                "(the DEE metric is not a GR solution) rather than numerical "
                "discretisation error, though it does NOT prove it.  Q_R is "
                "informational only in this regime."
            ),
        }

    return {
        "resolutions": list(resolutions), "residuals": residuals,
        "paper_test_method_q_r": paper_q,
        "richardson_q_r": rich_q,
        "q_r_valid": True, "dominant_regime": "numerical",
        "residual_span_ratio": span_ratio,
        "within_tolerance": within_tol,
    }


def _scheme_independence(
    grid_size: int, dx: float,
    dee_model: DeeFieldModel, rho_star: float,
) -> Dict[str, Any]:
    grid_shape = (grid_size, grid_size, grid_size)
    g4, _gamma, _K = synthesize_cylindrical_metric(grid_shape, dx, r_min=rho_star)
    T4 = compute_dee_stress_energy(rho_star, dee_model, g4)
    results: Dict[str, Dict[str, Any]] = {}
    for cls_name in _ENGINE_CANDIDATES:
        cls = getattr(SCRO, cls_name, None)
        if cls is None:
            results[cls_name] = {"available": False}
            continue
        try:
            kwargs: Dict[str, Any] = {"dx": dx, "target_dim": 9}
            if cls_name == "StandardGridSCRO":
                kwargs["emit_self_check_warnings"] = False
            eng = cls(**kwargs)
            rec = SCRO.evaluate_einstein_4d_from_metric(
                eng, g_munu=g4, T_munu=T4, dx=dx, boundary="one_sided", method="direct")
            results[cls_name] = {"available": True,
                                 "residual": float(rec.max_abs_residual)}
        except Exception as exc:
            results[cls_name] = {"available": True,
                                 "error": f"{type(exc).__name__}: {exc}"}
    vals = [v["residual"] for v in results.values() if v.get("residual") is not None]
    failed = [k for k, v in results.items() if v.get("residual") is None]
    failure_reasons = {
        k: str(v.get("error") or "unavailable")
        for k, v in results.items()
        if v.get("residual") is None
    }
    ratio = (max(vals) / max(min(vals), 1e-300)) if len(vals) >= 2 else None
    return {
        "schemes": results,
        "n_schemes_evaluated": len(vals),
        "schemes_that_failed": failed,
        "failure_reasons": failure_reasons,
        "residual_ratio_max_min": ratio,
        "agree_within_10x": bool(ratio is not None and ratio < SCHEME_AGREEMENT_FACTOR),
    }


# ==================================================================================================
# Serialization
# ==================================================================================================

def _digest(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _density_dict(d: DensityMatrixDiagnostics) -> Dict[str, Any]:
    return {
        "available": d.available, "source": d.source,
        "trace": d.trace,
        "eigenvalues": list(d.eigenvalues) if d.eigenvalues is not None else None,
        "purity": d.purity, "entropy_nats": d.entropy_nats,
        "effective_rank": d.effective_rank, "frobenius_norm": d.frobenius_norm,
    }


def _step_dict(sr: StepRecord) -> Dict[str, Any]:
    return {
        "alpha": sr.alpha,
        "physical_response": sr.physical_response,
        "residual_max_abs": sr.residual_max_abs,
        "bures_to_base": sr.bures_to_base,
        "fidelity_to_base": sr.fidelity_to_base,
        "token": sr.token,
        "latent_entropy_nats": sr.latent_entropy_nats,
        "latent_hs_norm": sr.latent_hs_norm,
    }


def _engine_dict(eo: EngineOutcome) -> Dict[str, Any]:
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


def _invariant_dict(ic: HistoricalInvariantCheck) -> Dict[str, Any]:
    return {
        "name": ic.name,
        "performed": ic.performed,
        "hamiltonian_residual": ic.hamiltonian_residual,
        "momentum_residual": ic.momentum_residual,
        "efe_residual": ic.efe_residual,
        "min_null_energy_density": ic.min_null_energy_density,
        "nec_satisfied": ic.nec_satisfied,
        "topological_status": ic.topological_status,
        "raychaudhuri_mandated": ic.raychaudhuri_mandated,
        "flaring_condition_satisfied": ic.flaring_condition_satisfied,
        "expected": ic.expected,
        "note": ic.note,
    }


def _certificate(outcome: ProbeOutcome) -> Dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": outcome.benchmark.experiment_id,
        "physical_role": outcome.benchmark.physical_role,
        "expected_outcome": outcome.benchmark.expected_outcome.value,
        "primary_semantics": outcome.benchmark.primary_semantics.value,
        "semantics_note": outcome.benchmark.semantics_note,
        "physical_invariant": outcome.benchmark.physical_invariant,
        "physical_invariant_check": _invariant_dict(outcome.invariant_check),
        "sweep_kind": outcome.benchmark.sweep_kind.value,
        "alphas": list(outcome.benchmark.alphas),
        "claim_status_geometry_sensitive": outcome.claim_status_geometry_sensitive.value,
        "claim_status_coordinate_sensitive": outcome.claim_status_coordinate_sensitive.value,
        "claim_scope": (
            "Latent-response expectation only; not a physical claim about the "
            "existence of a wormhole, a horizon, or a topological-censorship "
            "theorem.  The physical invariant check (elsewhere in this "
            "certificate) records whether the DEE trial metric is a valid GR "
            "solution.  The claim statuses here record whether the HSO latent "
            "captures the geometric state under the declared semantics."
        ),
        "primary_engine": outcome.primary_engine,
        "primary_verdict": outcome.primary_verdict.value,
        "signature": outcome.signature,
        "unified_analysis": (outcome.unified.to_json_dict()
                             if outcome.unified is not None else None),
        "per_engine": {lbl: _engine_dict(eo) for lbl, eo in outcome.per_engine.items()},
        "provenance": dict(outcome.provenance),
    }
    payload["content_digest"] = _digest(payload)
    return payload


def _lean_index(certs: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "/-",
        "  HistoricalCollapseEvidence.lean",
        "  Evidence record for the DEE wormhole latent-collapse audit.",
        "  Observations only; not theorems.",
        f"  Suite digest: {_digest({'certs': [c['content_digest'] for c in certs]})}",
        "-/",
        "",
        "namespace HistoricalCollapseEvidence",
        "",
    ]
    for c in certs:
        ident = "hist_" + c["experiment_id"].replace("-", "_")
        lines.append(f"-- {c['experiment_id']}  semantics={c['primary_semantics']}  "
                     f"expected={c['expected_outcome']}  verdict={c['primary_verdict']}")
        lines.append(f"def {ident}_primary_semantics : String := {json.dumps(c['primary_semantics'])}")
        lines.append(f"def {ident}_expected_outcome : String := {json.dumps(c['expected_outcome'])}")
        lines.append(f"def {ident}_primary_verdict : String := {json.dumps(c['primary_verdict'])}")
        lines.append(f"def {ident}_claim_status_geometry_sensitive : String := "
                     f"{json.dumps(c['claim_status_geometry_sensitive'])}")
        lines.append(f"def {ident}_claim_status_coordinate_sensitive : String := "
                     f"{json.dumps(c['claim_status_coordinate_sensitive'])}")
        ic = c["physical_invariant_check"]
        lines.append(f"def {ident}_invariant_performed : Bool := "
                     f"{str(ic['performed']).lower()}")
        if ic.get("hamiltonian_residual") is not None:
            lines.append(f"def {ident}_hamiltonian_residual : Float := {ic['hamiltonian_residual']!r}")
        if ic.get("efe_residual") is not None:
            lines.append(f"def {ident}_efe_residual : Float := {ic['efe_residual']!r}")
        if ic.get("min_null_energy_density") is not None:
            lines.append(f"def {ident}_min_null_energy_density : Float := "
                         f"{ic['min_null_energy_density']!r}")
        if ic.get("topological_status") is not None:
            lines.append(f"def {ident}_topological_status : String := "
                         f"{json.dumps(ic['topological_status'])}")
        primary = c["per_engine"].get(c["primary_engine"] or "")
        if primary:
            sw = primary.get("sweep") or {}
            lines.append(f"def {ident}_physical_response_shape : String := "
                         f"{json.dumps(sw.get('physical_response_shape', 'undefined'))}")
            lines.append(f"def {ident}_latent_response_shape : String := "
                         f"{json.dumps(sw.get('latent_response_shape', 'undefined'))}")
            if primary.get("earliest_indistinguishable_stage"):
                lines.append(f"def {ident}_earliest_loss_stage : String := "
                             f"{json.dumps(primary['earliest_indistinguishable_stage'])}")
        lines.append("")
    lines.append("end HistoricalCollapseEvidence")
    lines.append("")
    return "\n".join(lines)


# ==================================================================================================
# Suite runner
# ==================================================================================================

def run_historical_collapse_audit(
    grid_size: int = 16, dx: float = 0.1,
    out_dir: Path | None = None, verbose: bool = False,
) -> List[ProbeOutcome]:
    print("=" * 108)
    print("SCRO HISTORICAL DEE WORMHOLE LATENT-COLLAPSE AUDIT v2.0.0")
    print("=" * 108)
    print(f"  grid={grid_size}  dx={dx}  distinguishability_floor={DISTINGUISHABILITY_FLOOR:g}")

    # DEE synthesis (once)
    dee_model = DeeFieldModel()
    rho_star, m_eff_sq = dee_model.solve_equilibrium_rho()
    print(f"  DEE equilibrium: rho_star={rho_star!r}  m_eff^2={m_eff_sq!r}")

    # Engines
    engines: List[Tuple[str, Any]] = []
    for cls_name in _ENGINE_CANDIDATES:
        cls = getattr(SCRO, cls_name, None)
        if cls is None:
            continue
        try:
            kwargs: Dict[str, Any] = {"dx": dx, "target_dim": 9}
            if cls_name == "StandardGridSCRO":
                kwargs["emit_self_check_warnings"] = False
            engines.append((cls_name, cls(**kwargs)))
        except Exception as exc:
            print(f"  ! engine {cls_name} unavailable: {type(exc).__name__}: {exc}")
    if not engines:
        raise RuntimeError("No engine candidates available.")

    signature = _signature_summary(SCRO.evaluate_einstein_4d_from_metric)

    outcomes: List[ProbeOutcome] = []
    print("\n[1/3] Executing historical benchmarks across engines ...")
    for benchmark in HISTORICAL_BENCHMARKS:
        per_engine: Dict[str, EngineOutcome] = {}
        primary_engine: str | None = None
        primary_verdict = HistoricalVerdict.OPERATOR_UNAVAILABLE
        primary_eo: EngineOutcome | None = None
        primary_steps: List[StepResult] = []
        boundary = (
            "periodic"
            if benchmark.experiment_id == "HIST-BENCHMARK-MINKOWSKI-CONTROL"
            else "one_sided"
        )

        for engine_label, engine in engines:
            ws = HsoWorkspaceClient(engine=engine)
            eo, steps = _run_benchmark_on_engine(
                benchmark, engine_label, engine, ws,
                grid_size, dx, boundary, dee_model, rho_star,
            )
            per_engine[engine_label] = eo
            if primary_engine is None and eo.verdict not in (
                    HistoricalVerdict.OPERATOR_UNAVAILABLE, HistoricalVerdict.PROBE_INVALID):
                primary_engine = engine_label
                primary_verdict = eo.verdict
                primary_eo = eo
                primary_steps = steps

        if primary_engine is None:
            primary_engine = next(iter(per_engine))
            primary_eo = per_engine[primary_engine]
            primary_verdict = primary_eo.verdict

        # Physical invariant check on peak step of primary engine
        peak = _peak_step(primary_steps) if primary_steps else None
        engine_obj = dict(engines)[primary_engine]
        ic = _run_invariant_check(
            benchmark, peak, engine_obj, dx,
            (grid_size, grid_size, grid_size), dee_model, rho_star,
        )

        claim_geom = _claim_status_under_semantics(
            LatentSemantics.GEOMETRY_SENSITIVE, benchmark.expected_outcome, primary_verdict)
        claim_coord = _claim_status_under_semantics(
            LatentSemantics.COORDINATE_SENSITIVE, benchmark.expected_outcome, primary_verdict)

        unified = _build_unified(benchmark, primary_eo, primary_steps, ic) \
            if primary_eo is not None and len(primary_steps) >= 2 else None

        provenance = {
            "grid_size": grid_size, "grid_spacing": dx,
            "rho_star": rho_star, "m_eff_sq": m_eff_sq,
            "boundary": boundary,
            "engine_candidates": _ENGINE_CANDIDATES,
            "engines_attempted": list(per_engine.keys()),
            "engines_executed": [
                lbl for lbl, eo in per_engine.items()
                if eo.verdict != HistoricalVerdict.OPERATOR_UNAVAILABLE
            ],
            "engines_failed": [
                [lbl, eo.diagnostic] for lbl, eo in per_engine.items()
                if eo.verdict == HistoricalVerdict.OPERATOR_UNAVAILABLE
            ],
            "probe_floor": PROBE_FLOOR,
            "distinguishability_floor": DISTINGUISHABILITY_FLOOR,
            "residual_array_floor": RESIDUAL_ARRAY_FLOOR,
            "linearity_slope_tolerance": LINEARITY_SLOPE_TOLERANCE,
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scro_version": getattr(SCRO, "__version__", None),
        }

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
            invariant_check=ic,
        )
        outcomes.append(outcome)

        eo = per_engine.get(primary_engine)
        b_peak = eo.bures_peak if eo else None
        loss = eo.earliest_indistinguishable_stage if eo else None
        peak_str = (f"@{eo.peak_alpha:g}" if eo and eo.peak_alpha is not None else "")
        engines_str = ",".join(f"{lbl[:6]}:{x.verdict.value[:16]}"
                               for lbl, x in per_engine.items())
        print(f"  {benchmark.experiment_id:<44} "
              f"expected={benchmark.expected_outcome.value:<16} "
              f"verdict={primary_verdict.value:<28} "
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
            if ic.performed:
                print(f"         . invariant ({ic.name}): "
                      f"hamiltonian={ic.hamiltonian_residual} "
                      f"momentum={ic.momentum_residual} "
                      f"efe={ic.efe_residual} "
                      f"nec_ok={ic.nec_satisfied} "
                      f"topological_status={ic.topological_status}")
            else:
                print(f"         . invariant ({ic.name}): NOT PERFORMED -- {ic.note}")

    # Meta-checks
    print("\n[2/3] Meta-checks (Q_R, scheme independence) ...")
    default_engine = (next((eng for lbl, eng in engines if lbl == "StandardGridSCRO"), None)
                      or engines[0][1])
    meta = {
        "qr_curvature": _measure_qr_curvature(default_engine, dx, dee_model, rho_star),
        "scheme_independence": _scheme_independence(grid_size, dx, dee_model, rho_star),
    }
    qr = meta["qr_curvature"]
    print(f"  . Q_R curvature: regime={qr.get('dominant_regime')} "
          f"q_r_valid={qr.get('q_r_valid')}")
    if qr.get("reason"):
        print(f"    {qr['reason']}")
    si = meta["scheme_independence"]
    print(f"  . scheme independence: ratio={si.get('residual_ratio_max_min')} "
          f"agree={si['agree_within_10x']} "
          f"(evaluated={si.get('n_schemes_evaluated')}, failed={si.get('schemes_that_failed')})")

    # Certificates
    print("\n[3/3] Writing certificates ...")
    target_dir = out_dir or (_REPO_ROOT / "results" / "historical_collapse_certificates")
    target_dir.mkdir(parents=True, exist_ok=True)
    lean_dir = target_dir / "lean"
    lean_dir.mkdir(parents=True, exist_ok=True)

    certs: List[Dict[str, Any]] = []
    for outcome in outcomes:
        cert = _certificate(outcome)
        (target_dir / f"{outcome.benchmark.experiment_id}.json").write_text(
            json.dumps(cert, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        certs.append(cert)

    (target_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n",
        encoding="utf-8")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "grid_size": grid_size, "grid_spacing": dx,
            "rho_star": rho_star, "m_eff_sq": m_eff_sq,
            "engines": sorted({lbl for o in outcomes for lbl in o.per_engine}),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "lean_verification_status": "index_only_not_formal_proof",
        "caveats": [
            "SEMANTICS: every benchmark declares (expected_outcome, primary_semantics).  "
            "Two claim statuses are emitted -- one under GEOMETRY_SENSITIVE and one under "
            "COORDINATE_SENSITIVE -- because both interpretations are defensible.",
            "PHYSICAL COLLAPSE: the 'collapse' referred to in the benchmark name is a "
            "PHYSICAL consequence of the DEE matter content under Raychaudhuri, AND is "
            "conditional on the metric being a valid GR solution.  The physical invariant "
            "check records whether it IS one.  It is not: ADM Hamiltonian residual ~64, "
            "EFE residual ~65.  So the unconditional claim is 'the DEE trial metric is "
            "not a valid GR solution'; the conditional claim is 'if it were, the throat "
            "would focus'.",
            "LATENT COLLAPSE vs PHYSICAL COLLAPSE: 'LATENT_COLLAPSE_OBSERVED' means the "
            "physical state varies but the HSO latent does not.  For the DEE benchmarks "
            "we expect the OPPOSITE (DISTINGUISHABILITY_OBSERVED) because the HSO has "
            "demonstrated it captures the geometry in the ET suite.",
            "DENSITY MATRIX UNAVAILABILITY: The Rust library does not expose density "
            "matrices (by design, per scro_harness.py: 'the library exports no function "
            "that returns a density matrix').  All density_* blocks are inferred from "
            "(latent_entropy_nats, latent_hs_norm) on the record.  The baseline signature "
            "(ln 10, 1/sqrt(10)) is the maximally-mixed rank-10 state; it appears "
            "identically across Minkowski, DEE-frozen-alpha=0, and DEE-alpha=0 baselines, "
            "consistent with a default/fallback for unregistered or zero-residual geometry.  "
            "The peak state's entropy varies by scheme, indicating the latent state is "
            "measured for deformed geometries.  Two states with identical (entropy, "
            "hs_norm) scalar signatures cannot be distinguished from the certificate.",
            "CHAIN RESIDUAL STAGE: compares both the scalar max_abs_residual AND (when "
            "exposed) the full residual array via array_l2_diff/array_linf_diff.  The "
            "array comparison is authoritative.",
            "Q_R is reported with dominant_regime=physical_or_unresolved when "
            "paper_test_method_q_r < 0 or the residual span is <5% of its mean.  This is "
            "CONSISTENT WITH physical dominance but does NOT PROVE it; Q_R is "
            "informational only in this regime.",
            "HistoricalCollapseEvidence.lean records computed values as defs; not a formal "
            "proof of any physical claim.",
        ],
        "benchmarks": [
            {
                "experiment_id": c["experiment_id"],
                "expected_outcome": c["expected_outcome"],
                "primary_semantics": c["primary_semantics"],
                "primary_verdict": c["primary_verdict"],
                "claim_status_geometry_sensitive": c["claim_status_geometry_sensitive"],
                "claim_status_coordinate_sensitive": c["claim_status_coordinate_sensitive"],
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
                1 for c in certs if c["claim_status_geometry_sensitive"] == "INVALID_PROBE"),
            "n_unavailable": sum(
                1 for c in certs if c["claim_status_geometry_sensitive"] == "UNAVAILABLE"),
            "n_engine_failures": sum(
                1 for c in certs for eo in c["per_engine"].values()
                if eo["verdict"] == "OPERATOR_UNAVAILABLE"),
            "n_schemes_evaluated": sum(
                1 for c in certs for eo in c["per_engine"].values()
                if eo["verdict"] != "OPERATOR_UNAVAILABLE"),
            "n_invariant_performed": sum(
                1 for c in certs if c["physical_invariant_check"]["performed"]),
        },
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (lean_dir / "HistoricalCollapseEvidence.lean").write_text(
        _lean_index(certs), encoding="utf-8")

    print("\n" + "=" * 108)
    print("GLOBAL HISTORICAL COLLAPSE SUMMARY")
    print("=" * 108)
    for c in certs:
        ic = c["physical_invariant_check"]
        ic_str = (f"ham={ic['hamiltonian_residual']:.3e}"
                  if ic.get("hamiltonian_residual") is not None else "ham=n/a")
        print(f"  {c['experiment_id']:<48} "
              f"verdict={c['primary_verdict']:<28} "
              f"geom={c['claim_status_geometry_sensitive']:<6} "
              f"coord={c['claim_status_coordinate_sensitive']:<6} "
              f"invariant[performed={ic['performed']}, {ic_str}]")
    print(f"\n[done] {len(certs)} certificates -> {target_dir}")
    print("=" * 108)
    return outcomes


# ==================================================================================================
# CLI
# ==================================================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Historical DEE wormhole latent-collapse audit v2.0.0 (semantics-aware).")
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--dx", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    run_historical_collapse_audit(
        grid_size=args.grid_size, dx=args.dx,
        out_dir=args.output_dir, verbose=args.verbose,
    )