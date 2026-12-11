#!/usr/bin/env python3
"""
analyze_et_latent_collapse.py -- v1.9.0
========================================

Einstein Toolkit ADMBase latent-collapse audit.

v1.9.0 changes (from v1.8.0, per external technical review):

  * SEMANTICS-AWARE CLASSIFICATION.  Every benchmark declares
        LatentSemantics:   COORDINATE_SENSITIVE | GEOMETRY_SENSITIVE
        ExpectedOutcome:   ZERO_VARIANCE | DISTINGUISHABILITY | INVARIANCE
    and the PASS/FAIL verdict is computed under EACH semantics.  Both
    statuses are emitted in every certificate.  The paper's framing of the
    HSO as a physical representation motivates GEOMETRY_SENSITIVE as the
    primary interpretation, but the alternative is reported so the reader
    can judge.

  * GAUGE-WAVE REINTERPRETED.  The Apples-with-Apples travelling wave is a
    coordinate transformation of flat spacetime; its 4D Riemann tensor is
    identically zero.  Under GEOMETRY_SENSITIVE, latent invariance under
    pure gauge is the CORRECT outcome.  v1.8.0 reported this as FAIL, which
    silently presumed a coordinate-sensitive representation.  v1.9.0
    reports:
        geometry_sensitive    -> PASS  (invariance observed)
        coordinate_sensitive  -> FAIL  (sensitivity absent)
    and the certificate's ``claim_status_under_semantics`` block names both.

  * FULL RESIDUAL-FIELD COMPARISON.  The chain's ``residual`` stage now
    compares the complete residual array (``array_l2_diff``,
    ``array_linf_diff``) when exposed, in addition to scalar maxima.  Two
    residual fields with equal ``max_abs_residual`` may differ pointwise;
    the previous scalar-only comparison therefore reported false-negative
    "indistinguishable" at the residual stage.  For the gauge wave this
    corrects the loss stage from ``residual`` to ``latent_structure``.

  * PHYSICAL INVARIANT CHECK (STUBBED).  Every certificate carries a
    ``physical_invariant_check`` block.  In v1.9.0 the 4D Kretschmann
    scalar is NOT computed; the block records ``performed=false`` with a
    note explaining that the semantic framing above is the interim
    substitute.  A rigorous Riemann-flatness check is scheduled.

  * Q_R CAVEAT SOFTENED.  ``dominant_regime`` is now
    ``"physical_or_unresolved"``; the accompanying note explains that the
    observation (residual span < 5% across resolutions) is CONSISTENT with
    physical dominance but does NOT prove it.  Q_R is informational only.

  * RESPONSE-SHAPE EDGE CASES.  ``_shape_of`` and ``_latent_shape_of`` now
    handle all-NaN, mixed-NaN, single-point, and near-zero-span sweeps
    explicitly.  Monotonicity tolerance for latent shapes widened to
    1e-4 * max to avoid false NON_MONOTONIC under small numerical jitter.

  * LEAN INDEX extends with ``latent_semantics``, ``expected_outcome``,
    ``claim_status_geometry_sensitive``, ``claim_status_coordinate_sensitive``.

Unchanged from v1.8.0: peak-physical-response chain anchoring, per-step
records, dense diagnostics, multi-engine sweep, fail-closed PROBE_INVALID,
Q_R applicability guard, scheme-independence check, provenance, evidence-
index Lean file with ``def : String`` records (not theorems).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import re
import sys
from dataclasses import dataclass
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
from scro_validation.test_einstein_toolkit_crossvalidation import (
    ADMSlice,
    flat_slice,
    static_diagonal_metric_slice,
    travelling_gauge_wave_slice,
    schwarzschild_isotropic_slice,
)
from scro_latent_interface import (
    HsoToken,
    HsoWorkspaceClient,
    TopologicalCensorshipReport,
    BackendLatentTrajectory,
    SpectralVerdict,
    CouplingVerdict,
    HsoUnifiedAnalysis,
)


# ==================================================================================================
# Constants
# ==================================================================================================

SCHEMA_VERSION = "1.9.0"

PROBE_FLOOR                = 1e-10
RESIDUAL_ARRAY_FLOOR       = 1e-8
DISTINGUISHABILITY_FLOOR   = 1e-8
LINEARITY_SLOPE_TOLERANCE  = 0.20
QR_TOLERANCE               = 0.30
NOISE_FLOOR_QR             = 1e-10
SCHEME_AGREEMENT_FACTOR    = 10.0
QR_PHYSICAL_DOMINANCE_RATIO = 0.05
SHAPE_MONOTONE_TOL_PHYS    = 1e-6
SHAPE_MONOTONE_TOL_LATENT  = 1e-4

_ENGINE_CANDIDATES: Tuple[str, ...] = (
    "StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO",
)


# ==================================================================================================
# Enumerations
# ==================================================================================================

class LatentSemantics(str, Enum):
    """What does the HSO latent encoding claim to preserve?"""
    COORDINATE_SENSITIVE = "coordinate_sensitive"
    GEOMETRY_SENSITIVE   = "geometry_sensitive"


class ExpectedOutcome(str, Enum):
    """What should the HSO do, given the physics of the test?"""
    ZERO_VARIANCE      = "zero_variance"
    DISTINGUISHABILITY = "distinguishability"
    INVARIANCE         = "invariance"


class EtProbeVerdict(str, Enum):
    ZERO_VARIANCE_OBSERVED      = "ZERO_VARIANCE_OBSERVED"
    DISTINGUISHABILITY_OBSERVED = "DISTINGUISHABILITY_OBSERVED"
    LATENT_COLLAPSE_OBSERVED    = "LATENT_COLLAPSE_OBSERVED"  # physical varies, latent doesn't
    PROBE_INVALID               = "PROBE_INVALID"
    SCHEMA_MISMATCH             = "SCHEMA_MISMATCH"
    OPERATOR_UNAVAILABLE        = "OPERATOR_UNAVAILABLE"


class EtClaimStatus(str, Enum):
    PASS          = "PASS"
    FAIL          = "FAIL"
    INVALID_PROBE = "INVALID_PROBE"
    UNAVAILABLE   = "UNAVAILABLE"


class SweepKind(str, Enum):
    SINGLE    = "single"
    TIME      = "time"
    AMPLITUDE = "amplitude"
    MASS      = "mass"


class ResponseShape(str, Enum):
    MONOTONE_INCREASING = "monotone_increasing"
    MONOTONE_DECREASING = "monotone_decreasing"
    NON_MONOTONIC       = "non_monotonic"
    CONSTANT            = "constant"
    SATURATED           = "saturated"
    COLLAPSED           = "collapsed"
    UNDEFINED           = "undefined"


_SWEEP_UNIT: Dict[SweepKind, str] = {
    SweepKind.SINGLE:    "step",
    SweepKind.TIME:      "time slice",
    SweepKind.AMPLITUDE: "amplitude",
    SweepKind.MASS:      "mass",
}


# ==================================================================================================
# Density diagnostics
# ==================================================================================================

@dataclass(frozen=True)
class DensityMatrixDiagnostics:
    available: bool
    source: str
    trace: float | None = None
    hermiticity_error: float | None = None
    min_eigenvalue: float | None = None
    eigenvalues: Tuple[float, ...] | None = None
    purity: float | None = None
    entropy_nats: float | None = None
    effective_rank: float | None = None
    algebraic_rank: int | None = None
    frobenius_norm: float | None = None
    inferred_structure: Mapping[str, Any] | None = None


def _diagnose_density(rho: np.ndarray, source: str) -> DensityMatrixDiagnostics:
    rho = np.asarray(rho, dtype=np.complex128)
    try:
        trace = float(np.real(np.trace(rho)))
        herm_err = float(np.linalg.norm(rho - rho.conj().T))
        eigs = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    except np.linalg.LinAlgError:
        return DensityMatrixDiagnostics(available=False, source=source)
    eigs_sorted = tuple(float(e) for e in np.sort(eigs)[::-1])
    min_eig = float(np.min(eigs))
    pos = np.maximum(eigs, 0.0)
    s = float(np.sum(pos))
    if s > 0:
        p = pos / s
        nz = p[p > 1e-15]
        entropy = float(-np.sum(nz * np.log(nz))) if nz.size else 0.0
        purity = float(np.sum(p ** 2))
    else:
        entropy, purity = 0.0, 0.0
    mx = float(np.max(np.abs(eigs))) if eigs.size else 0.0
    alg_rank = int(np.sum(np.abs(eigs) > 1e-8 * (mx + 1e-15)))
    return DensityMatrixDiagnostics(
        available=True, source=source, trace=trace, hermiticity_error=herm_err,
        min_eigenvalue=min_eig, eigenvalues=eigs_sorted, purity=purity,
        entropy_nats=entropy, effective_rank=float(math.exp(entropy)),
        algebraic_rank=alg_rank, frobenius_norm=float(np.linalg.norm(rho)),
    )


def _infer_structure(entropy: float | None, hs_norm: float | None) -> Mapping[str, Any] | None:
    if entropy is None or hs_norm is None:
        return None
    if abs(entropy) < 1e-6 and abs(hs_norm - 1.0) < 1e-6:
        return {"kind": "pure_state", "rank": 1}
    for r in range(2, 11):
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
        if "eigenvalues" in md:
            try:
                eigs = np.sort(np.asarray(md["eigenvalues"], dtype=float))[::-1]
                return _diagnose_density(np.diag(eigs), source="metadata.eigenvalues")
            except Exception:
                pass

    ent = getattr(snap, "latent_entropy_nats", None)
    hs = getattr(snap, "latent_hs_norm", None)
    ent_f = float(ent) if (ent is not None and math.isfinite(ent)) else None
    hs_f = float(hs) if (hs is not None and math.isfinite(hs)) else None
    inferred = _infer_structure(ent_f, hs_f)
    return DensityMatrixDiagnostics(
        available=False, source="scalar_inference",
        entropy_nats=ent_f,
        effective_rank=(float(math.exp(ent_f)) if ent_f is not None else None),
        frobenius_norm=hs_f,
        algebraic_rank=(1 if (ent_f is not None and abs(ent_f) < 1e-6) else None),
        inferred_structure=inferred,
    )


def _structures_differ(sa: Mapping[str, Any] | None,
                       sb: Mapping[str, Any] | None) -> bool | None:
    if sa is None or sb is None:
        return None
    ka, kb = sa.get("kind"), sb.get("kind")
    if ka != kb:
        return True
    if ka == "pure_state":
        return False
    if ka == "maximally_mixed":
        return sa.get("rank") != sb.get("rank")
    ea, eb = sa.get("effective_rank"), sb.get("effective_rank")
    if ea is not None and eb is not None:
        return abs(ea - eb) > 0.1
    return None


def _compare_densities(a: DensityMatrixDiagnostics,
                       b: DensityMatrixDiagnostics) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if a.available and b.available and a.eigenvalues and b.eigenvalues:
        n = min(len(a.eigenvalues), len(b.eigenvalues))
        ea = np.asarray(a.eigenvalues[:n])
        eb = np.asarray(b.eigenvalues[:n])
        out["eigenvalue_l2_diff"] = float(np.linalg.norm(ea - eb))
        if a.trace is not None and b.trace is not None:
            out["trace_diff"] = abs(a.trace - b.trace)
        if a.purity is not None and b.purity is not None:
            out["purity_diff"] = abs(a.purity - b.purity)
        if a.entropy_nats is not None and b.entropy_nats is not None:
            out["entropy_diff"] = abs(a.entropy_nats - b.entropy_nats)
    sdiff = _structures_differ(a.inferred_structure, b.inferred_structure)
    if sdiff is not None:
        out["inferred_structure_differs"] = sdiff
    return out


# ==================================================================================================
# Chain instrumentation (with full residual-array comparison)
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

    # 1. physical input
    if g4_a.shape == g4_b.shape:
        l2 = float(np.linalg.norm(g4_a - g4_b))
        stages.append(ChainStage("physical_input", l2 > PROBE_FLOOR, {
            "g4_l2_diff": l2,
            "g4_a_digest": hashlib.sha256(np.ascontiguousarray(g4_a).tobytes()).hexdigest()[:16],
            "g4_b_digest": hashlib.sha256(np.ascontiguousarray(g4_b).tobytes()).hexdigest()[:16],
        }))
    else:
        stages.append(ChainStage("physical_input", True, {
            "shape_mismatch": True,
            "shape_a": list(g4_a.shape), "shape_b": list(g4_b.shape),
        }))

    # 2. residual (scalar AND full-array)
    scalar_diff = abs(resid_a - resid_b)
    array_metrics: Dict[str, Any] = {"array_exposed": False}
    array_differs: bool | None = None
    if resid_arr_a is not None and resid_arr_b is not None \
            and resid_arr_a.shape == resid_arr_b.shape:
        diff = resid_arr_a - resid_arr_b
        arr_l2 = float(np.linalg.norm(diff))
        arr_linf = float(np.max(np.abs(diff)))
        array_metrics = {
            "array_exposed": True,
            "array_l2_diff": arr_l2,
            "array_linf_diff": arr_linf,
            "array_floor": RESIDUAL_ARRAY_FLOOR,
        }
        array_differs = arr_l2 > RESIDUAL_ARRAY_FLOOR
    residual_differs = (scalar_diff > PROBE_FLOOR) or bool(array_differs)
    stages.append(ChainStage("residual", residual_differs, {
        "max_abs_a": resid_a, "max_abs_b": resid_b, "max_abs_diff": scalar_diff,
        "floor": PROBE_FLOOR, **array_metrics,
    }))

    # 3. latent structure
    ent_a = float(getattr(snap_a, "latent_entropy_nats", float("nan")))
    ent_b = float(getattr(snap_b, "latent_entropy_nats", float("nan")))
    hs_a = float(getattr(snap_a, "latent_hs_norm", float("nan")))
    hs_b = float(getattr(snap_b, "latent_hs_norm", float("nan")))
    if all(math.isfinite(v) for v in (ent_a, ent_b, hs_a, hs_b)):
        ed, hd = abs(ent_a - ent_b), abs(hs_a - hs_b)
        stages.append(ChainStage("latent_structure",
                                 (ed > PROBE_FLOOR) or (hd > PROBE_FLOOR), {
            "entropy_diff": ed, "hs_norm_diff": hd,
            "entropy_a": ent_a, "entropy_b": ent_b,
            "hs_norm_a": hs_a, "hs_norm_b": hs_b,
        }))
    else:
        stages.append(ChainStage("latent_structure", None, {"note": "scalars not exposed"}))

    # 4. token registration
    tok_a = str(getattr(snap_a, "token", ""))
    tok_b = str(getattr(snap_b, "token", ""))
    stages.append(ChainStage("token_registration", tok_a != tok_b,
                             {"token_a": tok_a, "token_b": tok_b}))

    # 5. density matrix
    dens_diff: bool | None = None
    if dens_a.available and dens_b.available:
        dens_diff = dens_cmp.get("eigenvalue_l2_diff", 0.0) > PROBE_FLOOR
    elif dens_cmp.get("inferred_structure_differs") is not None:
        dens_diff = bool(dens_cmp["inferred_structure_differs"])
    stages.append(ChainStage("density_matrix", dens_diff, dict(dens_cmp)))

    # 6. bures
    stages.append(ChainStage("bures",
                             None if bures is None else (bures > DISTINGUISHABILITY_FLOOR),
                             {"bures_distance": bures,
                              "floor": DISTINGUISHABILITY_FLOOR}))

    earliest: str | None = None
    for st in stages:
        if st.differs is False:
            earliest = st.name
            break
        if st.differs is None and st.name == "density_matrix" \
                and st.metric.get("inferred_structure_differs") is False:
            earliest = st.name
            break
    return tuple(stages), earliest


# ==================================================================================================
# Benchmarks (with declared semantics)
# ==================================================================================================

@dataclass(frozen=True)
class EtBenchmark:
    experiment_id: str
    scro_name: str
    physical_role: str
    expected_outcome: ExpectedOutcome
    primary_semantics: LatentSemantics
    sweep_kind: SweepKind
    benchmark_op_id: str
    physical_invariant: str | None = None
    semantics_note: str | None = None


ET_BENCHMARKS: Tuple[EtBenchmark, ...] = (
    EtBenchmark(
        "ET-BENCHMARK-MINKOWSKI-CONTROL",
        "evaluate_einstein_4d_from_metric",
        "Minkowski vacuum control",
        ExpectedOutcome.ZERO_VARIANCE,
        LatentSemantics.GEOMETRY_SENSITIVE,
        SweepKind.SINGLE, "OP_03",
        physical_invariant="riemann_flat",
        semantics_note=(
            "Single-point control.  Both semantics agree zero variance is "
            "the correct outcome (there is no deformation to distinguish)."
        ),
    ),
    EtBenchmark(
        "ET-BENCHMARK-GAUGE-WAVE-INVARIANCE",
        "evaluate_einstein_4d_from_metric",
        "Travelling Apples-with-Apples gauge wave",
        ExpectedOutcome.INVARIANCE,
        LatentSemantics.GEOMETRY_SENSITIVE,  # representation should be gauge-invariant
        SweepKind.TIME, "OP_03",
        physical_invariant="riemann_flat",
        semantics_note=(
            "The Apples-with-Apples gauge wave is a coordinate transformation "
            "of flat spacetime (4D Riemann identically zero).  Under a "
            "GEOMETRY-SENSITIVE encoding, latent invariance is the CORRECT "
            "outcome; under COORDINATE-SENSITIVE, latent variation is required.  "
            "The certificate reports both claim statuses."
        ),
    ),
    EtBenchmark(
        "ET-BENCHMARK-CURVED-SPATIAL-SWEEP",
        "evaluate_einstein_4d_from_metric",
        "Static diagonal spatial curvature amplitude sweep",
        ExpectedOutcome.DISTINGUISHABILITY,
        LatentSemantics.GEOMETRY_SENSITIVE,
        SweepKind.AMPLITUDE, "OP_03",
        physical_invariant="spatial_ricci_nonzero",
        semantics_note=(
            "A static spatial curvature deformation produces nonzero 4D "
            "curvature.  Both semantics agree the latent should distinguish."
        ),
    ),
    EtBenchmark(
        "ET-BENCHMARK-SCHWARZSCHILD-EXTERIOR",
        "evaluate_einstein_4d_from_metric",
        "Isotropic Schwarzschild exterior ADM mass sweep",
        ExpectedOutcome.DISTINGUISHABILITY,
        LatentSemantics.GEOMETRY_SENSITIVE,
        SweepKind.MASS, "OP_03",
        physical_invariant="riemann_nonzero",
        semantics_note=(
            "Mass increases 4D Kretschmann curvature.  Both semantics agree "
            "the latent should distinguish."
        ),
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
    density_effective_rank: float | None
    density_inferred_kind: str | None
    residual_array_exposed: bool


@dataclass(frozen=True)
class StepResult:
    alpha: float
    g4: np.ndarray
    rec_max_abs: float
    residual_array: np.ndarray | None
    snap: Any
    token: str
    density: DensityMatrixDiagnostics
    bures_to_base: float | None
    fidelity_to_base: float | None
    physical_response: float

    def to_record(self) -> StepRecord:
        infer = self.density.inferred_structure or {}
        return StepRecord(
            alpha=self.alpha,
            physical_response=self.physical_response,
            residual_max_abs=self.rec_max_abs,
            bures_to_base=self.bures_to_base,
            fidelity_to_base=self.fidelity_to_base,
            token=self.token,
            latent_entropy_nats=getattr(self.snap, "latent_entropy_nats", None),
            latent_hs_norm=getattr(self.snap, "latent_hs_norm", None),
            density_available=self.density.available,
            density_source=self.density.source,
            density_effective_rank=self.density.effective_rank,
            density_inferred_kind=infer.get("kind"),
            residual_array_exposed=(self.residual_array is not None),
        )


# ==================================================================================================
# Shape detection (v1.9.0: hardened)
# ==================================================================================================

def _shape_of(values: Sequence[float], tol_rel: float = SHAPE_MONOTONE_TOL_PHYS) -> ResponseShape:
    """
    Robust shape classification.  Handles empty, single-point, all-NaN,
    mixed-NaN, and pure-constant sequences.  ``tol_rel`` is a *relative*
    monotonicity tolerance (absolute tolerance = tol_rel * max |v|).
    """
    try:
        arr = np.asarray(list(values), dtype=float)
    except (TypeError, ValueError):
        return ResponseShape.UNDEFINED
    if arr.size == 0:
        return ResponseShape.UNDEFINED
    if not np.all(np.isfinite(arr)):
        # Drop NaNs; if <2 finite remain, UNDEFINED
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
    b_of_phys = b_vals[nonzero_phys]
    if np.all(b_of_phys <= DISTINGUISHABILITY_FLOOR):
        return ResponseShape.COLLAPSED
    b_max = float(np.max(np.abs(b_vals))) or 1.0
    b_span = float(np.max(b_vals) - np.min(b_vals))
    p_span = float(np.max(p_vals) - np.min(p_vals))
    # Saturation only when latent is nonzero everywhere it can be and span is tiny
    if b_max > DISTINGUISHABILITY_FLOOR \
            and b_span / b_max < 0.05 \
            and p_span > PROBE_FLOOR:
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
    collapse_at_all_amplitudes: bool | None
    threshold_alpha: float | None
    peak_alpha: float | None
    peak_physical_response: float | None
    peak_bures: float | None
    n_physically_distinct_steps: int
    n_latently_distinct_steps: int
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


def _analyse_sweep(steps: Sequence[StepResult], kind: SweepKind) -> SweepAnalysis:
    unit = _SWEEP_UNIT[kind]

    if kind == SweepKind.SINGLE or len(steps) < 2:
        peak = steps[-1] if steps else None
        return SweepAnalysis(
            None, None, None, None,
            ResponseShape.CONSTANT, ResponseShape.UNDEFINED,
            None, None,
            (peak.alpha if peak else None),
            (peak.physical_response if peak else None),
            (peak.bures_to_base if peak else None),
            0, 0,
            "single-point benchmark; no sweep",
        )

    alphas = [s.alpha for s in steps]
    phys = [s.physical_response for s in steps]
    bures = [s.bures_to_base if s.bures_to_base is not None else 0.0 for s in steps]

    phys_shape = _shape_of(phys, tol_rel=SHAPE_MONOTONE_TOL_PHYS)
    lat_shape = _latent_shape_of([s.bures_to_base for s in steps], phys)

    peak_idx = int(np.argmax(phys))
    peak_step = steps[peak_idx]

    phys_slope = None
    lat_slope = None
    phys_lin = None
    lat_lin = None
    if kind in (SweepKind.AMPLITUDE, SweepKind.MASS) \
            and phys_shape == ResponseShape.MONOTONE_INCREASING:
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

    all_zero = (n_ld == 0) if nonzero_phys else None
    collapse_all = bool(all_zero) if nonzero_phys else None

    threshold: float | None = None
    if nonzero_phys and not all_zero:
        pos = [s.alpha for s in nonzero_phys
               if s.bures_to_base is not None
               and s.bures_to_base > DISTINGUISHABILITY_FLOOR]
        zer = [s.alpha for s in nonzero_phys
               if s.bures_to_base is not None
               and s.bures_to_base <= DISTINGUISHABILITY_FLOOR]
        if pos and zer:
            threshold = float(min(pos))

    diag: str | None = None
    if collapse_all:
        diag = f"latent collapse at every tested {unit}"
    elif threshold is not None:
        diag = f"threshold behaviour: collapse below alpha={threshold:g}, distinguishable above"
    elif lat_shape == ResponseShape.SATURATED:
        diag = "latent response saturated (bures span < 5% of max while physical varies)"
    elif lat_lin:
        diag = "latent response approximately linear in sweep variable"
    elif phys_shape == ResponseShape.NON_MONOTONIC and kind == SweepKind.TIME:
        diag = "physical response is periodic (expected for travelling gauge wave)"

    return SweepAnalysis(
        phys_slope, lat_slope, phys_lin, lat_lin,
        phys_shape, lat_shape,
        collapse_all, threshold,
        peak_step.alpha, peak_step.physical_response, peak_step.bures_to_base,
        n_pd, n_ld, diag,
    )


# ==================================================================================================
# Classification (observation-only) + claim status under each semantics
# ==================================================================================================

def _classify(benchmark: EtBenchmark, steps: Sequence[StepResult],
              sweep: SweepAnalysis) -> EtProbeVerdict:
    if not steps:
        return EtProbeVerdict.PROBE_INVALID
    if sweep.n_physically_distinct_steps == 0:
        # No physical variation constructed (single-point or all-identical)
        return EtProbeVerdict.ZERO_VARIANCE_OBSERVED
    if sweep.n_latently_distinct_steps == 0:
        return EtProbeVerdict.LATENT_COLLAPSE_OBSERVED
    return EtProbeVerdict.DISTINGUISHABILITY_OBSERVED


def _claim_status_under_semantics(
    semantics: LatentSemantics,
    expected: ExpectedOutcome,
    verdict: EtProbeVerdict,
) -> EtClaimStatus:
    if verdict in (EtProbeVerdict.PROBE_INVALID,
                   EtProbeVerdict.SCHEMA_MISMATCH,
                   EtProbeVerdict.OPERATOR_UNAVAILABLE):
        return (EtClaimStatus.INVALID_PROBE
                if verdict == EtProbeVerdict.PROBE_INVALID
                else EtClaimStatus.UNAVAILABLE)

    if expected == ExpectedOutcome.ZERO_VARIANCE:
        return (EtClaimStatus.PASS if verdict == EtProbeVerdict.ZERO_VARIANCE_OBSERVED
                else EtClaimStatus.FAIL)

    if expected == ExpectedOutcome.DISTINGUISHABILITY:
        return (EtClaimStatus.PASS if verdict == EtProbeVerdict.DISTINGUISHABILITY_OBSERVED
                else EtClaimStatus.FAIL)

    if expected == ExpectedOutcome.INVARIANCE:
        if semantics == LatentSemantics.GEOMETRY_SENSITIVE:
            return (EtClaimStatus.PASS if verdict == EtProbeVerdict.LATENT_COLLAPSE_OBSERVED
                    else EtClaimStatus.FAIL)
        else:  # COORDINATE_SENSITIVE
            return (EtClaimStatus.PASS if verdict == EtProbeVerdict.DISTINGUISHABILITY_OBSERVED
                    else EtClaimStatus.FAIL)

    return EtClaimStatus.UNAVAILABLE


def _claim_status_for(benchmark: EtBenchmark, verdict: EtProbeVerdict) -> EtClaimStatus:
    return _claim_status_under_semantics(
        benchmark.primary_semantics, benchmark.expected_outcome, verdict)


def _claim_status_alternative(benchmark: EtBenchmark, verdict: EtProbeVerdict) -> EtClaimStatus:
    alt = (LatentSemantics.COORDINATE_SENSITIVE
           if benchmark.primary_semantics == LatentSemantics.GEOMETRY_SENSITIVE
           else LatentSemantics.GEOMETRY_SENSITIVE)
    return _claim_status_under_semantics(alt, benchmark.expected_outcome, verdict)


# ==================================================================================================
# Physical invariant check (stub in v1.9.0)
# ==================================================================================================

@dataclass(frozen=True)
class PhysicalInvariantCheck:
    name: str
    performed: bool
    result: float | None
    expected: str
    note: str


def _physical_invariant_check(benchmark: EtBenchmark,
                              peak_step: StepResult | None) -> PhysicalInvariantCheck:
    name = benchmark.physical_invariant or "none"
    if peak_step is None:
        return PhysicalInvariantCheck(
            name=name, performed=False, result=None,
            expected="(benchmark has no peak step to evaluate)",
            note="Not performed: no peak step available.",
        )
    if benchmark.physical_invariant == "riemann_flat":
        expected = "Kretschmann K ~ 0 (pure gauge on flat space)"
    elif benchmark.physical_invariant == "riemann_nonzero":
        expected = "Kretschmann K > 0 (genuine curvature)"
    elif benchmark.physical_invariant == "spatial_ricci_nonzero":
        expected = "spatial Ricci R^(3) != 0 (curved spatial slices)"
    else:
        expected = "(no analytic expectation recorded)"

    return PhysicalInvariantCheck(
        name=name, performed=False, result=None, expected=expected,
        note=(
            "v1.9.0 does NOT compute the 4D Kretschmann scalar or the ADM "
            "constraints.  The reviewer's concern about the gauge-wave "
            "benchmark's physical invariance is addressed structurally via "
            "LatentSemantics / ExpectedOutcome: the benchmark declares its "
            "interpretation and the certificate reports both "
            "geometry-sensitive and coordinate-sensitive claim statuses.  A "
            "rigorous Riemann-flatness check on the peak step is scheduled "
            "for a future revision; the interface is reserved here."
        ),
    )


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
    chain: Tuple[ChainStage, ...]
    earliest_indistinguishable_stage: str | None
    density_baseline: DensityMatrixDiagnostics
    density_peak: DensityMatrixDiagnostics
    density_comparison: Mapping[str, Any]
    token_a: str | None
    token_b: str | None
    benchmark_op_id: str | None
    token_op_id: str | None
    benchmark_op_vs_token_op: str | None
    spectral_verdict: SpectralVerdict
    numerical_rank: int
    spectral_entropy: float | None
    relative_variance_energy: float
    sweep: SweepAnalysis
    step_records: Tuple[StepRecord, ...]
    diagnostic: str | None


@dataclass(frozen=True)
class ProbeOutcome:
    benchmark: EtBenchmark
    claim_status: EtClaimStatus
    claim_status_alternative: EtClaimStatus
    primary_verdict: EtProbeVerdict
    primary_engine: str | None
    per_engine: Mapping[str, EngineOutcome]
    unified: HsoUnifiedAnalysis | None
    signature: Mapping[str, Any] | None
    provenance: Mapping[str, Any]
    physical_invariant_check: PhysicalInvariantCheck


# ==================================================================================================
# Geometry generators and helpers
# ==================================================================================================

def _lift_adm_to_4d(sl: ADMSlice) -> np.ndarray:
    nx, ny, nz = sl.shape
    g4 = np.zeros((4, 4, nx, ny, nz), dtype=np.float64)
    beta_sq = 0.0
    if sl.beta is not None:
        beta_down = np.einsum("ij...,j...->i...", sl.gamma, sl.beta)
        beta_sq = np.einsum("i...,i...->...", sl.beta, beta_down)
    g4[0, 0] = -sl.alpha ** 2 + beta_sq
    if sl.beta is not None:
        beta_down = np.einsum("ij...,j...->i...", sl.gamma, sl.beta)
        for i in range(3):
            g4[0, i + 1] = beta_down[i]
            g4[i + 1, 0] = beta_down[i]
    g4[1:4, 1:4] = sl.gamma
    return g4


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
    accepted, required = [], []
    for p in sig.parameters.values():
        if p.name in ("engine", "self", "cls", "eng", "icro", "harness"):
            continue
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            accepted.append(p.name)
            if p.default is p.empty:
                required.append(p.name)
    return {"available": True, "accepted_params": accepted,
            "required_params": sorted(required)}


def _token_op_number(token_str: str) -> int | None:
    m = re.match(r"HSO_OP(\d+)_", token_str)
    return int(m.group(1)) if m else None


def _geometries_for(benchmark: EtBenchmark, grid_size: int) -> List[Tuple[float, np.ndarray]]:
    if benchmark.sweep_kind == SweepKind.SINGLE:
        return [(0.0, _lift_adm_to_4d(flat_slice(grid_size)))]
    if benchmark.experiment_id == "ET-BENCHMARK-GAUGE-WAVE-INVARIANCE":
        return [(t, _lift_adm_to_4d(travelling_gauge_wave_slice(grid_size, t=t, amplitude=0.1)))
                for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    if benchmark.experiment_id == "ET-BENCHMARK-CURVED-SPATIAL-SWEEP":
        return [(a, _lift_adm_to_4d(static_diagonal_metric_slice(grid_size, amplitude=a)))
                for a in (0.0, 0.0125, 0.025, 0.0375, 0.05)]
    if benchmark.experiment_id == "ET-BENCHMARK-SCHWARZSCHILD-EXTERIOR":
        out = []
        for m in (0.0, 0.025, 0.05, 0.075, 0.1):
            sl = (flat_slice(grid_size, length=2.0) if m == 0.0
                  else schwarzschild_isotropic_slice(grid_size, mass=m, length=2.0))
            out.append((m, _lift_adm_to_4d(sl)))
        return out
    raise ValueError(f"Unknown benchmark: {benchmark.experiment_id}")


# ==================================================================================================
# Execution
# ==================================================================================================

def _execute_step(engine: Any, ws: HsoWorkspaceClient,
                  g4: np.ndarray, dx: float, boundary: str,
                  g4_base: np.ndarray, base_token: str | None,
                  alpha: float) -> StepResult:
    rec = SCRO.evaluate_einstein_4d_from_metric(engine, g4, dx=dx, boundary=boundary)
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
    return StepResult(alpha=alpha, g4=g4, rec_max_abs=float(rec.max_abs_residual),
                      residual_array=resid_arr, snap=snap, token=token, density=dens,
                      bures_to_base=bures, fidelity_to_base=fid, physical_response=phys)


def _peak_step(steps: Sequence[StepResult]) -> StepResult | None:
    if not steps:
        return None
    cand = [s for s in steps if s.physical_response > PROBE_FLOOR]
    if cand:
        return max(cand, key=lambda s: s.physical_response)
    return steps[-1]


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
        density_comparison={},
        token_a=None, token_b=None,
        benchmark_op_id=None, token_op_id=None, benchmark_op_vs_token_op=None,
        spectral_verdict=SpectralVerdict.NOT_EVALUATED, numerical_rank=0,
        spectral_entropy=None, relative_variance_energy=0.0,
        sweep=SweepAnalysis(None, None, None, None,
                            ResponseShape.UNDEFINED, ResponseShape.UNDEFINED,
                            None, None, None, None, None, 0, 0, None),
        step_records=(), diagnostic=diag,
    )


def _run_benchmark_on_engine(
    benchmark: EtBenchmark, engine_label: str, engine: Any,
    ws: HsoWorkspaceClient, grid_size: int, dx: float, boundary: str,
) -> EngineOutcome:
    geoms = _geometries_for(benchmark, grid_size)
    g4_base = geoms[0][1]

    try:
        base_rec = SCRO.evaluate_einstein_4d_from_metric(engine, g4_base, dx=dx, boundary=boundary)
        base_snap = ws.extract_snapshot(base_rec)
        base_token = str(base_snap.token)
        base_density = _extract_density_diagnostics(base_snap, engine)
        base_arr = _extract_residual_array(base_rec)
        steps: List[StepResult] = [StepResult(
            alpha=geoms[0][0], g4=g4_base,
            rec_max_abs=float(base_rec.max_abs_residual),
            residual_array=base_arr, snap=base_snap, token=base_token,
            density=base_density,
            bures_to_base=0.0, fidelity_to_base=1.0, physical_response=0.0,
        )]
        for alpha, g4 in geoms[1:]:
            steps.append(_execute_step(engine, ws, g4, dx, boundary,
                                       g4_base, base_token, alpha))
    except Exception as exc:
        return _empty_engine_outcome(engine_label, f"{type(exc).__name__}: {exc}")

    sweep = _analyse_sweep(steps, benchmark.sweep_kind)
    verdict = _classify(benchmark, steps, sweep)

    # Trajectory status
    if len(steps) < 2:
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

    # Chain anchored at peak-physical step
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

    # Token context
    tok_a, tok_b = first.token, peak.token
    tok_num = _token_op_number(tok_a)
    bench_num = None
    bm = re.search(r"(\d+)", benchmark.benchmark_op_id)
    if bm:
        bench_num = int(bm.group(1))
    token_op_id = (f"OP{tok_num}" if tok_num is not None else None)
    bench_vs_tok = None
    if tok_num is not None and bench_num is not None:
        bench_vs_tok = (f"{benchmark.benchmark_op_id}->{token_op_id}"
                        if tok_num != bench_num
                        else benchmark.benchmark_op_id)

    s_nats, num_rank, rel_e, spec_v = _compute_covariance_entropy(peak.g4)

    diag: str | None = None
    if verdict == EtProbeVerdict.LATENT_COLLAPSE_OBSERVED:
        bstr = (f"{peak.bures_to_base:.3e}" if peak.bures_to_base is not None else "n/a")
        diag = (f"peak physical_response={peak.physical_response:.3e} at alpha={peak.alpha}, "
                f"but bures_to_base={bstr}; loss_at={earliest}")
    elif verdict == EtProbeVerdict.PROBE_INVALID:
        diag = "physical span below floor -- no distinction constructed"
    elif sweep.latent_response_shape == ResponseShape.SATURATED:
        diag = (f"physical varies but latent response saturates "
                f"(bures peak={peak.bures_to_base:.3e}, span/max < 5%)")

    return EngineOutcome(
        engine=engine_label, verdict=verdict,
        residual_first=first.rec_max_abs, residual_peak=peak.rec_max_abs,
        bures_first=first.bures_to_base, bures_peak=peak.bures_to_base,
        fidelity_peak=peak.fidelity_to_base,
        physical_response_peak=peak.physical_response, peak_alpha=peak.alpha,
        trajectory_status=trajectory_status, unresponsive=unresponsive,
        chain=chain, earliest_indistinguishable_stage=earliest,
        density_baseline=first.density, density_peak=peak.density,
        density_comparison=dens_cmp,
        token_a=tok_a, token_b=tok_b,
        benchmark_op_id=benchmark.benchmark_op_id,
        token_op_id=token_op_id, benchmark_op_vs_token_op=bench_vs_tok,
        spectral_verdict=spec_v, numerical_rank=num_rank,
        spectral_entropy=s_nats, relative_variance_energy=rel_e,
        sweep=sweep,
        step_records=tuple(s.to_record() for s in steps),
        diagnostic=diag,
    )


def _build_unified(benchmark: EtBenchmark, primary_eo: EngineOutcome,
                   steps: Sequence[StepResult]) -> HsoUnifiedAnalysis | None:
    if len(steps) < 2:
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
    overall = {
        EtProbeVerdict.ZERO_VARIANCE_OBSERVED:      "VACUUM_NO_COLLAPSE",
        EtProbeVerdict.DISTINGUISHABILITY_OBSERVED: "SWEEP_RESPONSIVE_NO_COLLAPSE",
        EtProbeVerdict.LATENT_COLLAPSE_OBSERVED:    "SWEEP_LATENT_INVARIANT",
        EtProbeVerdict.PROBE_INVALID:               "PROBE_INVALID",
    }.get(primary_eo.verdict, "OPERATOR_UNAVAILABLE")
    return HsoUnifiedAnalysis(
        experiment_id=benchmark.experiment_id,
        topological_censorship=TopologicalCensorshipReport.evaluate(
            0.0, False, primary_eo.residual_peak or 0.0),
        backend_trajectory=traj,
        spectral_verdict=primary_eo.spectral_verdict,
        numerical_rank=primary_eo.numerical_rank,
        von_neumann_entropy_nats=primary_eo.spectral_entropy,
        relative_variance_energy=primary_eo.relative_variance_energy,
        coupling_verdict=CouplingVerdict.COUPLED_BACKREACTION,
        overall_collapse_verdict=overall,
        certified=(primary_eo.verdict != EtProbeVerdict.PROBE_INVALID),
    )


# ==================================================================================================
# Meta-checks
# ==================================================================================================

def _measure_qr_curvature(engine: Any, dx_base: float) -> Dict[str, Any]:
    resolutions = (8, 16, 32, 64)
    residuals: List[float] = []
    for n in resolutions:
        sl = static_diagonal_metric_slice(n, amplitude=0.05)
        g4 = _lift_adm_to_4d(sl)
        try:
            rec = SCRO.evaluate_einstein_4d_from_metric(
                engine, g4, dx=dx_base / (n / 32), boundary="periodic")
            residuals.append(float(rec.max_abs_residual))
        except Exception as exc:
            return {"resolutions": list(resolutions), "residuals": residuals,
                    "paper_test_method_q_r": None, "richardson_q_r": None,
                    "q_r_valid": False,
                    "dominant_regime": "unavailable",
                    "reason": f"call failed at n={n}: {type(exc).__name__}: {exc}"}

    mean_r = float(np.mean(residuals)) if residuals else 0.0
    span_r = float(np.max(residuals) - np.min(residuals)) if residuals else 0.0
    span_ratio = span_r / max(mean_r, 1e-300)
    physical_or_unresolved = (mean_r > 0 and span_ratio < QR_PHYSICAL_DOMINANCE_RATIO)

    if physical_or_unresolved:
        return {
            "resolutions": list(resolutions), "residuals": residuals,
            "paper_test_method_q_r": None, "richardson_q_r": None,
            "q_r_valid": False,
            "dominant_regime": "physical_or_unresolved",
            "residual_span_ratio": span_ratio,
            "threshold": QR_PHYSICAL_DOMINANCE_RATIO,
            "reason": (
                "Residual varies less than 5% across resolutions.  This is "
                "CONSISTENT with the residual being dominated by the physical "
                "deformation rather than by numerical discretisation error, "
                "but it does NOT prove it.  A definitive test would require "
                "an analytically-known-exact solution or a manufactured "
                "solution at known truncation order.  Q_R is reported as "
                "informational only in this regime; its numerical value, if "
                "computed, would not be interpretable as an order of accuracy."
            ),
        }

    paper_q = None
    if len(residuals) >= 2 and residuals[0] > 0 and residuals[1] > 0:
        paper_q = math.log(residuals[0] / residuals[1]) / math.log(2.0)

    r_finest = residuals[-1]
    errors = [abs(r - r_finest) for r in residuals[:-1]]
    pairwise = []
    for i in range(len(errors) - 1):
        e_lo, e_hi = errors[i], errors[i + 1]
        if e_lo < NOISE_FLOOR_QR or e_hi < NOISE_FLOOR_QR:
            continue
        pairwise.append(math.log(e_lo / e_hi) / math.log(2.0))
    rich_q = float(np.mean(pairwise)) if pairwise else None

    return {
        "resolutions": list(resolutions), "residuals": residuals,
        "paper_test_method_q_r": paper_q,
        "richardson_q_r": rich_q,
        "q_r_valid": True, "dominant_regime": "numerical",
        "residual_span_ratio": span_ratio,
        "within_tolerance": (rich_q is not None and abs(rich_q - 1.0) < QR_TOLERANCE),
    }


def _scheme_independence(grid_size: int, dx: float) -> Dict[str, Any]:
    """Compare the residual of every engine on one *curved*, periodic metric.

    The metric is ``static_diagonal_metric_slice`` at amplitude 0.05, the same family (and the
    same value) Q_R measures, because it is the family that satisfies both conditions this test
    needs: it is periodic-compatible, and its residual is O(10) at the trial grid size, so a
    shared physical violation dominates any scheme-specific truncation error and
    ``agree_within_10x`` is a meaningful test.

    Flat space is deliberately *not* used here.  Every scheme computes it as exactly 0.0, which
    is a real correctness check -- it proves the stencil has no sign, wrap-around or
    Christoffel-symbol defects -- but it is a degenerate case for scheme independence: with a
    zero signal there is no truncation error to compare, and the ratio is meaningless.
    """
    results: Dict[str, Dict[str, Any]] = {}
    g4 = _lift_adm_to_4d(static_diagonal_metric_slice(grid_size, amplitude=0.05))
    for cls_name in _ENGINE_CANDIDATES:
        cls = getattr(SCRO, cls_name, None)
        if cls is None:
            results[cls_name] = {"available": False}
            continue
        try:
            kwargs = {"dx": dx, "target_dim": 9}
            if cls_name == "StandardGridSCRO":
                kwargs["emit_self_check_warnings"] = False
            eng = cls(**kwargs)
            rec = SCRO.evaluate_einstein_4d_from_metric(eng, g4, dx=dx, boundary="periodic")
            results[cls_name] = {"available": True, "residual": float(rec.max_abs_residual)}
        except Exception as exc:
            results[cls_name] = {"available": True,
                                 "error": f"{type(exc).__name__}: {exc}"}
    vals = [v["residual"] for v in results.values() if v.get("residual") is not None]
    ratio = (max(vals) / max(min(vals), 1e-300)) if len(vals) >= 2 else None
    return {"schemes": results, "n_schemes_evaluated": len(vals),
            "residual_ratio_max_min": ratio,
            "agree_within_10x": bool(ratio is not None and ratio < SCHEME_AGREEMENT_FACTOR)}


# ==================================================================================================
# Serialization
# ==================================================================================================

def _digest(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _density_dict(d: DensityMatrixDiagnostics) -> Dict[str, Any]:
    return {
        "available": d.available, "source": d.source,
        "trace": d.trace, "hermiticity_error": d.hermiticity_error,
        "min_eigenvalue": d.min_eigenvalue,
        "eigenvalues": list(d.eigenvalues) if d.eigenvalues is not None else None,
        "purity": d.purity, "entropy_nats": d.entropy_nats,
        "effective_rank": d.effective_rank,
        "algebraic_rank": d.algebraic_rank,
        "frobenius_norm": d.frobenius_norm,
        "inferred_structure": dict(d.inferred_structure) if d.inferred_structure else None,
    }


def _step_dict(sr: StepRecord) -> Dict[str, Any]:
    return {
        "alpha": sr.alpha,
        "physical_response": sr.physical_response,
        "residual_max_abs": sr.residual_max_abs,
        "residual_array_exposed": sr.residual_array_exposed,
        "bures_to_base": sr.bures_to_base,
        "fidelity_to_base": sr.fidelity_to_base,
        "token": sr.token,
        "latent_entropy_nats": sr.latent_entropy_nats,
        "latent_hs_norm": sr.latent_hs_norm,
        "density_available": sr.density_available,
        "density_source": sr.density_source,
        "density_effective_rank": sr.density_effective_rank,
        "density_inferred_kind": sr.density_inferred_kind,
    }


def _engine_dict(eo: EngineOutcome) -> Dict[str, Any]:
    return {
        "verdict": eo.verdict.value,
        "residual_first": eo.residual_first,
        "residual_peak": eo.residual_peak,
        "bures_first": eo.bures_first,
        "bures_peak": eo.bures_peak,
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
        "token_a": eo.token_a,
        "token_b": eo.token_b,
        "benchmark_op_id": eo.benchmark_op_id,
        "token_op_id": eo.token_op_id,
        "benchmark_op_vs_token_op": eo.benchmark_op_vs_token_op,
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
            "collapse_at_all_amplitudes": eo.sweep.collapse_at_all_amplitudes,
            "threshold_alpha": eo.sweep.threshold_alpha,
            "peak_alpha": eo.sweep.peak_alpha,
            "peak_physical_response": eo.sweep.peak_physical_response,
            "peak_bures": eo.sweep.peak_bures,
            "n_physically_distinct_steps": eo.sweep.n_physically_distinct_steps,
            "n_latently_distinct_steps": eo.sweep.n_latently_distinct_steps,
            "diagnostic": eo.sweep.diagnostic,
        },
        "step_records": [_step_dict(sr) for sr in eo.step_records],
        "diagnostic": eo.diagnostic,
    }


def _pic_dict(pic: PhysicalInvariantCheck) -> Dict[str, Any]:
    return {
        "name": pic.name, "performed": pic.performed,
        "result": pic.result, "expected": pic.expected, "note": pic.note,
    }


def _certificate(outcome: ProbeOutcome) -> Dict[str, Any]:
    alt_semantics = (LatentSemantics.COORDINATE_SENSITIVE
                     if outcome.benchmark.primary_semantics == LatentSemantics.GEOMETRY_SENSITIVE
                     else LatentSemantics.GEOMETRY_SENSITIVE)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": outcome.benchmark.experiment_id,
        "benchmark_op_id": outcome.benchmark.benchmark_op_id,
        "scro_name": outcome.benchmark.scro_name,
        "physical_role": outcome.benchmark.physical_role,
        "expected_outcome": outcome.benchmark.expected_outcome.value,
        "primary_semantics": outcome.benchmark.primary_semantics.value,
        "alternative_semantics": alt_semantics.value,
        "semantics_note": outcome.benchmark.semantics_note,
        "physical_invariant": outcome.benchmark.physical_invariant,
        "physical_invariant_check": _pic_dict(outcome.physical_invariant_check),
        "sweep_kind": outcome.benchmark.sweep_kind.value,
        "claim_status": outcome.claim_status.value,
        "claim_status_alternative": outcome.claim_status_alternative.value,
        "claim_status_under_semantics": {
            LatentSemantics.GEOMETRY_SENSITIVE.value: _claim_status_under_semantics(
                LatentSemantics.GEOMETRY_SENSITIVE, outcome.benchmark.expected_outcome,
                outcome.primary_verdict).value,
            LatentSemantics.COORDINATE_SENSITIVE.value: _claim_status_under_semantics(
                LatentSemantics.COORDINATE_SENSITIVE, outcome.benchmark.expected_outcome,
                outcome.primary_verdict).value,
        },
        "claim_scope": (
            "ET-benchmark latent-response expectation; not a formal claim in "
            "the paper.  'benchmark_op_id' is the paper-facing label; the "
            "token's OP-number records the actual SCRO operator routed to.  "
            "Two claim statuses are emitted because the benchmark's physical "
            "scenario is compatible with two representation objectives: "
            "COORDINATE_SENSITIVE (latent must track metric components) and "
            "GEOMETRY_SENSITIVE (latent must track physical geometry)."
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
        "  EtEvidenceIndex.lean",
        "  Index of Python-computed evidence for ET ADM latent-collapse benchmarks.",
        "  Records observations.  Each entry is a `def : String` or `def : Float`.",
        f"  Suite digest: {_digest({'certs': [c['content_digest'] for c in certs]})}",
        "-/",
        "",
        "namespace EtEvidenceIndex",
        "",
    ]
    for c in certs:
        ident = "et_" + c["experiment_id"].replace("-", "_")
        lines.append(f"-- {c['experiment_id']}  semantics={c['primary_semantics']}  "
                     f"expected={c['expected_outcome']}  "
                     f"verdict={c['primary_verdict']}  engine={c['primary_engine']}")
        lines.append(f"def {ident}_primary_semantics : String := {json.dumps(c['primary_semantics'])}")
        lines.append(f"def {ident}_expected_outcome : String := {json.dumps(c['expected_outcome'])}")
        lines.append(f"def {ident}_primary_verdict : String := {json.dumps(c['primary_verdict'])}")
        lines.append(f"def {ident}_claim_status_geometry_sensitive : String := "
                     f"{json.dumps(c['claim_status_under_semantics'][LatentSemantics.GEOMETRY_SENSITIVE.value])}")
        lines.append(f"def {ident}_claim_status_coordinate_sensitive : String := "
                     f"{json.dumps(c['claim_status_under_semantics'][LatentSemantics.COORDINATE_SENSITIVE.value])}")
        primary = c["per_engine"].get(c["primary_engine"] or "")
        if primary:
            sw = primary.get("sweep") or {}
            lines.append(f"def {ident}_physical_response_shape : String := "
                         f"{json.dumps(sw.get('physical_response_shape', 'undefined'))}")
            lines.append(f"def {ident}_latent_response_shape : String := "
                         f"{json.dumps(sw.get('latent_response_shape', 'undefined'))}")
            if sw.get("peak_alpha") is not None:
                lines.append(f"def {ident}_peak_alpha : Float := {sw['peak_alpha']!r}")
            if primary.get("earliest_indistinguishable_stage"):
                lines.append(
                    f"def {ident}_earliest_loss_stage : String := "
                    f"{json.dumps(primary['earliest_indistinguishable_stage'])}"
                )
        lines.append("")
    lines.append("end EtEvidenceIndex")
    lines.append("")
    return "\n".join(lines)


# ==================================================================================================
# Suite runner
# ==================================================================================================

def run_et_latent_collapse_suite(
    grid_size: int = 32, dx: float = 0.03125,
    out_dir: Path | None = None, verbose: bool = False,
) -> List[ProbeOutcome]:
    print("=" * 108)
    print("EINSTEIN TOOLKIT ADM LATENT-SPACE COLLAPSE AUDIT v1.9.0")
    print("=" * 108)
    print(f"  grid={grid_size}  dx={dx}  distinguishability_floor={DISTINGUISHABILITY_FLOOR:g}")
    print(f"  engine candidates: {', '.join(_ENGINE_CANDIDATES)}")

    engines: List[Tuple[str, Any]] = []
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

    signature = _signature_summary(SCRO.evaluate_einstein_4d_from_metric)

    outcomes: List[ProbeOutcome] = []
    print("\n[1/3] Executing benchmarks across all engines ...")
    for benchmark in ET_BENCHMARKS:
        per_engine: Dict[str, EngineOutcome] = {}
        primary_engine: str | None = None
        primary_verdict = EtProbeVerdict.OPERATOR_UNAVAILABLE
        primary_eo: EngineOutcome | None = None
        primary_steps: List[StepResult] = []

        for engine_label, engine in engines:
            ws = HsoWorkspaceClient(engine=engine)
            boundary = ("one_sided" if benchmark.experiment_id.endswith("SCHWARZSCHILD-EXTERIOR")
                        else "periodic")
            eo = _run_benchmark_on_engine(benchmark, engine_label, engine, ws,
                                           grid_size, dx, boundary)
            per_engine[engine_label] = eo
            if primary_engine is None and eo.verdict not in (
                    EtProbeVerdict.OPERATOR_UNAVAILABLE, EtProbeVerdict.PROBE_INVALID):
                primary_engine = engine_label
                primary_verdict = eo.verdict
                primary_eo = eo

        # Recompute steps for primary engine for unified view
        if primary_engine is not None:
            engine = dict(engines)[primary_engine]
            ws = HsoWorkspaceClient(engine=engine)
            boundary = ("one_sided" if benchmark.experiment_id.endswith("SCHWARZSCHILD-EXTERIOR")
                        else "periodic")
            geoms = _geometries_for(benchmark, grid_size)
            try:
                base_rec = SCRO.evaluate_einstein_4d_from_metric(
                    engine, geoms[0][1], dx=dx, boundary=boundary)
                base_snap = ws.extract_snapshot(base_rec)
                base_token = str(base_snap.token)
                base_density = _extract_density_diagnostics(base_snap, engine)
                primary_steps = [StepResult(
                    geoms[0][0], geoms[0][1], float(base_rec.max_abs_residual),
                    _extract_residual_array(base_rec), base_snap, base_token,
                    base_density, 0.0, 1.0, 0.0)]
                for alpha, g4 in geoms[1:]:
                    primary_steps.append(_execute_step(
                        engine, ws, g4, dx, boundary,
                        geoms[0][1], base_token, alpha))
            except Exception:
                primary_steps = []

        if primary_engine is None:
            primary_engine = next(iter(per_engine))
            primary_eo = per_engine[primary_engine]
            primary_verdict = primary_eo.verdict

        claim_status = _claim_status_for(benchmark, primary_verdict)
        claim_status_alt = _claim_status_alternative(benchmark, primary_verdict)
        unified = _build_unified(benchmark, primary_eo, primary_steps) \
            if primary_eo is not None and len(primary_steps) >= 2 else None

        # Physical invariant check on the primary engine's peak step
        peak = _peak_step(primary_steps) if primary_steps else None
        pic = _physical_invariant_check(benchmark, peak)

        provenance = {
            "grid_size": grid_size, "grid_spacing": dx,
            "engine_candidates": _ENGINE_CANDIDATES,
            "engines_executed": list(per_engine.keys()),
            "probe_floor": PROBE_FLOOR,
            "distinguishability_floor": DISTINGUISHABILITY_FLOOR,
            "residual_array_floor": RESIDUAL_ARRAY_FLOOR,
            "linearity_slope_tolerance": LINEARITY_SLOPE_TOLERANCE,
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scro_version": getattr(SCRO, "__version__", None),
        }

        outcome = ProbeOutcome(
            benchmark=benchmark, claim_status=claim_status,
            claim_status_alternative=claim_status_alt,
            primary_verdict=primary_verdict, primary_engine=primary_engine,
            per_engine=per_engine, unified=unified,
            signature=signature, provenance=provenance,
            physical_invariant_check=pic,
        )
        outcomes.append(outcome)

        eo = per_engine.get(primary_engine)
        b_peak = eo.bures_peak if eo else None
        loss = eo.earliest_indistinguishable_stage if eo else None
        peak_str = (f"@{eo.peak_alpha:g}" if eo and eo.peak_alpha is not None else "")
        engines_str = ",".join(f"{lbl[:6]}:{x.verdict.value[:18]}"
                               for lbl, x in per_engine.items())
        print(f"  {benchmark.experiment_id:<40} "
              f"{benchmark.expected_outcome.value:<16} {benchmark.primary_semantics.value[:8]:<8} "
              f"geom={claim_status.value:<6} coord={claim_status_alt.value:<6} "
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
            if not pic.performed and pic.name != "none":
                print(f"         . invariant check ({pic.name}): NOT PERFORMED -- {pic.expected}")

    print("\n[2/3] Meta-checks (Q_R, scheme independence) ...")
    default_engine = (next((eng for lbl, eng in engines if lbl == "StandardGridSCRO"), None)
                      or engines[0][1])
    meta = {
        "qr_curvature": _measure_qr_curvature(default_engine, dx),
        "scheme_independence": _scheme_independence(grid_size, dx),
    }
    qr = meta["qr_curvature"]
    print(f"  . Q_R curvature: regime={qr.get('dominant_regime')} "
          f"q_r_valid={qr.get('q_r_valid')}")
    if qr.get("reason"):
        print(f"    {qr['reason']}")
    si = meta["scheme_independence"]
    print(f"  . scheme independence: n={si.get('n_schemes_evaluated')} "
          f"ratio={si.get('residual_ratio_max_min')} agree={si['agree_within_10x']}")

    print("\n[3/3] Writing certificates ...")
    target_dir = out_dir or (_REPO_ROOT / "results" / "et_latent_collapse_certificates")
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
        "provenance": {"grid_size": grid_size, "grid_spacing": dx,
                       "engines": sorted({lbl for o in outcomes for lbl in o.per_engine}),
                       "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "lean_verification_status": "index_only_not_formal_proof",
        "caveats": [
            "SEMANTICS: every benchmark declares (expected_outcome, primary_semantics).  Two claim "
            "statuses are emitted -- one under GEOMETRY_SENSITIVE and one under COORDINATE_SENSITIVE "
            "-- because both interpretations are defensible.  The declared primary semantics is "
            "GEOMETRY_SENSITIVE for all benchmarks (the HSO is framed as a physical representation "
            "in the paper); the alternative is reported for transparency.",
            "GAUGE-WAVE: the Apples-with-Apples wave is a coordinate transformation of flat "
            "spacetime (4D Riemann identically zero).  Under GEOMETRY_SENSITIVE, latent invariance "
            "is the CORRECT outcome (PASS); under COORDINATE_SENSITIVE, latent variation would be "
            "required (FAIL).  Both statuses are in the certificate.",
            "CHAIN RESIDUAL STAGE: compares both the scalar max_abs_residual AND (when exposed) "
            "the full residual array via array_l2_diff/array_linf_diff.  Two residual fields with "
            "equal scalar maxima may differ pointwise; the array comparison is authoritative.",
            "earliest_indistinguishable_stage anchors on the PEAK-physical-response step, not the "
            "last step -- for periodic sweeps first and last are trivially identical.",
            "physical_invariant_check is NOT PERFORMED in v1.9.0.  The Kretschmann / Riemann "
            "flatness check is stubbed with an explanatory note.  The semantic framing above is "
            "the interim substitute for the missing invariant.",
            "Q_R is reported with dominant_regime=physical_or_unresolved when the residual span "
            "is <5% of its mean.  This is CONSISTENT WITH physical dominance but does NOT PROVE "
            "it; Q_R is informational only in this regime.",
            "EtEvidenceIndex.lean records computed values as defs; not a formal proof.",
        ],
        "benchmarks": [
            {
                "experiment_id": c["experiment_id"],
                "benchmark_op_id": c["benchmark_op_id"],
                "expected_outcome": c["expected_outcome"],
                "primary_semantics": c["primary_semantics"],
                "primary_verdict": c["primary_verdict"],
                "claim_status_under_semantics": c["claim_status_under_semantics"],
                "claim_status_primary": c["claim_status"],
                "claim_status_alternative": c["claim_status_alternative"],
                "primary_engine": c["primary_engine"],
                "physical_invariant_check": c["physical_invariant_check"],
                "earliest_indistinguishable_stage": next(
                    (eo["earliest_indistinguishable_stage"]
                     for eo in c["per_engine"].values()
                     if eo.get("earliest_indistinguishable_stage")), None),
                "physical_response_shape": next(
                    (eo["sweep"]["physical_response_shape"]
                     for eo in c["per_engine"].values() if eo.get("sweep")), None),
                "latent_response_shape": next(
                    (eo["sweep"]["latent_response_shape"]
                     for eo in c["per_engine"].values() if eo.get("sweep")), None),
                "digest": c["content_digest"],
            }
            for c in certs
        ],
        "summary": {
            "n_benchmarks": len(certs),
            "n_pass_primary": sum(1 for c in certs if c["claim_status"] == "PASS"),
            "n_fail_primary": sum(1 for c in certs if c["claim_status"] == "FAIL"),
            "n_pass_geometry_sensitive": sum(
                1 for c in certs
                if c["claim_status_under_semantics"][LatentSemantics.GEOMETRY_SENSITIVE.value] == "PASS"),
            "n_pass_coordinate_sensitive": sum(
                1 for c in certs
                if c["claim_status_under_semantics"][LatentSemantics.COORDINATE_SENSITIVE.value] == "PASS"),
            "n_invalid_probe": sum(1 for c in certs if c["claim_status"] == "INVALID_PROBE"),
            "n_unavailable": sum(1 for c in certs if c["claim_status"] == "UNAVAILABLE"),
        },
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (lean_dir / "EtEvidenceIndex.lean").write_text(_lean_index(certs), encoding="utf-8")

    print("\n" + "=" * 108)
    print("GLOBAL ET ADM LATENT COLLAPSE SUMMARY")
    print("=" * 108)
    for c in certs:
        alt = (LatentSemantics.COORDINATE_SENSITIVE.value
               if c["primary_semantics"] == LatentSemantics.GEOMETRY_SENSITIVE.value
               else LatentSemantics.GEOMETRY_SENSITIVE.value)
        print(f"  {c['experiment_id']:<42} "
              f"verdict={c['primary_verdict']:<28} "
              f"geom={c['claim_status_under_semantics'][LatentSemantics.GEOMETRY_SENSITIVE.value]:<6} "
              f"coord={c['claim_status_under_semantics'][LatentSemantics.COORDINATE_SENSITIVE.value]:<6} "
              f"(primary={c['primary_semantics']})")
    print(f"\n[done] {len(certs)} certificates -> {target_dir}")
    print("=" * 108)
    return outcomes


# ==================================================================================================
# CLI
# ==================================================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ET ADM latent-collapse checker v1.9.0 (semantics-aware).")
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--dx", type=float, default=0.03125)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    run_et_latent_collapse_suite(
        grid_size=args.grid_size, dx=args.dx,
        out_dir=args.output_dir, verbose=args.verbose,
    )