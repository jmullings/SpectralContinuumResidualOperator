#!/usr/bin/env python3
"""
diagnose_latent_collapse.py  --  DLSC Diagnostic Engine v2.3 (LEAN-ready)
===========================================================================

Identifies, determines, tests, diagnoses and reports Degenerate Sub/Latent Space
Collapse (DLSC) in Hilbert-Schmidt Operator (HSO) representations of ANY experiment:
synthetic observation fields, prescribed-background controls, or fully coupled
matter-geometry (weak-field Einstein) systems.

Design principles
-----------------
1. Fail-closed verification. A certificate is ``certified`` only if the PSD invariants
   hold, the run is numerically stable, and Python<->Rust entropy parity is VERIFIED
   (or genuinely not applicable / not requested). A missing Rust value is NEVER
   treated as agreement and Python's value is NEVER substituted for Rust's.
2. Authoritative backend latent measure (AbstractSCRO). The AbstractSCRO HSO workspace
   is the authoritative latent space. The backend measures response directly via
   ``compare_latent_states(token_alpha0, token_alpha)`` on OP_11 states. The Python
   Bures distance reconstruction is treated as a cross-checking proxy.
3. Independent data lineages. Physical backreaction (weighted metric increment),
   HSO latent response (stable Bures distance on the raw density operator) and the
   HSO covariance response (Frobenius norm of the covariance increment) use disjoint
   calculation paths; identical series are flagged as a lineage collision.
4. Directional + amplitude Latent-Physical Coupling Fidelity (LPCF).
5. Relative variance energy E_rel = Tr(C)/Tr(M2) separates low-amplitude from truly
   dispersed full-rank states.
6. Multi-resolution refinement record with per-constraint observed orders.
7. Constraint-specific tolerances and explicit OP19-style aggregation (components exported).
8. LEAN interface: canonical (sorted, NaN-free) JSON, SHA-256 content digests, a
   proof-obligation list, and generated Lean 4 modules (fixed-point integers, Bool
   gates, decidable theorems proved by ``native_decide``).

Generic usage
-------------
    # Any observation field (d, ...) or (4, 4, ...) tensor field saved as .npy
    python diagnose_latent_collapse.py --observations field.npy --experiment-id MY-EXP

    # Any matter-geometry experiment
    python diagnose_latent_collapse.py --stress-energy T.npy --base-metric g0.npy \
        --dx 0.1333 --response-model weak_field_einstein --experiment-id MY-COUPLED

    # Full verification matrix DLSC-01 .. DLSC-08
    python diagnose_latent_collapse.py --run-suite --lean --strict

Schema 2.3 contract notes
-------------------------
* ``coupling.backend_latent``: the latent measure taken INSIDE the SCRO backend (AbstractSCRO HSO workspace)
  via ``compare_latent_states(token_alpha0, token_alpha)`` on the OP_11 states of the alpha sweep. The backend
  is the authoritative latent space; the Python Bures/entropy series is a proxy checked against it by response
  shape (``BACKEND_SHAPE_TOL``). Status: VERIFIED / DIVERGENT / UNAVAILABLE / NOT_APPLICABLE. A backend latent
  state that does not move although the metric does raises BACKEND_LATENT_UNRESPONSIVE (a collapse indicator).
  ESTABLISHED_COLLAPSE additionally requires backend status VERIFIED (else a BACKEND_LATENT_* confounder).
  Observation-only experiments have no OP_11 state and report NOT_APPLICABLE.
* ``collapse_assessment.status``: NO_COLLAPSE_INDICATED / PROBABLE_COLLAPSE / ESTABLISHED_COLLAPSE.
  PROBABLE = indicators present but confounded (prescribed control, unsourceable DC field, invalid physical
  test, uncertified run, backend latent divergent/unavailable). ESTABLISHED requires indicators, a certified
  run, verified backend latent status, and no confounders. Mirrored as the classifications
  PROBABLE_COLLAPSE / ESTABLISHED_COLLAPSE. Not Lean-checked.
* ``coupling.constraint_pass`` means WORST value over the alpha sweep <= tolerance (not final-alpha).
  ``coupling.constraint_pass_semantics`` records this; ``coupling.constraint_worst_over_sweep`` holds the
  values (``{}`` iff ``coupling.coupling_evaluated`` is False - read that flag before switching on it).
* ``physically_certified = certified AND physical_test_valid``. It is gated on backend entropy parity:
  without a backend-reported entropy, coupled runs stay ``certified = False`` (fail-closed by design).
* ``certification_scope`` is a constant and participates in ``content_digest``; changing it is
  schema-breaking. All digests differ from schema 2.0 (new fields, classification sets).
* ``physical_response_norm`` (absolute, weighted) and ``latent_response_norm`` (Bures) are NOT commensurable;
  the ``*_units`` fields say so in the emitted JSON.
* Lean checks: PSD, certified, physically_certified and decoupling consistency. ``constraint_*`` fields
  are not Lean-checked.

Programmatic usage
------------------
    spec = ExperimentSpec(experiment_id="X", observations=obs, ...)
    cert = SpectralLatentCollapseEngine(client).analyze(spec)
"""
from __future__ import annotations

import abc
import argparse
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Final, Literal, Protocol, Sequence, TypedDict

import numpy as np

# --------------------------------------------------------------------------------------------------
# Path Setup
# --------------------------------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent if _SCRIPT_DIR.name == "scro_analysis" else _SCRIPT_DIR
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from scro_typed import (  # noqa: E402
    Boundary,
    F64Array,
    ScroClient,
    now_utc_iso,
    peak_rss_mb,
)
from scro_interface import scro_flat_call  # noqa: E402

# ==================================================================================================
# 1. Constants and Enumerations
# ==================================================================================================

SCHEMA_VERSION: Final[str] = "2.3"
# Schema-breaking constants: both participate in ``content_digest``. Changing either value
# invalidates every previously issued digest and must be accompanied by a SCHEMA_VERSION bump.
CERTIFICATION_SCOPE: Final[str] = "NUMERICAL_INTEGRITY_AND_BACKEND_PARITY_ONLY"
CONSTRAINT_PASS_SEMANTICS: Final[str] = "WORST_OVER_ALPHA_SWEEP"
BACKEND_SHAPE_TOL: Final[float] = 0.25        # max |normalised backend - normalised python| response shape deviation
PSD_FX_TOL: Final[int] = 1000                 # |sum(eig) - 1| tolerance in Lean fixed-point units (== 1e-9)
PHYSICAL_RESPONSE_UNITS: Final[str] = "weighted_mandel10_norm_absolute_unnormalized"
LATENT_RESPONSE_UNITS: Final[str] = "bures_distance_dimensionless"
UNIFORMITY_METRIC_SEMANTICS: Final[str] = (
    "mean(|x - mean|) / mean(|x|); 0.0 = perfectly uniform, OR no variance measurable (see sample_points_audited)"
)
NULL_THRESHOLD: Final[float] = 1e-13          # mirrors the Rust null-space cutoff
SQ2: Final[float] = math.sqrt(2.0)
ENTROPY_PARITY_TOL: Final[float] = 1e-6       # |S_py - S_rust| tolerance (nats)
HSO_RESPONSE_FLOOR: Final[float] = 1e-12      # below this a Bures response is "numerically zero"
FX_SCALE: Final[int] = 10 ** 12               # Lean fixed-point scale

PARITY_PASS_STATES: Final[frozenset[str]] = frozenset({"VERIFIED", "NOT_APPLICABLE", "NOT_REQUESTED"})


class DLSCClassification(str, Enum):
    EXACT_RANK1 = "EXACT_RANK1"
    NUMERICAL_RANK1 = "NUMERICAL_RANK1"
    LOW_ENTROPY = "LOW_ENTROPY"
    LOW_ENTROPY_DOMINANT_MODE = "LOW_ENTROPY_DOMINANT_MODE"
    ZERO_VARIANCE = "ZERO_VARIANCE"
    UNIFORM_FIELD = "UNIFORM_FIELD"
    UNIAXIAL_COLLAPSE = "UNIAXIAL_COLLAPSE"
    FACTORIZABLE_MODE = "FACTORIZABLE_MODE"
    MATTER_GEOMETRY_DECOUPLED = "MATTER_GEOMETRY_DECOUPLED"
    WEAK_BACKREACTION = "WEAK_BACKREACTION"
    COUPLED_BACKREACTION = "COUPLED_BACKREACTION"
    COUPLED_DISPERSION = "COUPLED_DISPERSION"
    FULL_RANK_LOW_AMPLITUDE = "FULL_RANK_LOW_AMPLITUDE"
    EFE_INCONSISTENT = "EFE_INCONSISTENT"
    HSO_REPRESENTATION_FAILURE = "HSO_REPRESENTATION_FAILURE"
    NUMERICAL_ARTIFACT = "NUMERICAL_ARTIFACT"
    DEGENERATE_DECOUPLED_GEOMETRY = "DEGENERATE_DECOUPLED_GEOMETRY"
    ENTROPY_PARITY_FAILURE = "ENTROPY_PARITY_FAILURE"
    LINEAGE_COLLISION = "LINEAGE_COLLISION"
    DC_SOURCE_UNRESOLVABLE = "DC_SOURCE_UNRESOLVABLE"
    FULL_RANK_DISPERSED = "FULL_RANK_DISPERSED"
    NO_SPECTRAL_REORGANIZATION = "NO_SPECTRAL_REORGANIZATION"
    ESTABLISHED_COLLAPSE = "ESTABLISHED_COLLAPSE"
    PROBABLE_COLLAPSE = "PROBABLE_COLLAPSE"
    BACKEND_LATENT_UNRESPONSIVE = "BACKEND_LATENT_UNRESPONSIVE"


class SpectralVerdict(str, Enum):
    ZERO_VARIANCE = "ZERO_VARIANCE"
    EXACT_RANK1 = "EXACT_RANK1"
    NUMERICAL_RANK1 = "NUMERICAL_RANK1"
    LOW_ENTROPY_DOMINANT_MODE = "LOW_ENTROPY_DOMINANT_MODE"
    LOW_ENTROPY = "LOW_ENTROPY"
    FULL_RANK_LOW_AMPLITUDE = "FULL_RANK_LOW_AMPLITUDE"
    FULL_RANK_DISPERSED = "FULL_RANK_DISPERSED"


class CouplingVerdict(str, Enum):
    NOT_EVALUATED = "NOT_EVALUATED"
    NO_MATTER_SOURCE = "NO_MATTER_SOURCE"
    MATTER_GEOMETRY_DECOUPLED = "MATTER_GEOMETRY_DECOUPLED"
    WEAK_BACKREACTION = "WEAK_BACKREACTION"
    COUPLED_BACKREACTION = "COUPLED_BACKREACTION"
    COUPLED_INCONSISTENT_EFE = "COUPLED_INCONSISTENT_EFE"
    HSO_REPRESENTATION_FAILURE = "HSO_REPRESENTATION_FAILURE"


class ParityStatus(str, Enum):
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    NOT_AVAILABLE = "NOT_AVAILABLE"      # backend value missing -> fails closed
    NOT_APPLICABLE = "NOT_APPLICABLE"    # density operator undefined, nothing to compare
    NOT_REQUESTED = "NOT_REQUESTED"      # no backend involved in this experiment


MANDEL10_PAIRS: Final[tuple[tuple[int, int], ...]] = (
    (0, 0), (1, 1), (2, 2), (3, 3),
    (0, 1), (0, 2), (0, 3),
    (1, 2), (1, 3),
    (2, 3),
)

DEFAULT_CONSTRAINT_TOLERANCES: Final[dict[str, float]] = {
    "hamiltonian_max_abs": 5e-2,
    "momentum_max_abs": 5e-2,
    "kinematic_max_abs": 1e-9,
    "efe_relative": 5e-2,
}

OP19_AGGREGATION: Final[str] = "max(hamiltonian_max_abs, momentum_max_abs, kinematic_max_abs)"


# ==================================================================================================
# 2. Report Schemas
# ==================================================================================================

class SpectralProfile(TypedDict):
    hso_dimension: int
    covariance_centered: bool
    covariance_trace: float
    raw_second_moment_trace: float
    relative_variance_energy: float
    density_operator_defined: bool
    eigenvalues: list[float] | None
    numerical_rank: int
    von_neumann_entropy_nats: float | None
    normalized_entropy: float | None
    spectral_purity: float | None
    inverse_participation_ratio: float | None
    entropy_effective_rank: float | None
    spectral_gap: float | None
    spectral_dominance: float | None
    spectral_condition_ratio: float | None
    bures_distance_to_uniform: float | None
    rust_entropy_nats: float | None
    python_rust_entropy_discrepancy: float | None
    entropy_parity_status: str
    rust_entropy_cross_verified: bool


class SpatialProfile(TypedDict):
    sample_points_audited: int
    spatial_collinearity: float
    centered_collinearity: float | None
    mean_field_norm: float
    uniformity_error: float
    uniformity_metric_semantics: str
    spatial_anisotropy: float
    dominant_component_fraction: float
    component_variances: list[float]


class KinematicCongruenceProfile(TypedDict):
    congruence_evaluated: bool
    expansion_theta_max_abs: float
    shear_sigma_max_abs: float
    vorticity_omega_max_abs: float


class AlphaSweepPoint(TypedDict):
    alpha: float
    matter_norm_mt: float
    metric_hash: str
    metric_frobenius_norm: float
    einstein_tensor_max_abs: float
    hamiltonian_constraint_max_abs: float
    momentum_constraint_max_abs: float
    kinematic_evolution_residual_max_abs: float
    op19_combined_max_abs: float
    efe_max_abs_residual: float
    efe_rms_residual: float
    efe_relative_error: float
    physical_response_b: float
    hso_bures_response_b: float
    hso_raw_bures: float
    hso_hs_distance: float
    hso_response_floor: float
    hso_response_suppressed: bool
    hso_covariance_response: float
    directional_fidelity_alpha: float | None
    python_entropy_nats: float | None
    rust_entropy_nats: float | None
    entropy_discrepancy: float | None
    entropy_parity_status: str
    physical_lineage_hash: str
    hso_lineage_hash: str
    covariance_lineage_hash: str
    latent_operator_token: str
    backend_latent_distance: float | None
    backend_latent_compare: dict[str, float] | None
    backend_latent_hs_norm: float | None
    backend_latent_entropy_raw: float | None


class RefinementRecord(TypedDict):
    resolutions_audited: list[int]
    grid_spacings: list[float]
    hamiltonian_residuals: list[float]
    momentum_residuals: list[float]
    efe_residuals: list[float]
    physical_response_final: list[float]
    hso_response_final: list[float]
    observed_order_hamiltonian: float | None
    observed_order_momentum: float | None
    observed_order_efe: float | None
    pairwise_orders_hamiltonian: list[float | None]
    pairwise_orders_momentum: list[float | None]
    pairwise_orders_efe: list[float | None]
    minimum_required_order: float
    monotone_efe_decrease: bool


class BackendLatentProfile(TypedDict):
    """Latent-space measure taken inside the SCRO backend (AbstractSCRO HSO workspace) via opaque tokens."""
    status: str                          # VERIFIED | DIVERGENT | UNAVAILABLE | NOT_APPLICABLE
    reason: str | None
    method: str
    compare_keys: list[str]
    tokens: list[str]
    distances: list[float | None]        # backend latent distance from the alpha=0 state, per alpha
    python_hso_responses: list[float]
    chi_backend: float | None
    backend_to_physical_ratio: float | None
    shape_max_deviation: float | None
    shape_tolerance: float
    unresponsive: bool                   # backend latent state did not move although the metric did
    note: str


class MatterGeometryCouplingProfile(TypedDict):
    coupling_evaluated: bool
    response_model: str
    matter_norm_mt: float
    matter_present: bool
    coupling_sweep_alphas: list[float]
    backreaction_response_b: list[float]
    hso_backreaction_response_b: list[float]
    hso_covariance_response: list[float]
    response_consistency_ratios: list[float | None]
    coupling_susceptibility_chi: float
    hso_coupling_susceptibility_chi: float
    lpcf_amplitude_fidelity: float | None
    lpcf_directional_fidelity: float | None
    lpcf_directional_fidelity_min: float | None
    lpcf_combined_fidelity: float | None
    physical_response_norm: float          # absolute, weighted Mandel-10 norm (NOT commensurable with latent)
    physical_response_norm_units: str
    latent_response_norm: float            # Bures distance, dimensionless
    latent_response_norm_units: str
    field_equation_max_abs_error: float
    field_equation_relative_error: float
    tensor_directional_alignment: float
    constraint_tolerances: dict[str, float]
    constraint_pass: dict[str, bool]       # True iff the WORST value over the alpha sweep <= tolerance
    constraint_pass_semantics: str
    constraint_worst_over_sweep: dict[str, float]  # {} only when coupling_evaluated is False
    op19_aggregation: str
    hso_response_suppressed_count: int
    source_dc_leakage_ratio: float
    response_lineage_independent: bool
    entropy_parity_status: str
    refinement_record: RefinementRecord | None
    sweep_records: list[AlphaSweepPoint]
    backend_latent: BackendLatentProfile


class ExperimentalValidityProfile(TypedDict):
    coupling_sweep_valid: bool
    coupling_parameter_integrity: bool
    geometry_recomputed: bool
    distinct_geometry_count: int
    geometry_recomputation_hashes: list[str]
    source_independently_varied: bool
    observables_appropriate: bool
    numerically_stable: bool
    efe_consistency_passed: bool
    constraints_within_tolerance: bool
    refinement_consistent: bool | None
    is_prescribed_control: bool
    physical_test_valid: bool
    notes: list[str]


class CollapseAssessment(TypedDict):
    status: str                  # NO_COLLAPSE_INDICATED | PROBABLE_COLLAPSE | ESTABLISHED_COLLAPSE
    indicators: list[str]        # evidence of degeneracy / decoupling / representation failure
    confounders: list[str]       # reasons the evidence cannot be taken at face value
    basis: str


class VerdictsProfile(TypedDict):
    spectral_verdict: str
    coupling_verdict: str
    experimental_validity: ExperimentalValidityProfile


class LeanObligation(TypedDict):
    name: str
    statement: str
    holds: bool


class _CertificateBase(TypedDict):
    diagnostic: str
    schema_version: str
    timestamp_utc: str
    experiment_id: str
    observation_basis: str
    certification_scope: str
    classifications: list[str]
    collapse_assessment: CollapseAssessment
    verdicts: VerdictsProfile
    spectral: SpectralProfile
    spatial: SpatialProfile
    kinematics: KinematicCongruenceProfile
    coupling: MatterGeometryCouplingProfile
    verification: dict[str, bool]
    gates: dict[str, str]
    certified: bool
    physically_certified: bool   # certified AND physical_test_valid; gated on backend entropy parity
    gate_failures: list[str]
    lean_obligations: list[LeanObligation]
    thresholds: dict[str, float]
    performance: dict[str, float]


class DLSCCertificate(_CertificateBase, total=False):
    extras: dict[str, Any]
    integrity: dict[str, str]


# ==================================================================================================
# 3. Core numerics: lifting, covariance, PSD projection, Bures geometry
# ==================================================================================================

def mandel10_lift(T_4d: F64Array) -> F64Array:
    """Frobenius-norm preserving isometric lift (4, 4, *grid) -> (10, *grid)."""
    if T_4d.ndim < 2 or T_4d.shape[0] != 4 or T_4d.shape[1] != 4:
        raise ValueError(f"mandel10 requires shape (4, 4, ...), got {T_4d.shape}")
    rest = T_4d.shape[2:]
    m = int(np.prod(rest)) if rest else 1
    d = T_4d.reshape(4, 4, m)
    v = np.empty((10, m), dtype=np.float64)
    for idx, (i, j) in enumerate(MANDEL10_PAIRS):
        v[idx] = d[i, i] if i == j else SQ2 * 0.5 * (d[i, j] + d[j, i])
    return v.reshape((10,) + rest)


def _flatten_obs(observations: F64Array) -> F64Array:
    if observations.ndim < 2:
        raise ValueError(f"Observations must have shape (d, N, ...), got {observations.shape}")
    d = observations.shape[0]
    return np.asarray(observations, dtype=np.float64).reshape(d, -1)


def second_moment(observations: F64Array, centered: bool) -> F64Array:
    """Unnormalized (d, d) second-moment / covariance matrix (1/N) X X^T."""
    X = _flatten_obs(observations)
    N = X.shape[1]
    if centered:
        X = X - np.mean(X, axis=1, keepdims=True)
    return (X @ X.T) / float(max(1, N))


def reconstruct_density_operator(
    observations: F64Array,
    centered: bool = True,
    eps: float = 1e-14,
    pin: bool = True,
) -> tuple[F64Array | None, float, float, float, F64Array | None]:
    """
    Normalized covariance -> PSD density operator.

    Returns (rho, covariance_trace, raw_second_moment_trace, relative_variance_energy,
    sorted_eigenvalues_desc). ``rho`` / eigenvalues are None when the active trace is
    numerically zero (never fabricated). ``pin`` applies the Rust null-space cutoff.
    """
    X = _flatten_obs(observations)
    d, N = X.shape

    if not np.all(np.isfinite(X)):
        return None, float("nan"), float("nan"), float("nan"), None

    X_centered = X - np.mean(X, axis=1, keepdims=True)
    raw_trace = float(np.sum(X ** 2) / float(max(1, N)))
    cov_trace = float(np.sum(X_centered ** 2) / float(max(1, N)))
    rel_energy = cov_trace / (raw_trace + 1e-30)

    X_proc = X_centered if centered else X
    active_trace = cov_trace if centered else raw_trace

    scale = float(np.max(np.abs(X_proc)))
    ref_scale = max(1.0, float(np.max(np.abs(X))))
    if (
        scale == 0.0
        or not math.isfinite(scale)
        or not math.isfinite(active_trace)
        or active_trace <= eps * (ref_scale ** 2)
    ):
        return None, cov_trace, raw_trace, rel_energy, None

    X_scaled = X_proc / scale
    cov = (X_scaled @ X_scaled.T) / float(max(1, N))
    H = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(H)
    vals = np.maximum(vals, 0.0)
    s = float(np.sum(vals))
    if s <= eps or not math.isfinite(s):
        return None, cov_trace, raw_trace, rel_energy, None
    vals = vals / s

    if pin:
        vals = np.where(vals < NULL_THRESHOLD, 0.0, vals)
        tot = float(np.sum(vals))
        if tot <= 0.0 or not math.isfinite(tot):
            return None, cov_trace, raw_trace, rel_energy, None
        vals = vals / tot

    rho_mat = (vecs * vals) @ vecs.T
    rho = 0.5 * (rho_mat + rho_mat.T)
    sorted_eigs = np.sort(np.maximum(vals, 0.0))[::-1]
    return rho, cov_trace, raw_trace, rel_energy, sorted_eigs


def von_neumann_entropy(eigs: F64Array | None) -> float | None:
    if eigs is None:
        return None
    pos = eigs[eigs > 1e-15]
    s = float(-np.sum(pos * np.log(pos))) if pos.size > 0 else 0.0
    return 0.0 if s < 1e-15 else s


def _pure_reference_bures(rho_pure: F64Array, vecs: F64Array, other: F64Array) -> float:
    """
    Stable Bures distance when ``rho_pure`` is (numerically) a pure state |psi><psi|:
        F = <psi|other|psi>,  1 - sqrt(F) = (1 - F) / (1 + sqrt(F)),
        1 - F = Tr(Q^T other Q) with Q an orthonormal basis of psi's complement
    (no catastrophic cancellation for small perturbations).
    """
    psi = vecs[:, -1]
    Q = vecs[:, :-1]
    tr_o = float(np.trace(other))
    if tr_o <= 0.0:
        return float("nan")
    o = other / tr_o
    fid = max(0.0, float(psi @ o @ psi))
    one_minus_f = max(0.0, float(np.trace(Q.T @ o @ Q))) if Q.shape[1] > 0 else 0.0
    one_minus_sqrt = one_minus_f / (1.0 + math.sqrt(fid))
    return math.sqrt(max(0.0, 2.0 * one_minus_sqrt))


def bures_distance(rho_a: F64Array | None, rho_b: F64Array | None) -> float | None:
    """Bures distance D_B = sqrt(2 (1 - sqrt(F))). Exact-equality shortcut only (no tolerance masking)."""
    if rho_a is None or rho_b is None:
        return None
    if np.array_equal(rho_a, rho_b):
        return 0.0

    ha = 0.5 * (rho_a + rho_a.T)
    hb = 0.5 * (rho_b + rho_b.T)
    va, ua = np.linalg.eigh(ha)
    if float(va[-1]) / max(float(np.sum(np.maximum(va, 0.0))), 1e-300) >= 1.0 - 1e-10:
        return _pure_reference_bures(ha, ua, hb)
    vb, ub = np.linalg.eigh(hb)
    if float(vb[-1]) / max(float(np.sum(np.maximum(vb, 0.0))), 1e-300) >= 1.0 - 1e-10:
        return _pure_reference_bures(hb, ub, ha)

    sqrt_a = (ua * np.sqrt(np.maximum(va, 0.0))) @ ua.T
    mid = sqrt_a @ hb @ sqrt_a
    mid = 0.5 * (mid + mid.T)
    vals_m = np.linalg.eigvalsh(mid)
    sqrt_fid = min(1.0, max(0.0, float(np.sum(np.sqrt(np.maximum(vals_m, 0.0))))))
    return math.sqrt(max(0.0, 2.0 * (1.0 - sqrt_fid)))


def hs_distance(rho_a: F64Array | None, rho_b: F64Array | None) -> float | None:
    if rho_a is None or rho_b is None:
        return None
    return float(np.linalg.norm(rho_a - rho_b))


def _hash_array(arr: F64Array) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()[:16]


def _linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    dx = x_arr - np.mean(x_arr)
    denom = float(np.dot(dx, dx))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(dx, y_arr - np.mean(y_arr)) / denom)


def observed_order_h(e_coarse: float, e_fine: float, h_coarse: float, h_fine: float) -> float | None:
    """p = ln(E_h / E_h') / ln(h / h') for arbitrary (non-uniform) refinement ratios."""
    vals = (e_coarse, e_fine, h_coarse, h_fine)
    if not all(math.isfinite(v) for v in vals):
        return None
    if e_coarse <= 0.0 or e_fine <= 0.0 or h_coarse <= h_fine or h_fine <= 0.0:
        return None
    return math.log(e_coarse / e_fine) / math.log(h_coarse / h_fine)


def _pairwise_orders(errs: Sequence[float], hs: Sequence[float]) -> list[float | None]:
    return [observed_order_h(errs[i], errs[i + 1], hs[i], hs[i + 1]) for i in range(len(errs) - 1)]


def parity_status_for(python_s: float | None, rust_s: float | None, tol: float) -> tuple[ParityStatus, float | None]:
    """Fail-closed scalar parity: missing Rust value is NOT_AVAILABLE, never a pass."""
    if python_s is None:
        return ParityStatus.NOT_APPLICABLE, None
    if rust_s is None or not math.isfinite(rust_s):
        return ParityStatus.NOT_AVAILABLE, None
    disc = abs(python_s - rust_s)
    return (ParityStatus.VERIFIED if disc < tol else ParityStatus.FAILED), disc


def aggregate_parity(statuses: Sequence[str]) -> ParityStatus:
    """FAILED dominates NOT_AVAILABLE dominates VERIFIED dominates NOT_APPLICABLE / NOT_REQUESTED."""
    s = set(statuses)
    if ParityStatus.FAILED.value in s:
        return ParityStatus.FAILED
    if ParityStatus.NOT_AVAILABLE.value in s:
        return ParityStatus.NOT_AVAILABLE
    if ParityStatus.VERIFIED.value in s:
        return ParityStatus.VERIFIED
    if ParityStatus.NOT_APPLICABLE.value in s:
        return ParityStatus.NOT_APPLICABLE
    return ParityStatus.NOT_REQUESTED


def _extract_rust_entropy(rec: Any) -> float | None:
    """Reads the Rust latent entropy if (and only if) the backend actually populated it."""
    md = getattr(rec, "metadata", None)
    val: Any = None
    if isinstance(md, dict) and "latent_entropy_nats" in md:
        val = md["latent_entropy_nats"]
    elif hasattr(rec, "latent_entropy_nats"):
        val = getattr(rec, "latent_entropy_nats")
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ==================================================================================================
# 4. Weak-field Einstein solver
# ==================================================================================================

def solve_weak_field_einstein_periodic(
    base_metric: F64Array,
    stress_energy: F64Array,
    alpha: float,
    dx: float,
) -> tuple[F64Array, float]:
    """
    Linearized Einstein equations, Lorenz gauge, periodic torus (static):
        nabla^2 hbar_{mu nu} = -16 pi alpha T_{mu nu};  h = hbar - (1/2) eta hbar;  g = g0 + h.
    Returns (g_alpha, dc_leakage_ratio).
    """
    if alpha == 0.0:
        return base_metric.copy(), 0.0

    nx, ny, nz = base_metric.shape[2:]
    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * math.pi * np.fft.fftfreq(ny, d=dx)
    kz = 2.0 * math.pi * np.fft.fftfreq(nz, d=dx)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    inv_neg_k2 = np.zeros_like(K2)
    nonzero = K2 > 0.0
    inv_neg_k2[nonzero] = -1.0 / K2[nonzero]

    T_alpha = alpha * stress_energy
    hbar = np.zeros_like(base_metric)
    dc_sq = 0.0
    tot_sq = 0.0

    for mu in range(4):
        for nu in range(mu, 4):
            comp = T_alpha[mu, nu]
            tot_sq += float(np.mean(comp ** 2))
            dc_sq += float(np.mean(comp)) ** 2
            t_hat = np.fft.fftn(comp)
            t_hat[0, 0, 0] = 0.0
            sol = np.fft.ifftn((-16.0 * math.pi) * t_hat * inv_neg_k2).real
            hbar[mu, nu] = sol
            if mu != nu:
                hbar[nu, mu] = sol

    dc_ratio = math.sqrt(dc_sq / (tot_sq + 1e-30)) if tot_sq > 0.0 else 0.0

    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    hbar_trace = -hbar[0, 0] + hbar[1, 1] + hbar[2, 2] + hbar[3, 3]
    h = hbar.copy()
    for mu in range(4):
        h[mu, mu] = h[mu, mu] - 0.5 * eta[mu, mu] * hbar_trace
    return base_metric + h, dc_ratio


def _flat_minkowski(grid: tuple[int, ...]) -> F64Array:
    g = np.zeros((4, 4) + tuple(grid), dtype=np.float64)
    for i in range(4):
        g[i, i] = -1.0 if i == 0 else 1.0
    return g


# ==================================================================================================
# 5. Matter-geometry coupling evaluator (causal backreaction + LPCF)
# ==================================================================================================

ResponseModel = Literal["prescribed_fixed", "weak_field_einstein", "linear_backreaction"]


def _opt_float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _finite_float_dict(d: Any) -> dict[str, float]:
    if not isinstance(d, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in d.items():
        f = _opt_float(v)
        if f is not None:
            out[str(k)] = f
    return out


def _pick_backend_distance(cmp: dict[str, float]) -> float | None:
    """Selects the distance-like entry of ``compare_latent_states`` (Bures preferred, then HS, then generic)."""
    for needle in ("bures", "hs", "hilbert", "dist"):
        for k in sorted(cmp):
            if needle in k.lower() and "fidel" not in k.lower():
                return abs(cmp[k])
    return None


def _resolve_backend_compare(client: Any, eng: Any) -> tuple[Callable[[str, str], Any], str]:
    """AbstractSCRO.compare_latent_states(token_a, token_b) is the backend HSO measure (token-only)."""
    for owner, label in ((eng, "engine.compare_latent_states"), (client, "client.compare_latent_states")):
        fn = getattr(owner, "compare_latent_states", None)
        if callable(fn):
            return fn, label

    def _flat(a: str, b: str) -> Any:
        return scro_flat_call({
            "op": "compare_latent_states", "engine_id": getattr(eng, "engine_id", None),
            "token_a": a, "token_b": b,
        })
    return _flat, "flat:compare_latent_states"


def _build_backend_latent_profile(
    alphas: Sequence[float],
    dists: Sequence[float | None],
    python_resp: Sequence[float],
    phys_resp: Sequence[float],
    tokens: Sequence[str],
    reason: str | None,
    method: str,
    keys: Sequence[str],
    prescribed: bool,
) -> BackendLatentProfile:
    base: BackendLatentProfile = {
        "status": "UNAVAILABLE", "reason": reason, "method": method, "compare_keys": list(keys),
        "tokens": list(tokens), "distances": list(dists), "python_hso_responses": [float(x) for x in python_resp],
        "chi_backend": None, "backend_to_physical_ratio": None, "shape_max_deviation": None,
        "shape_tolerance": BACKEND_SHAPE_TOL, "unresponsive": False,
        "note": ("Backend latent distance = AbstractSCRO.compare_latent_states(token_alpha0, token_alpha). "
                 "The backend is the authoritative HSO latent space; the Python Bures series is a proxy."),
    }
    if len(alphas) < 2:
        base["status"], base["reason"] = "NOT_APPLICABLE", "fewer than two alpha points"
        return base
    if reason is not None or any(d is None for d in dists):
        base["reason"] = reason or "backend distance missing at one or more alpha points"
        return base
    d = np.asarray([float(x) for x in dists if x is not None], dtype=np.float64)  # type: ignore[misc]
    if not np.all(np.isfinite(d)):
        base["reason"] = "non-finite backend latent distance"
        return base
    p = np.asarray(python_resp, dtype=np.float64)
    chi_b = _linear_slope(list(alphas), [float(x) for x in d])
    chi_p = _linear_slope(list(alphas), list(phys_resp))
    base["chi_backend"] = chi_b
    base["backend_to_physical_ratio"] = (chi_b / chi_p) if abs(chi_p) > 1e-12 else None
    nb = d / d.max() if d.max() > HSO_RESPONSE_FLOOR else np.zeros_like(d)
    npy = p / p.max() if p.size and p.max() > HSO_RESPONSE_FLOOR else np.zeros_like(p)
    dev = float(np.max(np.abs(nb - npy))) if nb.shape == npy.shape else 1.0
    base["shape_max_deviation"] = dev
    base["unresponsive"] = bool(
        (not prescribed) and float(d.max()) <= HSO_RESPONSE_FLOOR and max(phys_resp, default=0.0) > 1e-9
    )
    base["status"] = "VERIFIED" if dev <= BACKEND_SHAPE_TOL else "DIVERGENT"
    base["reason"] = None if base["status"] == "VERIFIED" else (
        "backend and Python latent responses differ in shape over alpha; the Python proxy is not the authority")
    return base


class MatterGeometryCouplingEvaluator:
    """Causal alpha-sweep: physical backreaction, HSO latent response, constraints, parity."""

    def __init__(
        self,
        base_metric: F64Array,
        stress_energy: F64Array,
        client: ScroClient,
        dx: float = 0.1,
        alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
        response_model: ResponseModel = "prescribed_fixed",
        boundary: Boundary = "periodic",
        physical_metric_weight: F64Array | None = None,
        efe_tolerance: float = 5e-2,
        constraint_tolerances: dict[str, float] | None = None,
        entropy_parity_tol: float = ENTROPY_PARITY_TOL,
        refinement_record: RefinementRecord | None = None,
        refinement_consistent: bool | None = None,
    ) -> None:
        self.base_metric = np.asarray(base_metric, dtype=np.float64)
        self.stress_energy = np.asarray(stress_energy, dtype=np.float64)
        self.client = client
        self.dx = float(dx)
        self.alphas = [float(a) for a in alphas]
        self.response_model: ResponseModel = response_model
        self.boundary: Boundary = boundary
        self.efe_tolerance = float(efe_tolerance)
        self.entropy_parity_tol = float(entropy_parity_tol)
        self.refinement_record = refinement_record
        self.refinement_consistent = refinement_consistent
        self.grid = self.base_metric.shape[2:]
        self.tolerances = dict(DEFAULT_CONSTRAINT_TOLERANCES)
        self.tolerances["efe_relative"] = self.efe_tolerance
        if constraint_tolerances:
            self.tolerances.update({k: float(v) for k, v in constraint_tolerances.items()})

        if physical_metric_weight is None:
            w_diag = np.array([2.0, 1.5, 1.5, 1.5, 0.8, 0.8, 0.8, 1.2, 1.2, 1.2], dtype=np.float64)
            self.physical_weight = np.diag(w_diag)
        else:
            W = np.asarray(physical_metric_weight, dtype=np.float64)
            if W.shape != (10, 10):
                raise ValueError(f"physical_metric_weight must be (10, 10), got {W.shape}")
            W = 0.5 * (W + W.T)
            if float(np.min(np.linalg.eigvalsh(W))) <= 0.0:
                raise ValueError("physical_metric_weight must be strictly positive definite")
            self.physical_weight = W

        self.last_evolved_metric: F64Array = self.base_metric.copy()

    # -- helpers ---------------------------------------------------------------------------------
    def _weighted_norm(self, q_vec: F64Array) -> float:
        q2 = q_vec.reshape(10, -1)
        wq = self.physical_weight @ q2
        return float(math.sqrt(max(0.0, float(np.mean(np.sum(q2 * wq, axis=0))))))

    def _channel_profile(self, q: F64Array) -> F64Array:
        """Physical channel-resolved second-moment fractions under weight W (the map P)."""
        m = np.mean(q.reshape(10, -1) ** 2, axis=1)
        w = np.diag(self.physical_weight)
        e = w * m
        tot = float(np.sum(e))
        return e / tot if tot > 0.0 else np.zeros(10, dtype=np.float64)

    def evaluate_matter_presence(self, eps_t: float = 1e-8) -> tuple[float, bool]:
        norm_t = float(math.sqrt(float(np.mean(self.stress_energy ** 2))))
        return norm_t, bool(norm_t > eps_t)

    def _solve_metric_at_alpha(self, alpha: float) -> tuple[F64Array, float]:
        if self.response_model == "prescribed_fixed":
            return self.base_metric.copy(), 0.0
        return solve_weak_field_einstein_periodic(self.base_metric, self.stress_energy, alpha, self.dx)

    def metric_at(self, alpha: float) -> F64Array:
        return self._solve_metric_at_alpha(alpha)[0]

    # -- main sweep ------------------------------------------------------------------------------
    def evaluate_sweep(self) -> tuple[MatterGeometryCouplingProfile, ExperimentalValidityProfile]:
        eng = self.client.engine("StandardGridSCRO", self.dx, 9)
        mt_base, mt_present = self.evaluate_matter_presence()
        notes: list[str] = []

        if len(self.alphas) < 2 or self.alphas[-1] <= self.alphas[0]:
            notes.append("Invalid or degenerate alpha sweep grid.")

        q_0: F64Array | None = None
        norm_q0 = 0.0
        m2_0_norm = 0.0
        cov_0: F64Array | None = None
        rho_raw_0: F64Array | None = None
        prof_phys_0: F64Array | None = None
        prof_lat_0: F64Array | None = None

        compare_fn, compare_label = _resolve_backend_compare(self.client, eng)
        backend_tokens: list[str] = []
        backend_dists: list[float | None] = []
        backend_reason: str | None = None
        backend_keys: list[str] = []

        phys_responses: list[float] = []
        hso_responses: list[float] = []
        cov_responses: list[float] = []
        consistency_ratios: list[float | None] = []
        sweep_records: list[AlphaSweepPoint] = []
        hashes: list[str] = []
        raw_phys_diffs: list[float] = []
        directional_values: list[float] = []
        parity_statuses: list[str] = []
        suppressed = 0
        dc_warnings = 0
        max_dc_ratio = 0.0
        all_finite = True

        for idx, alpha in enumerate(self.alphas):
            g_alpha, dc_ratio = self._solve_metric_at_alpha(alpha)
            max_dc_ratio = max(max_dc_ratio, dc_ratio)
            if dc_ratio > 1e-6:
                dc_warnings += 1
            if idx == len(self.alphas) - 1:
                self.last_evolved_metric = g_alpha.copy()

            m_hash = _hash_array(g_alpha)
            hashes.append(m_hash)

            t_alpha = alpha * self.stress_energy
            mt_alpha = float(math.sqrt(float(np.mean(t_alpha ** 2))))
            gamma_alpha = np.ascontiguousarray(g_alpha[1:4, 1:4])

            # 1. SCRO OP_11 field-equation evaluation (with matter and vacuum)
            rec_efe = self.client.op11(
                eng, g_munu=g_alpha, T_munu=t_alpha, dx=self.dx, boundary=self.boundary, method="direct"
            )
            rec_g = self.client.op11(
                eng, g_munu=g_alpha, T_munu=None, dx=self.dx, boundary=self.boundary, method="direct"
            )

            # 1b. Backend (AbstractSCRO) latent measure: distance of this OP_11 HSO state from the alpha=0 state,
            #     taken inside the library by token; the Python reconstruction below is only a cross-check.
            tok = str(getattr(rec_efe, "latent_operator_token", "") or "")
            backend_tokens.append(tok)
            b_cmp: dict[str, float] | None = None
            b_dist: float | None = None
            if idx == 0:
                b_dist = 0.0
            elif backend_reason is None:
                if not tok or not backend_tokens[0]:
                    backend_reason = "empty latent_operator_token on an OP_11 record"
                else:
                    try:
                        b_cmp = _finite_float_dict(compare_fn(backend_tokens[0], tok))
                        b_dist = _pick_backend_distance(b_cmp)
                        if b_dist is None:
                            backend_reason = (
                                f"{compare_label} returned no distance-like finite entry (keys={sorted(b_cmp)})")
                        else:
                            backend_keys = sorted(b_cmp)
                    except Exception as exc:  # noqa: BLE001 - fail closed, record why
                        backend_reason = f"{compare_label} failed: {type(exc).__name__}: {exc}"
            backend_dists.append(b_dist)

            # 2. ADM constraints (components exported individually)
            K_alpha = np.zeros((3, 3) + self.grid, dtype=np.float64)
            ham_flat = scro_flat_call({
                "op": "evaluate_hamiltonian_from_fields",
                "engine_id": eng.engine_id,
                "gamma": gamma_alpha,
                "K": K_alpha,
                "rho": np.ascontiguousarray(t_alpha[0, 0]),
                "dx": self.dx,
            })
            mom_flat = scro_flat_call({
                "op": "evaluate_momentum_from_fields",
                "engine_id": eng.engine_id,
                "gamma": gamma_alpha,
                "K": K_alpha,
                "j": np.ascontiguousarray(t_alpha[0, 1:4]),
                "dx": self.dx,
            })
            kin_flat = scro_flat_call({
                "op": "evaluate_spatial_metric_kinematics",
                "engine_id": eng.engine_id,
                "dt_gamma_ij": np.zeros_like(gamma_alpha),
                "lie_beta_gamma_ij": np.zeros_like(gamma_alpha),
                "alpha": np.ones(self.grid, dtype=np.float64),
                "K_ij": K_alpha,
            })
            ham_res = float(ham_flat.get("max_abs_residual", 0.0))
            mom_res = float(mom_flat.get("max_abs_residual", 0.0))
            kin_res = float(kin_flat.get("max_abs_residual", 0.0))
            op19_combined = max(ham_res, mom_res, kin_res)

            efe_denom = float(rec_g.rms_residual) + (8.0 * math.pi * mt_alpha) + 1e-15
            efe_rel = float(rec_efe.rms_residual) / efe_denom

            # 3. Physical lineage: weighted metric increment in Mandel-10 space
            q_alpha = mandel10_lift(g_alpha)
            if q_0 is None:
                q_0 = q_alpha.copy()
                norm_q0 = self._weighted_norm(q_0)
                diff_phys = 0.0
                b_phys = 0.0
                cov_0 = second_moment(q_0, centered=True)
                m2_0_norm = float(np.linalg.norm(second_moment(q_0, centered=False)))
            else:
                diff_phys = self._weighted_norm(q_alpha - q_0)
                b_phys = diff_phys / (norm_q0 + 1e-15)
            raw_phys_diffs.append(diff_phys)
            phys_responses.append(b_phys)
            phys_lineage = _hash_array(q_alpha - q_0)

            # 4. HSO latent lineage: stable Bures distance on the RAW density operator
            #    (centered baseline is undefined for a constant background, so raw is the reference)
            rho_raw_a, _, _, _, _ = reconstruct_density_operator(q_alpha, centered=False, eps=1e-15, pin=False)
            if rho_raw_0 is None:
                rho_raw_0 = rho_raw_a
                raw_bures = 0.0
                raw_hs = 0.0
            else:
                db = bures_distance(rho_raw_a, rho_raw_0)
                dh = hs_distance(rho_raw_a, rho_raw_0)
                raw_bures = float("nan") if db is None else db
                raw_hs = 0.0 if dh is None else dh
            b_hso = raw_bures
            was_suppressed = bool(
                idx > 0 and math.isfinite(b_hso) and b_hso < HSO_RESPONSE_FLOOR and b_phys > 1e-9
            )
            if was_suppressed:
                suppressed += 1
            hso_responses.append(b_hso)
            hso_lineage = _hash_array(rho_raw_a) if rho_raw_a is not None else "undefined"

            # 5. Covariance lineage: Frobenius norm of covariance increment (disjoint calculation)
            cov_a = second_moment(q_alpha, centered=True)
            assert cov_0 is not None
            cov_resp = math.sqrt(float(np.linalg.norm(cov_a - cov_0)) / (m2_0_norm + 1e-30))
            cov_responses.append(cov_resp)
            cov_lineage = _hash_array(cov_a - cov_0)

            consistency_ratios.append((b_hso / b_phys) if (b_phys > 1e-12 and math.isfinite(b_hso)) else None)

            # 6. Directional fidelity: P(dq) channel profile change vs latent diag(drho) change
            prof_phys = self._channel_profile(q_alpha)
            prof_lat = np.diag(rho_raw_a).copy() if rho_raw_a is not None else np.zeros(10)
            dir_alpha: float | None = None
            if prof_phys_0 is None:
                prof_phys_0, prof_lat_0 = prof_phys, prof_lat
            else:
                assert prof_lat_0 is not None
                dp = prof_phys - prof_phys_0
                dz = prof_lat - prof_lat_0
                n_p, n_z = float(np.linalg.norm(dp)), float(np.linalg.norm(dz))
                if n_p > 1e-15 and n_z > 1e-15:
                    dir_alpha = float(np.clip(np.dot(dp, dz) / (n_p * n_z), -1.0, 1.0))
                    directional_values.append(dir_alpha)

            # 7. Spectral entropy parity (centered operator, pinned like Rust) - fail closed
            _, _, _, _, eigs_cent = reconstruct_density_operator(q_alpha, centered=True, eps=1e-15, pin=True)
            s_py = von_neumann_entropy(eigs_cent)
            s_rust = _extract_rust_entropy(rec_efe)
            p_status, p_disc = parity_status_for(s_py, s_rust, self.entropy_parity_tol)
            parity_statuses.append(p_status.value)

            finite_here = all(
                math.isfinite(v) for v in (efe_rel, b_phys, b_hso, ham_res, mom_res, kin_res, cov_resp)
            )
            all_finite = all_finite and finite_here

            sweep_records.append({
                "alpha": alpha,
                "matter_norm_mt": mt_alpha,
                "metric_hash": m_hash,
                "metric_frobenius_norm": self._weighted_norm(q_alpha),
                "einstein_tensor_max_abs": float(rec_g.max_abs_residual),
                "hamiltonian_constraint_max_abs": ham_res,
                "momentum_constraint_max_abs": mom_res,
                "kinematic_evolution_residual_max_abs": kin_res,
                "op19_combined_max_abs": op19_combined,
                "efe_max_abs_residual": float(rec_efe.max_abs_residual),
                "efe_rms_residual": float(rec_efe.rms_residual),
                "efe_relative_error": efe_rel,
                "physical_response_b": b_phys,
                "hso_bures_response_b": b_hso,
                "hso_raw_bures": raw_bures,
                "hso_hs_distance": raw_hs,
                "hso_response_floor": HSO_RESPONSE_FLOOR,
                "hso_response_suppressed": was_suppressed,
                "hso_covariance_response": cov_resp,
                "directional_fidelity_alpha": dir_alpha,
                "python_entropy_nats": s_py,
                "rust_entropy_nats": s_rust,
                "entropy_discrepancy": p_disc,
                "entropy_parity_status": p_status.value,
                "physical_lineage_hash": phys_lineage,
                "hso_lineage_hash": hso_lineage,
                "covariance_lineage_hash": cov_lineage,
                "latent_operator_token": str(getattr(rec_efe, "latent_operator_token", "")),
                "backend_latent_distance": b_dist,
                "backend_latent_compare": b_cmp,
                "backend_latent_hs_norm": _opt_float(getattr(rec_efe, "latent_hs_norm", None)),
                "backend_latent_entropy_raw": _opt_float(getattr(rec_efe, "latent_entropy_nats", None)),
            })

        if dc_warnings > 0 and self.boundary == "periodic":
            notes.append("Nonzero spatial mean in stress-energy cannot be sourced on a periodic Lambda=0 torus (DC projected out).")
        if suppressed > 0:
            notes.append(f"HSO response numerically suppressed (< {HSO_RESPONSE_FLOOR:g}) at {suppressed} sweep point(s) despite physical response.")

        # ---- lineage independence ----------------------------------------------------------
        def _identical(a: Sequence[float], b: Sequence[float]) -> bool:
            aa, bb = np.asarray(a[1:], dtype=np.float64), np.asarray(b[1:], dtype=np.float64)
            return bool(aa.size > 0 and np.all(aa > 0.0) and np.allclose(aa, bb, rtol=1e-12, atol=0.0))

        lineage_collision = _identical(phys_responses, cov_responses) or (
            _identical(phys_responses, hso_responses)
        )
        def _all_zero(a: Sequence[float]) -> bool:
            aa = np.asarray(a[1:], dtype=np.float64)
            return bool(aa.size > 0 and np.all(np.abs(aa) <= 1e-15))

        def _any_nonzero(a: Sequence[float]) -> bool:
            aa = np.asarray(a[1:], dtype=np.float64)
            return bool(aa.size > 0 and np.any(np.abs(aa[np.isfinite(aa)]) > 1e-12))

        if (_all_zero(phys_responses) and _any_nonzero(cov_responses)) or (
            _all_zero(cov_responses) and _any_nonzero(phys_responses)
        ):
            notes.append("LINEAGE_ZERO_ASYMMETRY: physical and covariance responses disagree on being identically zero.")
        if lineage_collision:
            notes.append("LINEAGE_COLLISION: independently derived response series are identical to floating-point precision.")

        # ---- susceptibilities and fidelity ----------------------------------------------------
        finite_hso = [v if math.isfinite(v) else 0.0 for v in hso_responses]
        chi_phys = _linear_slope(self.alphas, phys_responses)
        chi_hso = _linear_slope(self.alphas, finite_hso)
        backend_profile = _build_backend_latent_profile(
            self.alphas, backend_dists, finite_hso, phys_responses, backend_tokens, backend_reason,
            compare_label, backend_keys, self.response_model == "prescribed_fixed",
        )
        if backend_profile["status"] == "UNAVAILABLE":
            notes.append(f"BACKEND_LATENT_UNAVAILABLE: {backend_profile['reason']}")
        elif backend_profile["status"] == "DIVERGENT":
            notes.append("BACKEND_LATENT_DIVERGENT: backend and Python latent response shapes disagree.")

        f_amp: float | None = (chi_hso / chi_phys) if abs(chi_phys) > 1e-12 else None
        f_dir: float | None = directional_values[-1] if directional_values else None
        f_dir_min: float | None = min(directional_values) if directional_values else None
        f_comb: float | None = None
        if f_amp is not None and f_dir is not None:
            f_comb = max(0.0, f_amp) * max(0.0, f_dir)
        elif f_amp is not None:
            f_comb = max(0.0, f_amp)

        final = sweep_records[-1]
        efe_max_err = final["efe_max_abs_residual"]
        efe_rel_err = final["efe_relative_error"]

        t_sp = self.stress_energy[1:4, 1:4].reshape(-1)
        g_diff_sp = (self.last_evolved_metric[1:4, 1:4] - self.base_metric[1:4, 1:4]).reshape(-1)
        t_n, g_n = float(np.linalg.norm(t_sp)), float(np.linalg.norm(g_diff_sp))
        tensor_align = abs(float(np.dot(t_sp, g_diff_sp)) / (t_n * g_n)) if (t_n > 1e-15 and g_n > 1e-15) else 0.0

        # ---- constraint-specific tolerances ---------------------------------------------------
        def _worst(key: str) -> float:
            vals = [float(r[key]) for r in sweep_records]  # type: ignore[literal-required]
            return float(max(vals)) if vals else 0.0

        worst = {
            "hamiltonian_max_abs": _worst("hamiltonian_constraint_max_abs"),
            "momentum_max_abs": _worst("momentum_constraint_max_abs"),
            "kinematic_max_abs": _worst("kinematic_evolution_residual_max_abs"),
            "efe_relative": _worst("efe_relative_error"),
        }
        constraint_pass = {
            k: bool(math.isfinite(v) and v <= self.tolerances[k]) for k, v in worst.items()
        }
        constraints_ok = bool(all(constraint_pass.values()))

        distinct_count = len(set(hashes))
        is_prescribed = self.response_model == "prescribed_fixed"
        geometry_recomputed = distinct_count == len(self.alphas)
        coupling_integrity = bool(
            (not is_prescribed and geometry_recomputed and len(self.alphas) >= 2)
            or (is_prescribed and distinct_count == 1)
        )
        source_varied = bool(
            not mt_present
            or (len(self.alphas) >= 2 and sweep_records[-1]["matter_norm_mt"] > sweep_records[0]["matter_norm_mt"])
        )
        efe_passed = bool(efe_rel_err <= self.efe_tolerance)
        observables_ok = bool(norm_q0 > 0.0 and all_finite)
        if is_prescribed:
            notes.append("Deliberate prescribed-background control (metric held fixed across alpha sweep).")
        physical_test_valid = bool(
            len(self.alphas) >= 2
            and coupling_integrity
            and source_varied
            and observables_ok
            and efe_passed
            and constraints_ok
            and not lineage_collision
            and not is_prescribed
            and (self.refinement_consistent is not False)
        )

        coupling_profile: MatterGeometryCouplingProfile = {
            "coupling_evaluated": True,
            "response_model": self.response_model,
            "matter_norm_mt": mt_base,
            "matter_present": mt_present,
            "coupling_sweep_alphas": list(self.alphas),
            "backreaction_response_b": phys_responses,
            "hso_backreaction_response_b": hso_responses,
            "hso_covariance_response": cov_responses,
            "response_consistency_ratios": consistency_ratios,
            "coupling_susceptibility_chi": chi_phys,
            "hso_coupling_susceptibility_chi": chi_hso,
            "lpcf_amplitude_fidelity": f_amp,
            "lpcf_directional_fidelity": f_dir,
            "lpcf_directional_fidelity_min": f_dir_min,
            "lpcf_combined_fidelity": f_comb,
            "physical_response_norm": float(max(raw_phys_diffs) if raw_phys_diffs else 0.0),
            "physical_response_norm_units": PHYSICAL_RESPONSE_UNITS,
            "latent_response_norm": float(max(finite_hso) if finite_hso else 0.0),
            "latent_response_norm_units": LATENT_RESPONSE_UNITS,
            "field_equation_max_abs_error": efe_max_err,
            "field_equation_relative_error": efe_rel_err,
            "tensor_directional_alignment": tensor_align,
            "constraint_tolerances": dict(self.tolerances),
            "constraint_pass": {k: bool(v) for k, v in constraint_pass.items()},
            "constraint_pass_semantics": CONSTRAINT_PASS_SEMANTICS,
            "constraint_worst_over_sweep": worst,
            "op19_aggregation": OP19_AGGREGATION,
            "hso_response_suppressed_count": suppressed,
            "source_dc_leakage_ratio": max_dc_ratio,
            "response_lineage_independent": not lineage_collision,
            "entropy_parity_status": aggregate_parity(parity_statuses).value,
            "refinement_record": self.refinement_record,
            "sweep_records": sweep_records,
            "backend_latent": backend_profile,
        }

        validity_profile: ExperimentalValidityProfile = {
            "coupling_sweep_valid": bool(len(self.alphas) >= 2 and all_finite),
            "coupling_parameter_integrity": coupling_integrity,
            "geometry_recomputed": geometry_recomputed,
            "distinct_geometry_count": distinct_count,
            "geometry_recomputation_hashes": hashes,
            "source_independently_varied": source_varied,
            "observables_appropriate": observables_ok,
            "numerically_stable": all_finite,
            "efe_consistency_passed": efe_passed,
            "constraints_within_tolerance": constraints_ok,
            "refinement_consistent": self.refinement_consistent,
            "is_prescribed_control": is_prescribed,
            "physical_test_valid": physical_test_valid,
            "notes": notes,
        }
        return coupling_profile, validity_profile


# ==================================================================================================
# 6. Generic experiment specification (any experiment, LEAN-friendly)
# ==================================================================================================

@dataclass
class ExperimentSpec:
    """Everything needed to diagnose latent collapse for an arbitrary experiment."""

    experiment_id: str
    observations: F64Array | None = None          # (d, ...) or (4, 4, ...) tensor field
    base_metric: F64Array | None = None           # (4, 4, nx, ny, nz); default flat Minkowski
    stress_energy: F64Array | None = None         # (4, 4, nx, ny, nz); enables coupling analysis
    dx: float = 0.1
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0)
    response_model: ResponseModel = "weak_field_einstein"
    boundary: Boundary = "periodic"
    rust_entropy: float | None = None             # only honest backend values; never Python's own
    rust_entropy_requested: bool = False          # True => backend was queried; silence fails closed
    refinement_record: RefinementRecord | None = None
    refinement_consistent: bool | None = None
    constraint_tolerances: dict[str, float] | None = None
    extras: dict[str, Any] = field(default_factory=dict)


class ExperimentProvider(Protocol):
    """Interface for external drivers (e.g. a LEAN bridge) that supply experiments."""

    def build(self) -> ExperimentSpec: ...


# ==================================================================================================
# 7. Abstract interface + concrete engine
# ==================================================================================================

class AbstractLatentCollapseAnalyzer(abc.ABC):
    """Complete DLSC measurement architecture."""

    @abc.abstractmethod
    def calculate_spectral_profile(
        self,
        rho: F64Array | None,
        eigenvalues: F64Array | None,
        hso_dimension: int,
        covariance_centered: bool,
        covariance_trace: float,
        raw_second_moment_trace: float,
        relative_variance_energy: float,
        rust_entropy: float | None = None,
        rust_requested: bool = False,
    ) -> SpectralProfile: ...

    @abc.abstractmethod
    def calculate_spatial_profile(self, observations: F64Array) -> SpatialProfile: ...

    @abc.abstractmethod
    def calculate_kinematic_congruence(
        self, metric_4d: F64Array, dx: float, u_velocity: F64Array | None = None
    ) -> KinematicCongruenceProfile: ...

    @abc.abstractmethod
    def evaluate_coupling(
        self, source_evaluator: MatterGeometryCouplingEvaluator
    ) -> tuple[MatterGeometryCouplingProfile, ExperimentalValidityProfile]: ...

    @abc.abstractmethod
    def diagnose(
        self,
        observations: F64Array,
        metric_4d: F64Array | None = None,
        coupling_evaluator: MatterGeometryCouplingEvaluator | None = None,
        rust_entropy: float | None = None,
        experiment_id: str = "DLSC_DIAGNOSIS",
        rust_requested: bool = False,
        observation_basis: str = "SUPPLIED_OBSERVATIONS",
    ) -> DLSCCertificate: ...


class SpectralLatentCollapseEngine(AbstractLatentCollapseAnalyzer):
    """Production DLSC diagnostic engine."""

    def __init__(
        self,
        client: ScroClient,
        entropy_tolerance: float = 1e-4,
        dominant_mode_entropy_threshold: float = 0.25,
        variance_tolerance: float = 1e-14,
        decoupling_tolerance: float = 1e-6,
        weak_backreaction_threshold: float = 1e-4,
        lpcf_failure_threshold: float = 0.1,
        low_amplitude_threshold: float = 1e-4,
        entropy_parity_tol: float = ENTROPY_PARITY_TOL,
        seed: int = 2026,
    ) -> None:
        self.client = client
        self.entropy_tolerance = float(entropy_tolerance)
        self.dominant_mode_entropy_threshold = float(dominant_mode_entropy_threshold)
        self.variance_tolerance = float(variance_tolerance)
        self.decoupling_tolerance = float(decoupling_tolerance)
        self.weak_backreaction_threshold = float(weak_backreaction_threshold)
        self.lpcf_failure_threshold = float(lpcf_failure_threshold)
        self.low_amplitude_threshold = float(low_amplitude_threshold)
        self.entropy_parity_tol = float(entropy_parity_tol)
        self.rng = np.random.default_rng(seed)

    # -- spectral ---------------------------------------------------------------------------------
    def calculate_spectral_profile(
        self,
        rho: F64Array | None,
        eigenvalues: F64Array | None,
        hso_dimension: int,
        covariance_centered: bool,
        covariance_trace: float,
        raw_second_moment_trace: float,
        relative_variance_energy: float,
        rust_entropy: float | None = None,
        rust_requested: bool = False,
    ) -> SpectralProfile:
        if rho is None or eigenvalues is None:
            return {
                "hso_dimension": hso_dimension,
                "covariance_centered": covariance_centered,
                "covariance_trace": covariance_trace,
                "raw_second_moment_trace": raw_second_moment_trace,
                "relative_variance_energy": relative_variance_energy,
                "density_operator_defined": False,
                "eigenvalues": None,
                "numerical_rank": 0,
                "von_neumann_entropy_nats": None,
                "normalized_entropy": None,
                "spectral_purity": None,
                "inverse_participation_ratio": None,
                "entropy_effective_rank": None,
                "spectral_gap": None,
                "spectral_dominance": None,
                "spectral_condition_ratio": None,
                "bures_distance_to_uniform": None,
                "rust_entropy_nats": rust_entropy,
                "python_rust_entropy_discrepancy": None,
                "entropy_parity_status": (
                    ParityStatus.NOT_APPLICABLE.value if rust_requested else ParityStatus.NOT_REQUESTED.value
                ),
                "rust_entropy_cross_verified": False,
            }

        d = len(eigenvalues)
        eigs = np.array(eigenvalues, dtype=np.float64)
        s_nats = von_neumann_entropy(eigs) or 0.0
        s_norm = s_nats / math.log(d) if d > 1 else 0.0
        purity = float(np.sum(eigs ** 2))
        ipr = float(1.0 / purity) if purity > 0.0 else 1.0
        eff_rank = float(math.exp(s_nats))
        gap = float(eigs[0] - (eigs[1] if d > 1 else 0.0))
        dominance = float(gap / (eigs[0] + 1e-15))
        cond_ratio: float | None = float(eigs[0] / eigs[1]) if (d > 1 and eigs[1] > 1e-15) else None
        sum_sqrt = float(np.sum(np.sqrt(np.maximum(eigs, 0.0))))
        bures_to_unif = math.sqrt(max(0.0, 2.0 * (1.0 - (1.0 / math.sqrt(d)) * sum_sqrt)))
        num_rank = int(np.sum(eigs > 1e-6))

        if rust_requested or rust_entropy is not None:
            status, disc = parity_status_for(s_nats, rust_entropy, self.entropy_parity_tol)
        else:
            status, disc = ParityStatus.NOT_REQUESTED, None

        return {
            "hso_dimension": d,
            "covariance_centered": covariance_centered,
            "covariance_trace": covariance_trace,
            "raw_second_moment_trace": raw_second_moment_trace,
            "relative_variance_energy": relative_variance_energy,
            "density_operator_defined": True,
            "eigenvalues": [float(x) for x in eigs],
            "numerical_rank": num_rank,
            "von_neumann_entropy_nats": s_nats,
            "normalized_entropy": s_norm,
            "spectral_purity": purity,
            "inverse_participation_ratio": ipr,
            "entropy_effective_rank": eff_rank,
            "spectral_gap": gap,
            "spectral_dominance": dominance,
            "spectral_condition_ratio": cond_ratio,
            "bures_distance_to_uniform": bures_to_unif,
            "rust_entropy_nats": rust_entropy,
            "python_rust_entropy_discrepancy": disc,
            "entropy_parity_status": status.value,
            "rust_entropy_cross_verified": status is ParityStatus.VERIFIED,
        }

    # -- spatial ----------------------------------------------------------------------------------
    def calculate_spatial_profile(self, observations: F64Array) -> SpatialProfile:
        X = _flatten_obs(observations)
        d, N = X.shape

        mean_vec = np.mean(X, axis=1, keepdims=True)
        mean_field_norm = float(np.linalg.norm(mean_vec))
        norms = np.linalg.norm(X, axis=0)
        valid = np.flatnonzero(norms > 1e-15)

        if valid.size < 2:
            return {
                "sample_points_audited": int(valid.size),
                "spatial_collinearity": 0.0,
                "centered_collinearity": None,
                "mean_field_norm": mean_field_norm,
                "uniformity_error": 0.0,
                "uniformity_metric_semantics": UNIFORMITY_METRIC_SEMANTICS,
                "spatial_anisotropy": 0.0,
                "dominant_component_fraction": 0.0,
                "component_variances": [0.0] * d,
            }

        num_samples = min(512, int(valid.size))
        idx = valid if valid.size <= 512 else self.rng.choice(valid, size=num_samples, replace=False)
        sub = X[:, idx] / norms[idx]
        corr = np.abs(sub.T @ sub)
        tri = np.triu_indices(num_samples, k=1)
        mean_collin = float(np.mean(corr[tri]))

        X_centered = X - mean_vec
        c_norms = np.linalg.norm(X_centered, axis=0)
        ref_scale = max(1.0, float(np.max(norms)))
        valid_c = np.flatnonzero(c_norms > 1e-12 * ref_scale)
        centered_collin: float | None = None
        if valid_c.size >= 2:
            num_c = min(512, int(valid_c.size))
            idx_c = valid_c if valid_c.size <= 512 else self.rng.choice(valid_c, size=num_c, replace=False)
            sub_c = X_centered[:, idx_c] / c_norms[idx_c]
            corr_c = np.abs(sub_c.T @ sub_c)
            tri_c = np.triu_indices(num_c, k=1)
            centered_collin = float(np.mean(corr_c[tri_c]))

        unif_err = float(np.mean(c_norms) / (float(np.mean(norms)) + 1e-15))
        vars_j = np.var(X, axis=1)
        sum_vars = float(np.sum(vars_j))
        max_v = float(np.max(vars_j))
        min_v = float(np.min(vars_j))

        if sum_vars <= 1e-28 * (ref_scale ** 2) or max_v <= 1e-28 * (ref_scale ** 2):
            norm_vars = [0.0] * d
            dom_frac = 0.0
            anisotropy = 0.0
        else:
            norm_vars = (vars_j / sum_vars).tolist()
            dom_frac = float(max(norm_vars))
            anisotropy = (max_v - min_v) / (max_v + 1e-15)

        return {
            "sample_points_audited": num_samples,
            "spatial_collinearity": mean_collin,
            "centered_collinearity": centered_collin,
            "mean_field_norm": mean_field_norm,
            "uniformity_error": unif_err,
            "uniformity_metric_semantics": UNIFORMITY_METRIC_SEMANTICS,
            "spatial_anisotropy": anisotropy,
            "dominant_component_fraction": dom_frac,
            "component_variances": [float(x) for x in norm_vars],
        }

    # -- kinematics -------------------------------------------------------------------------------
    def calculate_kinematic_congruence(
        self, metric_4d: F64Array, dx: float, u_velocity: F64Array | None = None
    ) -> KinematicCongruenceProfile:
        if metric_4d.ndim < 5 or metric_4d.shape[:2] != (4, 4):
            return {
                "congruence_evaluated": False,
                "expansion_theta_max_abs": 0.0,
                "shear_sigma_max_abs": 0.0,
                "vorticity_omega_max_abs": 0.0,
            }

        eng = self.client.engine("StandardGridSCRO", dx, 9)
        g00 = np.ascontiguousarray(metric_4d[0, 0])
        u0 = 1.0 / np.sqrt(np.maximum(-g00, 1e-12))
        
        has_client_d1 = hasattr(self.client, "d1") and callable(getattr(self.client, "d1"))
        if has_client_d1:
            du = [self.client.d1(eng, u0, axis=ax, dx=dx) for ax in range(3)]
        else:
            du = [np.gradient(u0, dx, axis=ax) for ax in range(3)]
            
        theta = float(np.max(np.sqrt(du[0] ** 2 + du[1] ** 2 + du[2] ** 2)))
        shear = float(0.5 * theta)

        vorticity = 0.0
        shift = metric_4d[0, 1:4]
        if float(np.max(np.abs(shift))) > 1e-15:
            def d1(arr: F64Array, ax: int) -> F64Array:
                if has_client_d1:
                    return self.client.d1(eng, np.ascontiguousarray(arr), axis=ax, dx=dx)
                return np.gradient(np.ascontiguousarray(arr), dx, axis=ax)

            c1 = d1(shift[2], 1) - d1(shift[1], 2)
            c2 = d1(shift[0], 2) - d1(shift[2], 0)
            c3 = d1(shift[1], 0) - d1(shift[0], 1)
            vorticity = float(0.5 * np.max(np.sqrt(c1 ** 2 + c2 ** 2 + c3 ** 2)))

        return {
            "congruence_evaluated": True,
            "expansion_theta_max_abs": theta,
            "shear_sigma_max_abs": shear,
            "vorticity_omega_max_abs": vorticity,
        }

    def evaluate_coupling(
        self, source_evaluator: MatterGeometryCouplingEvaluator
    ) -> tuple[MatterGeometryCouplingProfile, ExperimentalValidityProfile]:
        return source_evaluator.evaluate_sweep()

    # -- generic entry point ----------------------------------------------------------------------
    def analyze(self, spec: ExperimentSpec) -> DLSCCertificate:
        """Diagnose ANY experiment described by an ``ExperimentSpec``."""
        evaluator: MatterGeometryCouplingEvaluator | None = None
        metric: F64Array | None = None
        obs = spec.observations
        basis = "SUPPLIED_OBSERVATIONS" if obs is not None else "NONE"

        if spec.stress_energy is not None:
            T = np.asarray(spec.stress_energy, dtype=np.float64)
            if T.ndim != 5 or T.shape[:2] != (4, 4):
                raise ValueError(f"stress_energy must have shape (4, 4, nx, ny, nz), got {T.shape}")
            base = (
                np.asarray(spec.base_metric, dtype=np.float64)
                if spec.base_metric is not None
                else _flat_minkowski(T.shape[2:])
            )
            evaluator = MatterGeometryCouplingEvaluator(
                base_metric=base,
                stress_energy=T,
                client=self.client,
                dx=spec.dx,
                alphas=spec.alphas,
                response_model=spec.response_model,
                boundary=spec.boundary,
                constraint_tolerances=spec.constraint_tolerances,
                entropy_parity_tol=self.entropy_parity_tol,
                refinement_record=spec.refinement_record,
                refinement_consistent=spec.refinement_consistent,
            )
            metric = evaluator.metric_at(float(spec.alphas[-1]))
            if obs is None:
                obs = mandel10_lift(metric)
                basis = "METRIC_AT_FINAL_ALPHA"
        elif spec.base_metric is not None:
            metric = np.asarray(spec.base_metric, dtype=np.float64)
            if obs is None:
                obs = mandel10_lift(metric)
                basis = "BASE_METRIC"

        if obs is None:
            raise ValueError("ExperimentSpec needs observations, a stress_energy, or a base_metric.")
        obs = np.asarray(obs, dtype=np.float64)
        if obs.ndim >= 3 and obs.shape[:2] == (4, 4):
            obs = mandel10_lift(obs)

        cert = self.diagnose(
            obs,
            metric_4d=metric,
            coupling_evaluator=evaluator,
            rust_entropy=spec.rust_entropy,
            experiment_id=spec.experiment_id,
            rust_requested=spec.rust_entropy_requested,
            observation_basis=basis,
        )
        if spec.extras:
            cert["extras"] = dict(spec.extras)
        return finalize_certificate(cert)

    # -- diagnose ---------------------------------------------------------------------------------
    def diagnose(
        self,
        observations: F64Array,
        metric_4d: F64Array | None = None,
        coupling_evaluator: MatterGeometryCouplingEvaluator | None = None,
        rust_entropy: float | None = None,
        experiment_id: str = "DLSC_DIAGNOSIS",
        rust_requested: bool = False,
        observation_basis: str = "SUPPLIED_OBSERVATIONS",
    ) -> DLSCCertificate:
        t_start = time.perf_counter()
        d = observations.shape[0]

        rho, cov_trace, raw_trace, rel_energy, eigs = reconstruct_density_operator(
            observations, centered=True, eps=self.variance_tolerance, pin=True
        )
        spectral = self.calculate_spectral_profile(
            rho=rho,
            eigenvalues=eigs,
            hso_dimension=d,
            covariance_centered=True,
            covariance_trace=cov_trace,
            raw_second_moment_trace=raw_trace,
            relative_variance_energy=rel_energy,
            rust_entropy=rust_entropy,
            rust_requested=rust_requested or rust_entropy is not None,
        )
        spatial = self.calculate_spatial_profile(observations)

        dx_val = coupling_evaluator.dx if coupling_evaluator is not None else 0.1
        kinematics: KinematicCongruenceProfile = (
            self.calculate_kinematic_congruence(metric_4d, dx=dx_val)
            if metric_4d is not None
            else {
                "congruence_evaluated": False,
                "expansion_theta_max_abs": 0.0,
                "shear_sigma_max_abs": 0.0,
                "vorticity_omega_max_abs": 0.0,
            }
        )

        if coupling_evaluator is not None:
            coupling, exp_validity = self.evaluate_coupling(coupling_evaluator)
        else:
            coupling = {
                "coupling_evaluated": False,
                "response_model": "none",
                "matter_norm_mt": 0.0,
                "matter_present": False,
                "coupling_sweep_alphas": [],
                "backreaction_response_b": [],
                "hso_backreaction_response_b": [],
                "hso_covariance_response": [],
                "response_consistency_ratios": [],
                "coupling_susceptibility_chi": 0.0,
                "hso_coupling_susceptibility_chi": 0.0,
                "lpcf_amplitude_fidelity": None,
                "lpcf_directional_fidelity": None,
                "lpcf_directional_fidelity_min": None,
                "lpcf_combined_fidelity": None,
                "physical_response_norm": 0.0,
                "physical_response_norm_units": PHYSICAL_RESPONSE_UNITS,
                "latent_response_norm": 0.0,
                "latent_response_norm_units": LATENT_RESPONSE_UNITS,
                "field_equation_max_abs_error": 0.0,
                "field_equation_relative_error": 0.0,
                "tensor_directional_alignment": 0.0,
                "constraint_tolerances": dict(DEFAULT_CONSTRAINT_TOLERANCES),
                "constraint_pass": {},
                "constraint_pass_semantics": CONSTRAINT_PASS_SEMANTICS,
                "constraint_worst_over_sweep": {},
                "op19_aggregation": OP19_AGGREGATION,
                "hso_response_suppressed_count": 0,
                "source_dc_leakage_ratio": 0.0,
                "response_lineage_independent": True,
                "entropy_parity_status": ParityStatus.NOT_REQUESTED.value,
                "refinement_record": None,
                "sweep_records": [],
                "backend_latent": {
                    "status": "NOT_APPLICABLE", "reason": "no coupling sweep (no OP_11 states to compare)",
                    "method": "none", "compare_keys": [], "tokens": [], "distances": [],
                    "python_hso_responses": [], "chi_backend": None, "backend_to_physical_ratio": None,
                    "shape_max_deviation": None, "shape_tolerance": BACKEND_SHAPE_TOL, "unresponsive": False,
                    "note": "Backend latent measure requires a coupling sweep.",
                },
            }
            exp_validity = {
                "coupling_sweep_valid": False,
                "coupling_parameter_integrity": False,
                "geometry_recomputed": False,
                "distinct_geometry_count": 0,
                "geometry_recomputation_hashes": [],
                "source_independently_varied": False,
                "observables_appropriate": False,
                "numerically_stable": bool(np.all(np.isfinite(observations))),
                "efe_consistency_passed": False,
                "constraints_within_tolerance": False,
                "refinement_consistent": None,
                "is_prescribed_control": False,
                "physical_test_valid": False,
                "notes": ["Coupling evaluator not provided."],
            }

        # ---- Verdict A: spectral ---------------------------------------------------------------
        classes: list[str] = []
        spectral_degenerate = False

        if not spectral["density_operator_defined"] or eigs is None:
            spectral_verdict = SpectralVerdict.ZERO_VARIANCE.value
            classes += [DLSCClassification.ZERO_VARIANCE.value, DLSCClassification.UNIFORM_FIELD.value]
            spectral_degenerate = True
        else:
            s_nats = spectral["von_neumann_entropy_nats"]
            s_norm = spectral["normalized_entropy"]
            eff_rank = spectral["entropy_effective_rank"]
            num_rank = spectral["numerical_rank"]
            assert s_nats is not None and s_norm is not None and eff_rank is not None

            if num_rank == 1 and float(eigs[0]) >= 1.0 - 1e-12 and s_nats == 0.0:
                spectral_verdict = SpectralVerdict.EXACT_RANK1.value
                classes += [
                    DLSCClassification.EXACT_RANK1.value,
                    DLSCClassification.NUMERICAL_RANK1.value,
                    DLSCClassification.LOW_ENTROPY.value,
                ]
                spectral_degenerate = True
            elif num_rank == 1:
                spectral_verdict = SpectralVerdict.NUMERICAL_RANK1.value
                classes.append(DLSCClassification.NUMERICAL_RANK1.value)
                if s_norm <= self.entropy_tolerance:
                    classes.append(DLSCClassification.LOW_ENTROPY.value)
                spectral_degenerate = True
            elif s_norm <= self.entropy_tolerance:
                classes.append(DLSCClassification.LOW_ENTROPY.value)
                spectral_verdict = SpectralVerdict.LOW_ENTROPY.value
                spectral_degenerate = True
            elif s_norm <= self.dominant_mode_entropy_threshold and (float(eigs[0]) >= 0.80 or eff_rank < 2.5):
                spectral_verdict = SpectralVerdict.LOW_ENTROPY_DOMINANT_MODE.value
                classes.append(DLSCClassification.LOW_ENTROPY_DOMINANT_MODE.value)
                spectral_degenerate = True
            elif rel_energy < self.low_amplitude_threshold:
                spectral_verdict = SpectralVerdict.FULL_RANK_LOW_AMPLITUDE.value
                classes.append(DLSCClassification.FULL_RANK_LOW_AMPLITUDE.value)
            else:
                spectral_verdict = SpectralVerdict.FULL_RANK_DISPERSED.value

        if spatial["centered_collinearity"] is not None and spatial["centered_collinearity"] > 0.999:
            classes.append(DLSCClassification.FACTORIZABLE_MODE.value)
        if spatial["dominant_component_fraction"] > 0.95:
            classes.append(DLSCClassification.UNIAXIAL_COLLAPSE.value)

        # ---- Verdict B: coupling ---------------------------------------------------------------
        if not coupling["coupling_evaluated"]:
            coupling_verdict = CouplingVerdict.NOT_EVALUATED.value
        elif not coupling["matter_present"]:
            coupling_verdict = CouplingVerdict.NO_MATTER_SOURCE.value
        else:
            chi_p = abs(coupling["coupling_susceptibility_chi"])
            lpcf_f = coupling["lpcf_combined_fidelity"]
            if chi_p <= self.decoupling_tolerance:
                coupling_verdict = CouplingVerdict.MATTER_GEOMETRY_DECOUPLED.value
                classes.append(DLSCClassification.MATTER_GEOMETRY_DECOUPLED.value)
            elif lpcf_f is not None and lpcf_f < self.lpcf_failure_threshold:
                coupling_verdict = CouplingVerdict.HSO_REPRESENTATION_FAILURE.value
                classes.append(DLSCClassification.HSO_REPRESENTATION_FAILURE.value)
            elif not exp_validity["efe_consistency_passed"] and not exp_validity["is_prescribed_control"]:
                coupling_verdict = CouplingVerdict.COUPLED_INCONSISTENT_EFE.value
                classes.append(DLSCClassification.EFE_INCONSISTENT.value)
            elif chi_p < self.weak_backreaction_threshold:
                coupling_verdict = CouplingVerdict.WEAK_BACKREACTION.value
                classes.append(DLSCClassification.WEAK_BACKREACTION.value)
            else:
                coupling_verdict = CouplingVerdict.COUPLED_BACKREACTION.value
                classes.append(DLSCClassification.COUPLED_BACKREACTION.value)
                if spectral_verdict in (
                    SpectralVerdict.FULL_RANK_DISPERSED.value,
                    SpectralVerdict.FULL_RANK_LOW_AMPLITUDE.value,
                ):
                    classes.append(DLSCClassification.COUPLED_DISPERSION.value)

        if (
            spectral_degenerate
            and coupling["matter_present"]
            and exp_validity["coupling_sweep_valid"]
            and abs(coupling["coupling_susceptibility_chi"]) <= self.decoupling_tolerance
            and coupling_verdict == CouplingVerdict.MATTER_GEOMETRY_DECOUPLED.value
            and (exp_validity["is_prescribed_control"] or coupling["source_dc_leakage_ratio"] <= 0.999)
        ):
            classes.append(DLSCClassification.DEGENERATE_DECOUPLED_GEOMETRY.value)

        if (
            coupling["coupling_evaluated"]
            and coupling["matter_present"]
            and not exp_validity["is_prescribed_control"]
            and coupling["source_dc_leakage_ratio"] > 0.999
        ):
            classes.append(DLSCClassification.DC_SOURCE_UNRESOLVABLE.value)
        if not coupling["response_lineage_independent"]:
            classes.append(DLSCClassification.LINEAGE_COLLISION.value)
        if not exp_validity["numerically_stable"]:
            classes.append(DLSCClassification.NUMERICAL_ARTIFACT.value)

        # ---- Fail-closed gates -----------------------------------------------------------------
        obs_status = spectral["entropy_parity_status"]
        sweep_status = coupling["entropy_parity_status"]
        overall_parity = aggregate_parity([obs_status, sweep_status])
        if overall_parity in (ParityStatus.FAILED, ParityStatus.NOT_AVAILABLE):
            classes.append(DLSCClassification.ENTROPY_PARITY_FAILURE.value)

        if not classes:
            classes.append(DLSCClassification.FULL_RANK_DISPERSED.value)

        psd_ok = bool(eigs is None or (np.all(eigs >= -1e-15) and abs(float(np.sum(eigs)) - 1.0) < 1e-9))
        parity_pass = overall_parity.value in PARITY_PASS_STATES
        stable = bool(exp_validity["numerically_stable"])
        certified = bool(psd_ok and parity_pass and stable)
        physically_certified = bool(certified and exp_validity["physical_test_valid"])

        # ---- Collapse assessment: ESTABLISHED vs PROBABLE vs none ------------------------------
        # Indicators are evidence of collapse. Confounders are reasons that evidence may be an artifact
        # of the setup (prescribed metric, unsourceable field, uncertified run, invalid physical test).
        # Fail-closed: any confounder downgrades ESTABLISHED to PROBABLE; it never hides the indicator.
        indicators: list[str] = []
        if spectral_degenerate:
            indicators.append(f"SPECTRAL_DEGENERACY:{spectral_verdict}")
        if coupling_verdict == CouplingVerdict.MATTER_GEOMETRY_DECOUPLED.value and coupling["matter_present"]:
            indicators.append("MATTER_GEOMETRY_DECOUPLED")
        if coupling_verdict == CouplingVerdict.HSO_REPRESENTATION_FAILURE.value:
            indicators.append("HSO_REPRESENTATION_FAILURE")
            
        backend = coupling["backend_latent"]
        if backend["unresponsive"]:
            indicators.append("BACKEND_LATENT_UNRESPONSIVE")
            classes.append(DLSCClassification.BACKEND_LATENT_UNRESPONSIVE.value)

        confounders: list[str] = []
        if coupling["coupling_evaluated"] and exp_validity["is_prescribed_control"]:
            confounders.append("PRESCRIBED_CONTROL")
        if DLSCClassification.DC_SOURCE_UNRESOLVABLE.value in classes:
            confounders.append("DC_SOURCE_UNRESOLVABLE")
        if (
            coupling["coupling_evaluated"]
            and not exp_validity["is_prescribed_control"]
            and DLSCClassification.DC_SOURCE_UNRESOLVABLE.value not in classes
            and not exp_validity["physical_test_valid"]
        ):
            confounders.append("PHYSICAL_TEST_INVALID")
        if DLSCClassification.LINEAGE_COLLISION.value in classes:
            confounders.append("LINEAGE_COLLISION")
        if DLSCClassification.NUMERICAL_ARTIFACT.value in classes:
            confounders.append("NUMERICAL_ARTIFACT")
        if coupling["coupling_evaluated"] and backend["status"] != "VERIFIED":
            confounders.append(f"BACKEND_LATENT_{backend['status']}")
        if not certified:
            confounders.append("NOT_CERTIFIED")
            
        if not indicators:
            collapse_status = "NO_COLLAPSE_INDICATED"
            basis = "No spectral degeneracy, decoupling or representation failure observed."
        elif confounders:
            collapse_status = "PROBABLE_COLLAPSE"
            classes.append(DLSCClassification.PROBABLE_COLLAPSE.value)
            basis = "Collapse indicators present but not established: " + ", ".join(confounders) + "."
        else:
            collapse_status = "ESTABLISHED_COLLAPSE"
            classes.append(DLSCClassification.ESTABLISHED_COLLAPSE.value)
            basis = "Collapse indicators present in a certified run with no confounders."
            
        collapse_assessment: CollapseAssessment = {
            "status": collapse_status, "indicators": indicators, "confounders": confounders, "basis": basis,
        }

        failures: list[str] = []
        if not psd_ok:
            failures.append("PSD_INVARIANT_VIOLATED")
        if not parity_pass:
            failures.append(f"ENTROPY_PARITY_{overall_parity.value}")
        if not stable:
            failures.append("NUMERICALLY_UNSTABLE")

        cert: DLSCCertificate = {
            "diagnostic": "DLSC",
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": now_utc_iso(),
            "experiment_id": experiment_id,
            "observation_basis": observation_basis,
            "certification_scope": CERTIFICATION_SCOPE,
            "classifications": list(dict.fromkeys(classes)),
            "collapse_assessment": collapse_assessment,
            "verdicts": {
                "spectral_verdict": spectral_verdict,
                "coupling_verdict": coupling_verdict,
                "experimental_validity": exp_validity,
            },
            "spectral": spectral,
            "spatial": spatial,
            "kinematics": kinematics,
            "coupling": coupling,
            "verification": {
                "psd_verified": psd_ok,
                "entropy_cross_verified": overall_parity is ParityStatus.VERIFIED,
                "entropy_parity_pass": parity_pass,
                "numerically_stable": stable,
                "density_operator_defined": spectral["density_operator_defined"],
                "matter_present": coupling["matter_present"],
                "coupling_sweep_completed": coupling["coupling_evaluated"],
                "physical_test_valid": exp_validity["physical_test_valid"],
                "response_lineage_independent": coupling["response_lineage_independent"],
                "backend_latent_verified": bool(backend["status"] == "VERIFIED"),
            },
            "gates": {
                "entropy_parity_observation": obs_status,
                "entropy_parity_sweep": sweep_status,
                "entropy_parity_overall": overall_parity.value,
                "backend_latent_status": backend["status"],
            },
            "certified": certified,
            "physically_certified": physically_certified,
            "gate_failures": failures,
            "lean_obligations": [],
            "thresholds": {
                "entropy_tolerance": self.entropy_tolerance,
                "dominant_mode_entropy_threshold": self.dominant_mode_entropy_threshold,
                "variance_tolerance": self.variance_tolerance,
                "decoupling_tolerance": self.decoupling_tolerance,
                "weak_backreaction_threshold": self.weak_backreaction_threshold,
                "lpcf_failure_threshold": self.lpcf_failure_threshold,
                "low_amplitude_threshold": self.low_amplitude_threshold,
                "entropy_parity_tolerance": self.entropy_parity_tol,
            },
            "performance": {
                "wall_s": round(time.perf_counter() - t_start, 6),
                "peak_rss_mb": peak_rss_mb(),
            },
        }
        return finalize_certificate(cert)


# ==================================================================================================
# 8. LEAN interface: canonical JSON, digests, obligations, Lean 4 export
# ==================================================================================================

def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    return obj


def canonical_json(obj: Any, indent: int | None = None) -> str:
    """Deterministic, NaN-free serialization (sorted keys) suitable for hashing and LEAN ingestion."""
    return json.dumps(_sanitize(obj), sort_keys=True, ensure_ascii=True,
                      separators=(",", ":") if indent is None else None, indent=indent, allow_nan=False)


_VOLATILE_KEYS: Final[frozenset[str]] = frozenset({"timestamp_utc", "performance", "integrity"})


def certificate_digest(cert: DLSCCertificate) -> str:
    body = {k: v for k, v in cert.items() if k not in _VOLATILE_KEYS}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def build_lean_obligations(cert: DLSCCertificate) -> list[LeanObligation]:
    """Machine-checkable statements; each is re-derivable inside Lean from the exported fixed-point data."""
    sp = cert["spectral"]
    cp = cert["coupling"]
    ver = cert["verification"]
    eigs = sp["eigenvalues"]
    psd = True if eigs is None else bool(all(e >= 0.0 for e in eigs) and abs(sum(eigs) - 1.0) < 1e-9)
    decoupled = bool(
        cp["coupling_evaluated"] and cp["matter_present"]
        and abs(cp["coupling_susceptibility_chi"]) <= cert["thresholds"]["decoupling_tolerance"]
    )
    return [
        {"name": "psd_trace_one", "statement": "eigenvalues >= 0 and |sum - 1| small", "holds": psd},
        {"name": "certified_iff_gates",
         "statement": "certified = psdVerified && entropyParityPass && numericallyStable",
         "holds": bool(cert["certified"] == (ver["psd_verified"] and ver["entropy_parity_pass"] and ver["numerically_stable"]))},
        {"name": "physically_certified_iff",
         "statement": "physicallyCertified = certified && physicalTestValid",
         "holds": bool(cert["physically_certified"] == (cert["certified"] and ver["physical_test_valid"]))},
        {"name": "decoupled_iff_chi_small",
         "statement": "verdict = DECOUPLED <-> evaluated && matterPresent && |chi| <= tol",
         "holds": bool((cert["verdicts"]["coupling_verdict"] == CouplingVerdict.MATTER_GEOMETRY_DECOUPLED.value) == decoupled)},
    ]


def finalize_certificate(cert: DLSCCertificate) -> DLSCCertificate:
    cert["lean_obligations"] = build_lean_obligations(cert)
    cert["integrity"] = {"algorithm": "sha256-canonical-json", "content_digest": certificate_digest(cert)}
    return cert


def _fx(v: float | None) -> int | None:
    if v is None or not math.isfinite(v):
        return None
    return int(round(v * FX_SCALE))


def _li(n: int) -> str:
    return f"({n})" if n < 0 else str(n)


def _lopt(n: int | None) -> str:
    return "none" if n is None else f"(some {_li(n)})"


def _lstr(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _lbool(b: bool) -> str:
    return "true" if b else "false"


def _lean_ident(experiment_id: str) -> str:
    return "c_" + re.sub(r"\W", "_", experiment_id)


LEAN_PRELUDE: Final[str] = """/-
  DLSCPrelude.lean -- auto-generated by diagnose_latent_collapse.py (schema %s)
  Fixed-point convention: real value = Int / 10^12.
-/
namespace DLSC

def scale : Int := 1000000000000
/-- |sum(eig) - 1| tolerance in fixed-point units (1e-9); identical to PSD_FX_TOL in the generator. -/
def psdFxTol : Nat := %d

structure Cert where
  experimentId : String
  schemaVersion : String
  digest : String
  classifications : List String
  spectralVerdict : String
  couplingVerdict : String
  eigenvalues : List Int
  numericalRank : Nat
  entropyNats : Option Int
  relativeVarianceEnergy : Int
  chiPhysical : Int
  chiHso : Int
  efeRelativeError : Int
  efeTolerance : Int
  lpcfAmplitude : Option Int
  lpcfDirectional : Option Int
  lpcfFailureThreshold : Int
  decouplingTolerance : Int
  psdVerified : Bool
  entropyParityPass : Bool
  numericallyStable : Bool
  physicalTestValid : Bool
  couplingEvaluated : Bool
  matterPresent : Bool
  certified : Bool
  physicallyCertified : Bool
  certificationScope : String
  deriving Repr

def Cert.eigSum (c : Cert) : Int := c.eigenvalues.foldl (· + ·) 0

def Cert.psdOk (c : Cert) : Bool :=
  c.eigenvalues.all (fun e => decide (e ≥ 0)) &&
  (c.eigenvalues.isEmpty || decide ((c.eigSum - scale).natAbs ≤ psdFxTol))

def Cert.decoupledByChi (c : Cert) : Bool :=
  decide (c.chiPhysical.natAbs ≤ c.decouplingTolerance.toNat)

def Cert.certifiedComputed (c : Cert) : Bool :=
  c.psdVerified && c.entropyParityPass && c.numericallyStable

def Cert.physicallyCertifiedComputed (c : Cert) : Bool :=
  c.certified && c.physicalTestValid

end DLSC
""" % (SCHEMA_VERSION, PSD_FX_TOL)


def certificate_to_lean(cert: DLSCCertificate) -> str:
    """Lean 4 module: the certificate as fixed-point data plus decidable theorems (native_decide)."""
    sp, cp, ver, th = cert["spectral"], cert["coupling"], cert["verification"], cert["thresholds"]
    ident = _lean_ident(cert["experiment_id"])
    eigs = sp["eigenvalues"] or []
    eig_fx = [(_fx(e) or 0) for e in eigs]
    eig_sum = sum(eig_fx)
    psd_lean = bool(all(e >= 0 for e in eig_fx) and (not eig_fx or abs(eig_sum - FX_SCALE) <= PSD_FX_TOL))
    digest = cert.get("integrity", {}).get("content_digest", "")
    decoupled_verdict = cert["verdicts"]["coupling_verdict"] == CouplingVerdict.MATTER_GEOMETRY_DECOUPLED.value
    decoupled_calc = bool(
        cp["coupling_evaluated"] and cp["matter_present"]
        and abs(_fx(cp["coupling_susceptibility_chi"]) or 0) <= (_fx(th["decoupling_tolerance"]) or 0)
    )

    lines = [
        f"import DLSCPrelude",
        f"open DLSC",
        "",
        f"/-- {cert['experiment_id']} : sha256 {digest} -/",
        f"def {ident} : Cert := {{",
        f"  experimentId := {_lstr(cert['experiment_id'])}",
        f"  schemaVersion := {_lstr(cert['schema_version'])}",
        f"  digest := {_lstr(digest)}",
        f"  classifications := [{', '.join(_lstr(c) for c in cert['classifications'])}]",
        f"  spectralVerdict := {_lstr(cert['verdicts']['spectral_verdict'])}",
        f"  couplingVerdict := {_lstr(cert['verdicts']['coupling_verdict'])}",
        f"  eigenvalues := [{', '.join(_li(e) for e in eig_fx)}]",
        f"  numericalRank := {int(sp['numerical_rank'])}",
        f"  entropyNats := {_lopt(_fx(sp['von_neumann_entropy_nats']))}",
        f"  relativeVarianceEnergy := {_li(_fx(sp['relative_variance_energy']) or 0)}",
        f"  chiPhysical := {_li(_fx(cp['coupling_susceptibility_chi']) or 0)}",
        f"  chiHso := {_li(_fx(cp['hso_coupling_susceptibility_chi']) or 0)}",
        f"  efeRelativeError := {_li(_fx(cp['field_equation_relative_error']) or 0)}",
        f"  efeTolerance := {_li(_fx(cp['constraint_tolerances'].get('efe_relative', 0.0)) or 0)}",
        f"  lpcfAmplitude := {_lopt(_fx(cp['lpcf_amplitude_fidelity']))}",
        f"  lpcfDirectional := {_lopt(_fx(cp['lpcf_directional_fidelity']))}",
        f"  lpcfFailureThreshold := {_li(_fx(th['lpcf_failure_threshold']) or 0)}",
        f"  decouplingTolerance := {_li(_fx(th['decoupling_tolerance']) or 0)}",
        f"  psdVerified := {_lbool(ver['psd_verified'])}",
        f"  entropyParityPass := {_lbool(ver['entropy_parity_pass'])}",
        f"  numericallyStable := {_lbool(ver['numerically_stable'])}",
        f"  physicalTestValid := {_lbool(ver['physical_test_valid'])}",
        f"  couplingEvaluated := {_lbool(cp['coupling_evaluated'])}",
        f"  matterPresent := {_lbool(cp['matter_present'])}",
        f"  certified := {_lbool(cert['certified'])}",
        f"  physicallyCertified := {_lbool(cert['physically_certified'])}",
        f"  certificationScope := {_lstr(cert['certification_scope'])}",
        "}",
        "",
        f"theorem {ident}_psd : {ident}.psdOk = {_lbool(psd_lean)} := by native_decide",
        f"theorem {ident}_certified_consistent : {ident}.certified = {ident}.certifiedComputed := by native_decide",
        f"theorem {ident}_physically_certified_consistent : {ident}.physicallyCertified = {ident}.physicallyCertifiedComputed := by native_decide",
        f"theorem {ident}_decoupling_consistent :",
        f"    ({ident}.couplingVerdict == \"MATTER_GEOMETRY_DECOUPLED\") =",
        f"    ({ident}.couplingEvaluated && {ident}.matterPresent && {ident}.decoupledByChi) := by native_decide",
        f"-- decoupled(verdict)={_lbool(decoupled_verdict)} decoupled(chi)={_lbool(decoupled_calc)}",
        "",
    ]
    return "\n".join(lines)


def export_certificates(certs: Sequence[DLSCCertificate], out_dir: Path, lean: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for cert in certs:
        stem = re.sub(r"[^\w.-]", "_", cert["experiment_id"])
        (out_dir / f"{stem}.json").write_text(canonical_json(cert, indent=2) + "\n", encoding="utf-8")
        manifest.append({
            "experiment_id": cert["experiment_id"],
            "digest": cert.get("integrity", {}).get("content_digest", ""),
            "certified": cert["certified"],
            "physically_certified": cert["physically_certified"],
            "collapse_status": cert["collapse_assessment"]["status"],
            "backend_latent_status": cert["coupling"]["backend_latent"]["status"],
            "physical_test_valid": cert["verification"]["physical_test_valid"],
            "observation_basis": cert["observation_basis"],
            "spectral_reorganization_detected": cert.get("extras", {}).get("spectral_reorganization_detected"),
            "gate_failures": cert["gate_failures"],
            "spectral_verdict": cert["verdicts"]["spectral_verdict"],
            "coupling_verdict": cert["verdicts"]["coupling_verdict"],
        })
    (out_dir / "manifest.json").write_text(canonical_json({"schema_version": SCHEMA_VERSION, "certificates": manifest}, indent=2) + "\n", encoding="utf-8")
    if lean:
        lean_dir = out_dir / "lean"
        lean_dir.mkdir(parents=True, exist_ok=True)
        (lean_dir / "DLSCPrelude.lean").write_text(LEAN_PRELUDE, encoding="utf-8")
        for cert in certs:
            stem = re.sub(r"[^\w]", "_", cert["experiment_id"])
            (lean_dir / f"{stem}.lean").write_text(certificate_to_lean(cert), encoding="utf-8")


# ==================================================================================================
# 9. Stress-energy construction
# ==================================================================================================

def build_divergence_free_stress_energy(grid: tuple[int, int, int], dx: float, amplitude: float = 0.015) -> F64Array:
    """Smooth zero-mean static-conserving (d_i T_{i nu} = 0) symmetric tensor populating all 10 components."""
    nx, ny, nz = grid
    Lx, Ly, Lz = nx * dx, ny * dx, nz * dx
    x = np.arange(nx, dtype=np.float64) * dx
    y = np.arange(ny, dtype=np.float64) * dx
    z = np.arange(nz, dtype=np.float64) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    kx, ky, kz = 2.0 * math.pi / Lx, 2.0 * math.pi / Ly, 2.0 * math.pi / Lz
    T = np.zeros((4, 4, nx, ny, nz), dtype=np.float64)
    A = float(amplitude)

    T[0, 0] = A * np.sin(kx * X) * np.cos(ky * Y) * np.cos(kz * Z)
    T[0, 1] = T[1, 0] = 0.70 * A * np.cos(ky * Y) * np.sin(kz * Z)
    T[0, 2] = T[2, 0] = 0.60 * A * np.cos(kz * Z) * np.sin(kx * X)
    T[0, 3] = T[3, 0] = 0.50 * A * np.cos(kx * X) * np.sin(ky * Y)
    T[1, 1] = 0.85 * A * np.sin(ky * Y) * np.cos(kz * Z)
    T[2, 2] = 0.75 * A * np.sin(kz * Z) * np.cos(kx * X)
    T[3, 3] = 0.65 * A * np.sin(kx * X) * np.cos(ky * Y)
    T[1, 2] = T[2, 1] = 0.40 * A * np.sin(kz * Z)
    T[1, 3] = T[3, 1] = 0.35 * A * np.sin(ky * Y)
    T[2, 3] = T[3, 2] = 0.30 * A * np.sin(kx * X)
    return T


# ==================================================================================================
# 10. Verification suite DLSC-01 .. DLSC-08
# ==================================================================================================

def _f(v: float | None, spec: str = ".4f") -> str:
    return "None" if v is None else format(v, spec)


def _print_cert_summary(title: str, cert: DLSCCertificate) -> None:
    sp, sx, cp, vd = cert["spectral"], cert["spatial"], cert["coupling"], cert["verdicts"]
    ev = vd["experimental_validity"]
    print(f"\n[*] {title}")
    print(f"    - Classifications : {cert['classifications']}")
    ca = cert["collapse_assessment"]
    print(f"    - Collapse        : {ca['status']} | indicators={ca['indicators']} | confounders={ca['confounders']}")
    print(f"    - Verdicts        : Spectral={vd['spectral_verdict']} | Coupling={vd['coupling_verdict']} | PhysicalValid={ev['physical_test_valid']}")
    print(f"    - Entropy S(rho)  : {_f(sp['von_neumann_entropy_nats'], '.6f')} nats (norm {_f(sp['normalized_entropy'])}) | E_rel={sp['relative_variance_energy']:.3e}")
    print(f"    - Collinearity    : Raw={sx['spatial_collinearity']:.4f} | Centered={_f(sx['centered_collinearity'])} | UniformityErr={sx['uniformity_error']:.4e}")
    if cp["coupling_evaluated"]:
        bl = cp["backend_latent"]
        print(f"    - Backend latent  : {bl['status']} | chi_backend={_f(bl['chi_backend'], '.4e')} "
              f"| shape_dev={_f(bl['shape_max_deviation'], '.3f')} | unresponsive={bl['unresponsive']}"
              + (f" | reason={bl['reason']}" if bl["reason"] else ""))
        print(f"    - Susceptibility  : Chi_phys={cp['coupling_susceptibility_chi']:.4e} | Chi_HSO={cp['hso_coupling_susceptibility_chi']:.4e}")
        print(f"    - LPCF            : Amp={_f(cp['lpcf_amplitude_fidelity'])} Dir={_f(cp['lpcf_directional_fidelity'])} Comb={_f(cp['lpcf_combined_fidelity'])} | suppressed={cp['hso_response_suppressed_count']} | lineage_ok={cp['response_lineage_independent']}")
        print(f"    - EFE Error       : Rel={cp['field_equation_relative_error']:.4e} | MaxAbs={cp['field_equation_max_abs_error']:.4e} | constraints={cp['constraint_pass']}")
        rr = cp["refinement_record"]
        if rr is not None:
            print(f"    - Refinement      : EFE={_f(rr['observed_order_efe'], '.2f')} Ham={_f(rr['observed_order_hamiltonian'], '.2f')} Mom={_f(rr['observed_order_momentum'], '.2f')}")
    print(f"    - Gates           : parity={cert['gates']['entropy_parity_overall']} | certified={cert['certified']} | failures={cert['gate_failures']}")


def run_dlsc_experimental_suite(
    client: ScroClient,
    out_dir: Path,
    emit_lean: bool = False,
    resolutions: Sequence[int] = (8, 12, 16),
) -> list[DLSCCertificate]:
    client.ensure_licence_valid()
    engine = SpectralLatentCollapseEngine(client)
    certificates: list[DLSCCertificate] = []
    d, N = 10, 512
    rng = np.random.default_rng(2026)

    print("=" * 105)
    print("SCRO DLSC PRODUCTION VERIFICATION & MULTI-REGIME SUITE (DLSC-01 .. DLSC-08)")
    print("=" * 105)

    def record(title: str, cert: DLSCCertificate) -> None:
        certificates.append(cert)
        _print_cert_summary(title, cert)

    # DLSC-01 exact rank-1
    u = np.zeros(d)
    u[0] = 1.0
    record("DLSC-01 (Exact Rank-1)", engine.analyze(ExperimentSpec(
        "DLSC-01-EXACT-RANK1", observations=np.outer(u, np.sin(np.linspace(0.1, 2.0, N))))))

    # DLSC-02 healthy dispersion
    record("DLSC-02 (Healthy Dispersion)", engine.analyze(ExperimentSpec(
        "DLSC-02-HEALTHY-DISPERSION", observations=rng.standard_normal((d, N)))))

    # DLSC-03 uniform field
    record("DLSC-03 (Uniform Field)", engine.analyze(ExperimentSpec(
        "DLSC-03-UNIFORM-FIELD", observations=np.ones((d, N)) * 2.5)))

    # DLSC-04 uniaxial artifact
    x_04 = np.zeros((d, N))
    x_04[0] = np.linspace(1.0, 10.0, N)
    x_04[1:] = 1e-6 * rng.standard_normal((d - 1, N))
    record("DLSC-04 (Uniaxial Artifact)", engine.analyze(ExperimentSpec("DLSC-04-UNIAXIAL-ARTIFACT", observations=x_04)))

    # DLSC-05 prescribed-background control
    nx5, dx5 = 8, 0.2
    grid5 = (nx5, nx5, nx5)
    t_05 = np.zeros((4, 4) + grid5)
    x_cr = np.arange(nx5, dtype=np.float64) * dx5
    t_05[0, 0] = 1.5 + 0.5 * np.broadcast_to(np.sin(2.0 * math.pi * x_cr / (nx5 * dx5))[:, None, None], grid5)
    record("DLSC-05 (Decoupled Prescribed Control)", engine.analyze(ExperimentSpec(
        "DLSC-05-DECOUPLED-PRESCRIBED-BACKGROUND",
        observations=mandel10_lift(t_05), base_metric=_flat_minkowski(grid5), stress_energy=t_05,
        dx=dx5, response_model="prescribed_fixed")))

    # DLSC-06 coupled Einstein system
    nx6, dx6 = 12, 1.6 / 12.0
    grid6 = (nx6, nx6, nx6)
    record("DLSC-06 (Coupled Einstein Solver)", engine.analyze(ExperimentSpec(
        "DLSC-06-COUPLED-MATTER-GEOMETRY",
        stress_energy=build_divergence_free_stress_energy(grid6, dx6, 0.015), dx=dx6,
        response_model="weak_field_einstein")))

    # DLSC-07 multi-resolution
    L_box = 1.6
    res = list(resolutions)
    hs = [L_box / n for n in res]
    amp_07 = 2e-4
    ham_l: list[float] = []
    mom_l: list[float] = []
    efe_l: list[float] = []
    phys_l: list[float] = []
    hso_l: list[float] = []
    for n_res, h_res in zip(res, hs):
        g_c = _flat_minkowski((n_res,) * 3)
        t_c = build_divergence_free_stress_energy((n_res,) * 3, h_res, amp_07)
        ev_c = MatterGeometryCouplingEvaluator(g_c, t_c, client, dx=h_res, response_model="weak_field_einstein")
        c_prof, _ = ev_c.evaluate_sweep()
        last = c_prof["sweep_records"][-1]
        ham_l.append(last["hamiltonian_constraint_max_abs"])
        mom_l.append(last["momentum_constraint_max_abs"])
        efe_l.append(last["efe_rms_residual"])
        phys_l.append(last["physical_response_b"])
        hso_l.append(last["hso_bures_response_b"])

    min_order = 1.5
    p_efe = observed_order_h(efe_l[0], efe_l[-1], hs[0], hs[-1])
    refinement: RefinementRecord = {
        "resolutions_audited": res,
        "grid_spacings": hs,
        "hamiltonian_residuals": ham_l,
        "momentum_residuals": mom_l,
        "efe_residuals": efe_l,
        "physical_response_final": phys_l,
        "hso_response_final": hso_l,
        "observed_order_hamiltonian": observed_order_h(ham_l[0], ham_l[-1], hs[0], hs[-1]),
        "observed_order_momentum": observed_order_h(mom_l[0], mom_l[-1], hs[0], hs[-1]),
        "observed_order_efe": p_efe,
        "pairwise_orders_hamiltonian": _pairwise_orders(ham_l, hs),
        "pairwise_orders_momentum": _pairwise_orders(mom_l, hs),
        "pairwise_orders_efe": _pairwise_orders(efe_l, hs),
        "minimum_required_order": min_order,
        "monotone_efe_decrease": bool(all(efe_l[i + 1] < efe_l[i] for i in range(len(efe_l) - 1))),
    }
    n_f, dx_f = res[-1], hs[-1]
    record("DLSC-07 (Multi-Res Verified Coupling)", engine.analyze(ExperimentSpec(
        "DLSC-07-CONTROLLED-MULTI-RES-COUPLING",
        stress_energy=build_divergence_free_stress_energy((n_f,) * 3, dx_f, amp_07), dx=dx_f,
        response_model="weak_field_einstein", refinement_record=refinement,
        refinement_consistent=bool(p_efe is not None and p_efe > min_order and refinement["monotone_efe_decrease"]))))

    # DLSC-08 latent-physical fidelity stress test
    print("\n[*] Executing DLSC-08 Latent-Physical Fidelity Stress Test...")
    regimes: list[tuple[str, float, ResponseModel]] = [
        ("weak_linear", 5e-4, "weak_field_einstein"),
        ("moderate_coupled", 5e-3, "weak_field_einstein"),
        ("strong_nonlinear", 3e-2, "weak_field_einstein"),
        ("decoupled_control", 1e-2, "prescribed_fixed"),
    ]
    nx8, dx8 = 12, 1.6 / 12.0
    regime_certs: list[DLSCCertificate] = []
    table: list[dict[str, Any]] = []
    for r_name, r_amp, r_model in regimes:
        c_sub = engine.analyze(ExperimentSpec(
            f"DLSC-08-{r_name.upper()}",
            stress_energy=build_divergence_free_stress_energy((nx8,) * 3, dx8, r_amp),
            dx=dx8, response_model=r_model))
        regime_certs.append(c_sub)
        cp, sp = c_sub["coupling"], c_sub["spectral"]
        table.append({
            "regime": r_name, "amplitude": r_amp, "response_model": r_model,
            "chi_phys": cp["coupling_susceptibility_chi"], "chi_hso": cp["hso_coupling_susceptibility_chi"],
            "lpcf_amplitude": cp["lpcf_amplitude_fidelity"], "lpcf_directional": cp["lpcf_directional_fidelity"],
            "lpcf_combined": cp["lpcf_combined_fidelity"],
            "normalized_entropy": sp["normalized_entropy"], "relative_variance_energy": sp["relative_variance_energy"],
            "spectral_verdict": c_sub["verdicts"]["spectral_verdict"], "coupling_verdict": c_sub["verdicts"]["coupling_verdict"],
            "entropy_parity": c_sub["gates"]["entropy_parity_overall"],
        })
        print(f"    -> {r_name:<18} | Chi_phys={cp['coupling_susceptibility_chi']:.4e} | LPCF={_f(cp['lpcf_combined_fidelity'])} | E_rel={sp['relative_variance_energy']:.2e} | S_norm={_f(sp['normalized_entropy'])}")

    coupled_entropies = [r["normalized_entropy"] for r in table if r["response_model"] != "prescribed_fixed" and r["normalized_entropy"] is not None]
    transition = bool(len(coupled_entropies) >= 2 and (max(coupled_entropies) - min(coupled_entropies)) > 0.05)

    cert_08 = json.loads(canonical_json(regime_certs[2]))  # deep, sanitized copy of the strong regime
    cert_08["experiment_id"] = "DLSC-08-LATENT-PHYSICAL-FIDELITY-STRESS-TEST"
    cert_08["extras"] = {
        "regime_table": table,
        "spectral_reorganization_detected": transition,
        "canonical_regime": "strong_nonlinear",
        "all_regimes_certified": bool(all(c["certified"] for c in regime_certs)),
        "hypothesis_note": "Spectral reorganization across coupling regimes is a hypothesis under test, not an established result.",
    }
    if not transition:
        cert_08["classifications"] = list(dict.fromkeys(
            [*cert_08["classifications"], DLSCClassification.NO_SPECTRAL_REORGANIZATION.value]))
    cert_08["extras"]["spectral_reorganization_hypothesis_tested"] = True
    cert_08 = finalize_certificate(cert_08)  # type: ignore[arg-type]
    certificates.extend(regime_certs)
    record("DLSC-08 (Latent-Physical Fidelity Stress Test)", cert_08)  # type: ignore[arg-type]

    export_certificates(certificates, out_dir, emit_lean)
    n_cert = sum(1 for c in certificates if c["certified"])
    print(f"\n[DONE] {len(certificates)} certificates ({n_cert} certified) written to: {out_dir}\n" + "=" * 105)
    return certificates


# ==================================================================================================
# 11. CLI
# ==================================================================================================

def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SCRO DLSC Diagnostic Engine (LEAN-ready).")
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--output-dir", type=Path, default=Path("results/dlsc_certificates"))
    p.add_argument("--run-suite", action="store_true", help="Run DLSC-01..08")
    p.add_argument("--observations", type=Path, help=".npy field of shape (d, ...) or (4, 4, ...)")
    p.add_argument("--stress-energy", type=Path, help=".npy of shape (4, 4, nx, ny, nz)")
    p.add_argument("--base-metric", type=Path, help=".npy of shape (4, 4, nx, ny, nz); default flat Minkowski")
    p.add_argument("--dx", type=float, default=0.1)
    p.add_argument("--response-model", choices=["prescribed_fixed", "weak_field_einstein", "linear_backreaction"],
                   default="weak_field_einstein")
    p.add_argument("--experiment-id", type=str, default="DLSC-CUSTOM")
    p.add_argument("--rust-entropy", type=float, default=None, help="Backend-reported entropy (never Python's own)")
    p.add_argument("--lean", action="store_true", help="Emit Lean 4 modules alongside JSON")
    p.add_argument("--strict", action="store_true", help="Exit 2 if any certificate is not certified")
    args = p.parse_args(argv)

    certs: list[DLSCCertificate] = []
    with ScroClient.open(args.repo_root, default_dx=0.1) as client:
        if args.run_suite or not (args.observations or args.stress_energy or args.base_metric):
            certs = run_dlsc_experimental_suite(client, args.output_dir, emit_lean=args.lean)
        else:
            engine = SpectralLatentCollapseEngine(client)
            spec = ExperimentSpec(
                experiment_id=args.experiment_id,
                observations=np.load(args.observations) if args.observations else None,
                base_metric=np.load(args.base_metric) if args.base_metric else None,
                stress_energy=np.load(args.stress_energy) if args.stress_energy else None,
                dx=args.dx,
                response_model=args.response_model,  # type: ignore[arg-type]
                rust_entropy=args.rust_entropy,
            )
            cert = engine.analyze(spec)
            _print_cert_summary(args.experiment_id, cert)
            export_certificates([cert], args.output_dir, args.lean)
            certs = [cert]

    if args.strict and not all(c["certified"] for c in certs):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())