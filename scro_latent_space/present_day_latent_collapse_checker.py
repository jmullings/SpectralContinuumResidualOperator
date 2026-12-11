#!/usr/bin/env python3
"""
present_day_latent_collapse_checker.py -- v1.7.0
================================================

Information-loss localisation for the present-day paper operator set.

Paper claim (main.tex §3):
  D_B is a pseudometric overall, but a genuine metric on the linear operators
  OP_01..OP_08, and collapses identically on the scalar operator OP_09 (ICRO-4).
  OP_15 (Teukolsky-named) is an alias to OP_09.

Mathematical model:
  R --(L)--> rho --(D_B)--> R_{>= 0}
  Bures distance D_B is a genuine metric on valid density operators rho, whereas
  its pullback through the lifting map L is in general a pseudometric on the
  physical residual space R. Trace normalization induces projective scale
  invariance rho(c*r) = rho(r) for c != 0.

v1.7.0 changes (from v1.6.1):

  * STRICT DENSITY-MATRIX VALIDATION & MATRIX-LEVEL COMPARISON.
    `_diagnose_density` checks raw matrices (without silent pre-symmetrization)
    for Hermiticity, trace normalization, and PSD tolerances, classifying each
    state as valid / approximately_valid / invalid / unavailable. `state_vector_of`
    outputs are lifted via outer product psi psi^dagger. `_compare_densities`
    computes direct Frobenius norm ||rho_A - rho_B||_F and shape compatibility
    so equal-spectra distinct matrices are not falsely marked identical.

  * CANONICAL OPERATOR MAPPING & OP_15/OP_09 ALIAS VERIFICATION.
    Added `CANONICAL_OPERATOR_ID` (`OP_15 -> OP_09`) for token-namespace
    validation and `_verify_op15_op09_alias` to test callable/latent equivalence.

  * HARDENED INTERFACE INVOCATION & OPERATOR CONTRACTS.
    `_attempt_call` uses explicit `InvocationStrategy` dispatch instead of
    catching `TypeError` to guess calling conventions. Added `OPERATOR_CONTRACTS`
    so `**kwargs` signatures, input tensor shapes, and output ranks are
    validated explicitly.

  * NULL-SAFE FORMATTING, INPUT-OUTPUT RATIOS & MULTI-MODE MATRIX.
    Null-safe residual formatting, actual input perturbation norms and
    output-to-input ratios, and multi-mode validation across `single_field`,
    `field_family`, and `multi_field_adversarial`.

  * EPSILON SWEEP COVERAGE & RESPONSE REGIME.
    Every attempted epsilon records an explicit status (no silent skips, no
    0.0 substitution for missing Bures values), with formal `response_regime`.

  * 3-GRID RICHARDSON, REFERENCE-BASED SCHEME VALIDATION & BURES INVARIANTS.
    Added 3-grid Richardson order estimates, stability/noise sensitivity, and
    analytic continuum R_3 comparison to `_measure_qr_op03`. Replaced the
    `agree_within_10x` acceptance criterion with multi-resolution reference-based
    cross-scheme checks (retaining the ratio as a descriptive diagnostic only).

  * SEPARATED EVIDENCE SEMANTICS.
    Certificates and manifest distinguish `probe_status`, `measurement_status`,
    `observed_result`, `claim_consistency`, and `validation_status`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np

# --------------------------------------------------------------------------------------------------
# Path bootstrap
# --------------------------------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (_SCRIPT_DIR, _SCRIPT_DIR.parent):
    if (_cand / "scro_harness.py").is_file():
        _REPO_ROOT = _cand
        break
else:
    _REPO_ROOT = _SCRIPT_DIR

for _sub in ("scro_latent_space", "scro_analysis", "scro_validation"):
    _p = _REPO_ROOT / _sub
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scro_harness as SCRO
from scro_latent_interface import HsoWorkspaceClient


# ==================================================================================================
# Constants
# ==================================================================================================

SCHEMA_VERSION = "1.7.0"

DISTINGUISHABILITY_FLOOR = 1e-8
RESIDUAL_DISTINCT_FLOOR = 1e-10
DESIGN_ORDER_OP03 = 4.0  # StandardGridSCRO uses FD4 (4th order)
QR_TOLERANCE = 0.3
NOISE_FLOOR_QR = 1e-10
PROBE_EPS = 1e-3
DEFAULT_PROBE_MODE = "field_family"

DENSITY_STRICT_TOL = 1e-10
DENSITY_APPROX_TOL = 1e-6

EPSILON_SWEEP_VALUES: tuple[float, ...] = (1e-4, 1e-3, 1e-2)
EPSILON_SWEEP_OPERATORS: frozenset[str] = frozenset({"OP_03", "OP_06", "OP_09", "OP_10", "OP_15"})
LINEARITY_SLOPE_TOLERANCE = 0.20  # |slope - 1| < tol => linear

CANONICAL_OPERATOR_ID: dict[str, str] = {
    "OP_15": "OP_09",
}

_INTERFACE_PARAM_NAMES = frozenset({
    "engine", "self", "cls", "eng",
    "icro", "harness", "iface", "interface",
})

PROBE_MODES: tuple[str, ...] = ("single_field", "field_family", "multi_field_adversarial")


# ==================================================================================================
# Enumerations
# ==================================================================================================

class ProbeVerdict(str, Enum):
    LATENT_COLLAPSE_OBSERVED       = "LATENT_COLLAPSE_OBSERVED"
    SCALAR_COLLAPSE_OBSERVED       = "SCALAR_COLLAPSE_OBSERVED"
    DISTINGUISHABILITY_OBSERVED    = "DISTINGUISHABILITY_OBSERVED"
    UNEXPECTED_DISTINGUISHABILITY  = "UNEXPECTED_DISTINGUISHABILITY"
    PROBE_INVALID                  = "PROBE_INVALID"
    SCHEMA_MISMATCH                = "SCHEMA_MISMATCH"
    OPERATOR_UNAVAILABLE           = "OPERATOR_UNAVAILABLE"


class ClaimStatus(str, Enum):
    PASS           = "PASS"
    FAIL           = "FAIL"
    INVALID_PROBE  = "INVALID_PROBE"
    UNAVAILABLE    = "UNAVAILABLE"


class ProbeStatus(str, Enum):
    EXECUTED      = "EXECUTED"
    INVALID_PROBE = "INVALID_PROBE"
    UNAVAILABLE   = "UNAVAILABLE"


class MeasurementStatus(str, Enum):
    VALID       = "VALID"
    PARTIAL     = "PARTIAL"
    INVALID     = "INVALID"
    UNAVAILABLE = "UNAVAILABLE"


class ObservedResult(str, Enum):
    DISTINGUISHABLE = "DISTINGUISHABLE"
    COLLAPSED       = "COLLAPSED"
    UNMEASURED      = "UNMEASURED"


class ClaimConsistency(str, Enum):
    CONSISTENT   = "CONSISTENT"
    CONTRADICTS  = "CONTRADICTS"
    INCONCLUSIVE = "INCONCLUSIVE"


class ValidationStatus(str, Enum):
    PASS         = "PASS"
    FAIL         = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


class LatentClass(str, Enum):
    LINEAR_METRIC    = "linear_metric"
    SCALAR_COLLAPSED = "scalar_collapsed"


class DensityValidity(str, Enum):
    VALID               = "valid"
    APPROXIMATELY_VALID = "approximately_valid"
    INVALID             = "invalid"
    UNAVAILABLE         = "unavailable"


class InvocationStrategy(str, Enum):
    POSITIONAL_INTERFACE     = "positional_interface"
    KEYWORD_INTERFACE        = "keyword_interface"
    PURE_PHYSICS             = "pure_physics"
    UNSUPPORTED_OR_AMBIGUOUS = "unsupported_or_ambiguous"


# ==================================================================================================
# Numeric / formatting helpers
# ==================================================================================================

def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _fmt_sci(val: Any) -> str:
    f = _finite_or_none(val)
    return f"{f:.3e}" if f is not None else "n/a"


def _canonical_op_id(op_id: str) -> str:
    return CANONICAL_OPERATOR_ID.get(op_id, op_id)


# ==================================================================================================
# Canonical field families and shape contracts (3D and 4D tensors kept strictly distinct)
# ==================================================================================================

FIELD_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gamma",          ("gamma", "gamma_ij")),
    ("g4",             ("g", "g_munu", "g_ab", "g_alphabeta")),
    ("G_munu",         ("G", "G_munu", "G_ab")),
    ("K",              ("K", "K_ij")),
    ("K_trace",        ("K_tr", "K_trace")),
    ("alpha",          ("alpha",)),
    ("rho",            ("rho", "rho_adm")),
    ("T",              ("T", "T_munu", "T_ab", "T_alphabeta")),
    ("T_trace",        ("T_tr", "T_trace")),
    ("j",              ("j", "j_adm", "j_adm_i")),
    ("S_ij",           ("S_ij",)),
    ("S_trace",        ("S_trace",)),
    ("box_phi",        ("box_phi",)),
    ("V_prime_phi",    ("V_prime_phi", "dV_phi")),
    ("box_h_plus",     ("box_h_plus",)),
    ("T_wave_source",  ("T_wave_source",)),
    ("R_3",            ("R3", "R_3")),
    ("R_3_static",     ("R_3_static",)),
    ("R_ij",           ("R_ij",)),
    ("R_ab",           ("R_ab", "R_alphabeta", "Ric")),
    ("dt_gamma",       ("dt_gamma", "dt_gamma_ij")),
    ("lie_beta_gamma", ("lie_beta_gamma", "lie_beta_gamma_ij")),
    ("dt_K",           ("dt_K", "dt_K_ij")),
    ("lie_beta_K",     ("lie_beta_K", "lie_beta_K_ij")),
    ("D_cov_alpha",    ("D_cov_alpha", "D_cov_ij_alpha")),
    ("div_K",          ("div_K", "div_K_i")),
    ("grad_K",         ("grad_K", "grad_K_i")),
    ("Z4",             ("Z4", "Z4_vec", "Z4_vector")),
    ("cov_div_T",      ("cov_div_T", "cov_div_T_nu")),
    ("div_T",          ("div_T",)),
    ("lorentz_force_div", ("lorentz_force_div",)),
    ("plasma_dispersion_residual", ("plasma_dispersion_residual",)),
    ("radial_gate",    ("radial_gate",)),
    ("gate",           ("gate",)),
    ("inner",          ("inner",)),
    ("res_gamma_sym",  ("res_gamma_sym",)),
    ("res_K_sym",      ("res_K_sym",)),
)

DERIVED_FROM: dict[str, str] = {
    "K_contract": "K_trace",
    "K_sq":       "K_trace",
    "K_sq_ij":    "K_trace",
}

FIELD_SHAPE_TYPES: dict[str, str] = {
    "gamma": "tensor3x3", "gamma_ij": "tensor3x3",
    "g": "tensor4x4", "g_munu": "tensor4x4", "g_ab": "tensor4x4", "g_alphabeta": "tensor4x4",
    "G": "tensor4x4", "G_munu": "tensor4x4", "G_ab": "tensor4x4",
    "K": "tensor3x3", "K_ij": "tensor3x3",
    "K_tr": "scalar", "K_trace": "scalar",
    "K_contract": "scalar", "K_sq": "scalar", "K_sq_ij": "tensor3x3",
    "alpha": "scalar",
    "rho": "scalar", "rho_adm": "scalar",
    "T": "tensor4x4", "T_munu": "tensor4x4", "T_ab": "tensor4x4", "T_alphabeta": "tensor4x4",
    "T_tr": "scalar", "T_trace": "scalar", "T_wave_source": "tensor3x3",
    "j": "vec3", "j_adm": "vec3", "j_adm_i": "vec3",
    "S_ij": "tensor3x3", "S_trace": "scalar",
    "box_phi": "scalar", "V_prime_phi": "scalar", "dV_phi": "scalar",
    "box_h_plus": "scalar",
    "R3": "scalar", "R_3": "scalar", "R_3_static": "scalar",
    "R_ij": "tensor3x3",
    "R_ab": "tensor4x4", "R_alphabeta": "tensor4x4", "Ric": "tensor4x4",
    "dt_gamma": "tensor3x3", "dt_gamma_ij": "tensor3x3",
    "lie_beta_gamma": "tensor3x3", "lie_beta_gamma_ij": "tensor3x3",
    "dt_K": "tensor3x3", "dt_K_ij": "tensor3x3",
    "lie_beta_K": "tensor3x3", "lie_beta_K_ij": "tensor3x3",
    "D_cov_alpha": "tensor3x3", "D_cov_ij_alpha": "tensor3x3",
    "div_K": "vec3", "div_K_i": "vec3",
    "grad_K": "vec3", "grad_K_i": "vec3",
    "Z4": "vec4", "Z4_vec": "vec4", "Z4_vector": "vec4",
    "cov_div_T": "vec4", "cov_div_T_nu": "vec4",
    "div_T": "vec3",
    "lorentz_force_div": "vec3",
    "plasma_dispersion_residual": "scalar",
    "radial_gate": "scalar", "gate": "scalar", "inner": "scalar",
    "res_gamma_sym": "tensor3x3", "res_K_sym": "tensor3x3",
}


def _expected_shape_for_type(shape_type: str, grid_shape: tuple[int, int, int]) -> tuple[int, ...] | None:
    if shape_type == "scalar":
        return grid_shape
    if shape_type == "vec3":
        return (3,) + grid_shape
    if shape_type == "vec4":
        return (4,) + grid_shape
    if shape_type == "tensor3x3":
        return (3, 3) + grid_shape
    if shape_type == "tensor4x4":
        return (4, 4) + grid_shape
    return None


# ==================================================================================================
# Baseline fields
# ==================================================================================================

def _flat_metric3(shape: tuple[int, int, int]) -> np.ndarray:
    g = np.zeros((3, 3) + shape)
    for i in range(3):
        g[i, i] = 1.0
    return g


def _minkowski4(shape: tuple[int, int, int]) -> np.ndarray:
    g = np.zeros((4, 4) + shape)
    g[0, 0] = -1.0
    for i in range(1, 4):
        g[i, i] = 1.0
    return g


def _build_base_fields(shape: tuple[int, int, int], dx: float) -> dict[str, Any]:
    z   = np.zeros(shape)
    z3  = np.zeros((3, 3) + shape)
    z4  = np.zeros((4, 4) + shape)
    zv3 = np.zeros((3,) + shape)
    zv4 = np.zeros((4,) + shape)
    g4  = _minkowski4(shape)
    alpha = np.ones(shape)
    return {
        "gamma": _flat_metric3(shape), "gamma_ij": _flat_metric3(shape),
        "g": g4, "g_munu": g4, "g_ab": g4, "g_alphabeta": g4,
        "G": z4, "G_munu": z4, "G_ab": z4,
        "K": z3, "K_ij": z3, "K_tr": z, "K_trace": z,
        "K_contract": z, "K_sq": z, "K_sq_ij": z3,
        "rho": z, "rho_adm": z,
        "j": zv3, "j_adm": zv3, "j_adm_i": zv3,
        "T": z4, "T_munu": z4, "T_ab": z4, "T_alphabeta": z4,
        "T_tr": z, "T_trace": z, "T_wave_source": z3,
        "S_ij": z3, "S_trace": z,
        "box_phi": z, "dV_phi": z, "V_prime_phi": z, "box_h_plus": z,
        "R3": z, "R_3": z, "R_3_static": z,
        "R_ij": z3,
        "Ric": z4, "R_ab": z4, "R_alphabeta": z4,
        "Z4": zv4, "Z4_vec": zv4, "Z4_vector": zv4,
        "div_T": zv3, "cov_div_T": zv4, "cov_div_T_nu": zv4,
        "lorentz_force_div": zv3,
        "plasma_dispersion_residual": z,
        "radial_gate": z,
        "dt_K": z3, "dt_K_ij": z3,
        "dt_gamma": z3, "dt_gamma_ij": z3,
        "lie_beta_K": z3, "lie_beta_K_ij": z3,
        "lie_beta_gamma": z3, "lie_beta_gamma_ij": z3,
        "D_cov_alpha": z3, "D_cov_ij_alpha": z3,
        "div_K": zv3, "div_K_i": zv3,
        "grad_K": zv3, "grad_K_i": zv3,
        "res_gamma_sym": z3, "res_K_sym": z3,
        "gate": z, "inner": z,
        "alpha": alpha,
        "dx": dx, "boundary": "periodic", "method": "direct",
        "M_source": 1.0,
    }


# ==================================================================================================
# Spatial pattern and its broadcast
# ==================================================================================================

def _spatial_pattern(shape: tuple[int, int, int], dx: float, k: int = 1) -> np.ndarray:
    nx, ny, nz = shape
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    z = np.arange(nz) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    Lx, Ly, Lz = nx * dx, ny * dx, nz * dx
    kx, ky, kz = 2.0 * math.pi * k / Lx, 2.0 * math.pi * k / Ly, 2.0 * math.pi * k / Lz
    return np.sin(kx * X) * np.cos(ky * Y) * np.sin(kz * Z)


def _broadcast_spatial_pattern(pattern: np.ndarray, field_shape: tuple[int, ...]) -> np.ndarray | None:
    """
    Broadcast ``pattern`` (shape = spatial grid) against any field whose
    final 3 dims equal pattern.shape.  Handles scalars, 3-vectors, 4-vectors,
    3x3 tensors, 4x4 tensors, and higher-rank fields generically.

    Returns None if the field's trailing 3 dims don't match the pattern.
    """
    if len(field_shape) < 3:
        return None
    if tuple(field_shape[-3:]) != pattern.shape:
        return None
    prefix = (1,) * (len(field_shape) - 3)
    return pattern.reshape(prefix + pattern.shape)


# ==================================================================================================
# Operator contracts
# ==================================================================================================

@dataclass(frozen=True)
class OperatorContract:
    scro_name: str
    op_id: str
    canonical_id: str
    physical_role: str
    input_fields: tuple[str, ...]
    expected_output_rank: int | str
    claimed_class: LatentClass
    expected_invariants: tuple[str, ...]
    alias_of: str | None = None

    def input_shapes(self) -> dict[str, str]:
        return {f: FIELD_SHAPE_TYPES[f] for f in self.input_fields if f in FIELD_SHAPE_TYPES}

    def to_dict(self) -> dict[str, Any]:
        return {
            "scro_name": self.scro_name,
            "op_id": self.op_id,
            "canonical_id": self.canonical_id,
            "physical_role": self.physical_role,
            "input_fields": list(self.input_fields),
            "input_shapes": self.input_shapes(),
            "expected_output_rank": self.expected_output_rank,
            "claimed_latent_class": self.claimed_class.value,
            "expected_invariants": list(self.expected_invariants),
            "alias_of": self.alias_of,
        }


_STANDARD_METRIC_INVARIANTS = (
    "bures_identity",
    "bures_symmetry",
    "bures_non_negativity",
    "projective_scale_invariance",
    "structural_distinguishability",
)

_SCALAR_COLLAPSE_INVARIANTS = (
    "bures_identity",
    "bures_symmetry",
    "bures_non_negativity",
    "scalar_collapse",
)

OPERATOR_CONTRACTS: dict[str, OperatorContract] = {
    "evaluate_einstein_vacuum_field": OperatorContract(
        scro_name="evaluate_einstein_vacuum_field",
        op_id="OP_01", canonical_id="OP_01",
        physical_role="Vacuum Einstein field equation",
        input_fields=("G", "G_munu", "G_ab", "g", "g_munu", "g_ab", "g_alphabeta", "Ric", "R_ab", "R_alphabeta", "gamma", "gamma_ij", "R_3", "R3"),
        expected_output_rank="tensor_or_matrix",
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_einstein_matter_coupling": OperatorContract(
        scro_name="evaluate_einstein_matter_coupling",
        op_id="OP_01", canonical_id="OP_01",
        physical_role="Coupled Einstein-matter field equation",
        input_fields=("G", "G_munu", "G_ab", "T", "T_munu", "T_ab", "T_alphabeta", "g", "g_munu", "g_ab", "Ric", "R_ab"),
        expected_output_rank="tensor_or_matrix",
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_flrw_trace_reversed_evolution": OperatorContract(
        scro_name="evaluate_flrw_trace_reversed_evolution",
        op_id="OP_02", canonical_id="OP_02",
        physical_role="FLRW trace-reversed",
        input_fields=("Ric", "R_ab", "R_alphabeta", "T", "T_munu", "T_ab", "T_tr", "T_trace", "g", "g_munu", "g_ab", "gamma", "gamma_ij"),
        expected_output_rank="tensor_or_matrix",
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_adm_vacuum_hamiltonian": OperatorContract(
        scro_name="evaluate_adm_vacuum_hamiltonian",
        op_id="OP_03", canonical_id="OP_03",
        physical_role="ADM vacuum Hamiltonian",
        input_fields=("gamma", "gamma_ij", "K", "K_ij", "K_tr", "K_trace", "R_3", "R3"),
        expected_output_rank=0,
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_adm_matter_hamiltonian": OperatorContract(
        scro_name="evaluate_adm_matter_hamiltonian",
        op_id="OP_03", canonical_id="OP_03",
        physical_role="ADM matter Hamiltonian",
        input_fields=("gamma", "gamma_ij", "K", "K_ij", "K_tr", "K_trace", "rho", "rho_adm", "R_3", "R3"),
        expected_output_rank=0,
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_schwarzschild_static_slice": OperatorContract(
        scro_name="evaluate_schwarzschild_static_slice",
        op_id="OP_03", canonical_id="OP_03",
        physical_role="Schwarzschild static slice",
        input_fields=("gamma", "gamma_ij", "R_3_static", "R_3", "R3"),
        expected_output_rank=0,
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_adm_shift_momentum_constraint": OperatorContract(
        scro_name="evaluate_adm_shift_momentum_constraint",
        op_id="OP_04", canonical_id="OP_04",
        physical_role="ADM shift / momentum constraint",
        input_fields=("gamma", "gamma_ij", "K", "K_ij", "div_K", "div_K_i", "grad_K", "grad_K_i", "j", "j_adm", "j_adm_i"),
        expected_output_rank=1,
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_spatial_metric_kinematics": OperatorContract(
        scro_name="evaluate_spatial_metric_kinematics",
        op_id="OP_05", canonical_id="OP_05",
        physical_role="ADM spatial metric kinematics",
        input_fields=("dt_gamma", "dt_gamma_ij", "lie_beta_gamma", "lie_beta_gamma_ij", "alpha", "K", "K_ij"),
        expected_output_rank=2,
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_extrinsic_curvature_hyperbolic_step": OperatorContract(
        scro_name="evaluate_extrinsic_curvature_hyperbolic_step",
        op_id="OP_06", canonical_id="OP_06",
        physical_role="Extrinsic curvature dynamics",
        input_fields=("dt_K", "dt_K_ij", "lie_beta_K", "lie_beta_K_ij", "alpha", "D_cov_alpha", "D_cov_ij_alpha", "R_ij", "K", "K_ij", "K_tr", "K_trace", "S_ij", "S_trace", "rho", "rho_adm", "gamma", "gamma_ij"),
        expected_output_rank=2,
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_relativistic_fluid_stress_conservation": OperatorContract(
        scro_name="evaluate_relativistic_fluid_stress_conservation",
        op_id="OP_07", canonical_id="OP_07",
        physical_role="Relativistic fluid stress conservation",
        input_fields=("cov_div_T", "cov_div_T_nu", "T", "T_munu", "T_ab", "g", "g_munu"),
        expected_output_rank=1,
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_maxwell_plasma_stress_divergence": OperatorContract(
        scro_name="evaluate_maxwell_plasma_stress_divergence",
        op_id="OP_07", canonical_id="OP_07",
        physical_role="Maxwell-plasma stress divergence",
        input_fields=("div_T", "lorentz_force_div"),
        expected_output_rank=1,
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_z4_hyperbolic_constraint_damping": OperatorContract(
        scro_name="evaluate_z4_hyperbolic_constraint_damping",
        op_id="OP_08", canonical_id="OP_08",
        physical_role="Z4 hyperbolic damping",
        input_fields=("Z4", "Z4_vec", "Z4_vector", "gamma", "gamma_ij", "K", "K_ij", "rho", "rho_adm", "j", "j_adm", "j_adm_i"),
        expected_output_rank=1,
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_scalar_inflaton_field": OperatorContract(
        scro_name="evaluate_scalar_inflaton_field",
        op_id="OP_09", canonical_id="OP_09",
        physical_role="Klein-Gordon scalar",
        input_fields=("box_phi", "V_prime_phi", "dV_phi"),
        expected_output_rank=0,
        claimed_class=LatentClass.SCALAR_COLLAPSED,
        expected_invariants=_SCALAR_COLLAPSE_INVARIANTS,
    ),
    "evaluate_plasma_boundary_sheath_consistency": OperatorContract(
        scro_name="evaluate_plasma_boundary_sheath_consistency",
        op_id="OP_10", canonical_id="OP_10",
        physical_role="Plasma boundary sheath",
        input_fields=("plasma_dispersion_residual", "radial_gate", "gate", "inner"),
        expected_output_rank=0,
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_coupled_adm_evolution_system": OperatorContract(
        scro_name="evaluate_coupled_adm_evolution_system",
        op_id="OP_14", canonical_id="OP_14",
        physical_role="Coupled ADM block union",
        input_fields=("gamma", "gamma_ij", "K", "K_ij", "alpha", "rho", "rho_adm", "j", "j_adm", "dt_gamma", "dt_K", "res_gamma_sym", "res_K_sym"),
        expected_output_rank="coupled_block",
        claimed_class=LatentClass.LINEAR_METRIC,
        expected_invariants=_STANDARD_METRIC_INVARIANTS,
    ),
    "evaluate_teukolsky_linearized_gravitational_wave": OperatorContract(
        scro_name="evaluate_teukolsky_linearized_gravitational_wave",
        op_id="OP_15", canonical_id="OP_09",
        physical_role="Spin-2 Teukolsky (paper xfail: alias to OP_09)",
        input_fields=("box_h_plus", "T_wave_source"),
        expected_output_rank=0,
        claimed_class=LatentClass.SCALAR_COLLAPSED,
        expected_invariants=_SCALAR_COLLAPSE_INVARIANTS,
        alias_of="OP_09",
    ),
}


# ==================================================================================================
# Signature introspection & hardened invocation
# ==================================================================================================

@dataclass(frozen=True)
class SignatureInfo:
    available: bool
    interface_param: str | None
    interface_kind: inspect._ParameterKind | None
    physics_params: tuple[inspect.Parameter, ...]
    has_var_kwargs: bool
    has_var_positional: bool
    invocation_strategy: InvocationStrategy


def _split_signature(fn: Any) -> SignatureInfo:
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return SignatureInfo(
            available=False, interface_param=None, interface_kind=None,
            physics_params=(), has_var_kwargs=False, has_var_positional=False,
            invocation_strategy=InvocationStrategy.UNSUPPORTED_OR_AMBIGUOUS,
        )
    params = list(sig.parameters.values())
    has_var_pos = any(p.kind == p.VAR_POSITIONAL for p in params)
    has_var_kw = any(p.kind == p.VAR_KEYWORD for p in params)

    iface: str | None = None
    iface_kind: inspect._ParameterKind | None = None
    if (params and params[0].name in _INTERFACE_PARAM_NAMES
            and params[0].kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)):
        iface = params[0].name
        iface_kind = params[0].kind
        phys_params = tuple(params[1:])
        if any(p.kind == p.VAR_POSITIONAL for p in phys_params):
            strategy = InvocationStrategy.UNSUPPORTED_OR_AMBIGUOUS
        elif iface_kind == inspect.Parameter.KEYWORD_ONLY:
            strategy = InvocationStrategy.KEYWORD_INTERFACE
        else:
            strategy = InvocationStrategy.POSITIONAL_INTERFACE
    else:
        phys_params = tuple(params)
        if has_var_pos:
            strategy = InvocationStrategy.UNSUPPORTED_OR_AMBIGUOUS
        else:
            strategy = InvocationStrategy.PURE_PHYSICS

    return SignatureInfo(
        available=True,
        interface_param=iface,
        interface_kind=iface_kind,
        physics_params=phys_params,
        has_var_kwargs=has_var_kw,
        has_var_positional=has_var_pos,
        invocation_strategy=strategy,
    )


def _signature_summary(fn: Any) -> dict[str, Any]:
    si = _split_signature(fn)
    if not si.available:
        return {"available": False, "interface_param": None,
                "invocation_strategy": si.invocation_strategy.value,
                "accepted_params": [], "required_params": []}
    return {
        "available": True,
        "interface_param": si.interface_param,
        "invocation_strategy": si.invocation_strategy.value,
        "accepts_var_kwargs": si.has_var_kwargs,
        "has_var_positional": si.has_var_positional,
        "accepted_params": [p.name for p in si.physics_params
                            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)],
        "required_params": sorted(
            p.name for p in si.physics_params
            if p.default is p.empty
            and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        ),
    }


def _accepted_physics_names(fn: Any, contract: OperatorContract | None = None) -> set[str]:
    si = _split_signature(fn)
    if not si.available:
        return set(contract.input_fields) if contract else set()
    explicit = {p.name for p in si.physics_params
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    if si.has_var_kwargs:
        if contract is not None:
            return explicit | set(contract.input_fields)
        return explicit | {alias for _, aliases in FIELD_FAMILIES for alias in aliases}
    return explicit


def _filter_physics_kwargs(
    fn: Any, fields: Mapping[str, Any], contract: OperatorContract | None = None,
) -> dict[str, Any]:
    si = _split_signature(fn)
    if not si.available:
        return dict(fields)
    if si.has_var_kwargs:
        allowed_meta = {"dx", "boundary", "method", "M_source"}
        if contract is not None:
            allowed = _accepted_physics_names(fn, contract) | allowed_meta
            return {k: v for k, v in fields.items() if k in allowed and k != si.interface_param}
        return {k: v for k, v in fields.items() if k != si.interface_param}
    accepted = {p.name for p in si.physics_params
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    return {k: v for k, v in fields.items() if k in accepted}


def _missing_required(fn: Any, kwargs: Mapping[str, Any]) -> list[str]:
    si = _split_signature(fn)
    if not si.available:
        return []
    required = {p.name for p in si.physics_params
                if p.default is p.empty
                and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    return sorted(required - set(kwargs.keys()))


# ==================================================================================================
# Probe construction: family-consistent, shape-generic, validated
# ==================================================================================================

def _build_probe_fields(
    fn: Any,
    shape: tuple[int, int, int],
    dx: float,
    perturbed: bool,
    mode: str,
    epsilon: float,
    k_mode: int = 1,
    contract: OperatorContract | None = None,
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    """
    Return (physics kwargs, {alias: multiplier}, construction metadata).

    Guarantees:
    - Aliases within a FIELD_FAMILY receive identical perturbation.
    - Derived quantities inherit their primary's multiplier.
    - Spatial pattern is zero-mean and broadcast to the field's trailing dims.
    - `**kwargs` functions resolve accepted fields from their OperatorContract.
    - Input shape contracts are checked for every perturbed field.
    """
    base = _build_base_fields(shape, dx)
    construction: dict[str, Any] = {
        "pattern": mode,
        "epsilon": epsilon,
        "spatial_mode": k_mode,
        "families_perturbed": {},
        "aliases_perturbed": {},
        "aliases_rejected_shape": {},
        "shape_contract_violations": {},
    }
    if not perturbed:
        return base, {}, construction

    accepted = _accepted_physics_names(fn, contract)
    pattern = _spatial_pattern(shape, dx, k=k_mode)
    result = dict(base)
    multipliers: dict[str, float] = {}
    any_applied = False

    for family_idx, (primary, aliases) in enumerate(FIELD_FAMILIES):
        matched = [a for a in aliases if a in accepted]
        if not matched:
            continue
        if mode == "single_field" and any_applied:
            continue
        multiplier = float(family_idx + 1)
        applied_here: list[str] = []
        rejected_here: list[str] = []
        for alias in matched:
            val = result.get(alias)
            if not isinstance(val, np.ndarray) or val.ndim == 0:
                continue
            expected_type = FIELD_SHAPE_TYPES.get(alias)
            if expected_type is not None:
                expected_shape = _expected_shape_for_type(expected_type, shape)
                if expected_shape is not None and tuple(val.shape) != expected_shape:
                    construction["shape_contract_violations"][alias] = {
                        "expected": list(expected_shape),
                        "actual": list(val.shape),
                    }
                    rejected_here.append(alias)
                    continue
            bpattern = _broadcast_spatial_pattern(pattern, val.shape)
            if bpattern is None:
                rejected_here.append(alias)
                continue
            result[alias] = val + multiplier * epsilon * bpattern
            multipliers[alias] = multiplier
            applied_here.append(alias)
        if applied_here:
            construction["families_perturbed"][primary] = multiplier
            construction["aliases_perturbed"][primary] = applied_here
            any_applied = True
        if rejected_here:
            construction["aliases_rejected_shape"][primary] = rejected_here

    # Derived quantities inherit the primary family's multiplier
    for derived, primary_name in DERIVED_FROM.items():
        if derived not in accepted or derived not in result:
            continue
        if primary_name not in construction["families_perturbed"]:
            continue
        val = result[derived]
        if not isinstance(val, np.ndarray) or val.ndim == 0:
            continue
        bpattern = _broadcast_spatial_pattern(pattern, val.shape)
        if bpattern is None:
            continue
        m = construction["families_perturbed"][primary_name]
        result[derived] = val + m * epsilon * bpattern
        multipliers[derived] = m
        construction["aliases_perturbed"].setdefault(primary_name, []).append(derived)

    # Record actual input perturbation norms across perturbed fields
    per_alias_metrics: dict[str, dict[str, float]] = {}
    sq_sum = 0.0
    max_input_diff = 0.0
    for alias in sorted(multipliers.keys()):
        arr_a = base.get(alias)
        arr_b = result.get(alias)
        if isinstance(arr_a, np.ndarray) and isinstance(arr_b, np.ndarray):
            delta = arr_b - arr_a
            l2 = float(np.linalg.norm(delta))
            linf = float(np.max(np.abs(delta)))
            per_alias_metrics[alias] = {"l2_diff": l2, "max_abs_diff": linf}
            sq_sum += l2 * l2
            if linf > max_input_diff:
                max_input_diff = linf
    construction["input_l2_diff"] = math.sqrt(sq_sum)
    construction["input_max_abs_diff"] = max_input_diff
    construction["input_alias_diffs"] = per_alias_metrics

    return result, multipliers, construction


# ==================================================================================================
# Engine / interface candidates
# ==================================================================================================

def _engine_candidates(default_engine: Any, dx: float) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = [("StandardGridSCRO", default_engine)]
    for name in ("HighOrderFD6SCRO", "FourierSpectralSCRO"):
        cls = getattr(SCRO, name, None)
        if cls is None:
            continue
        try:
            out.append((name, cls(dx=dx, target_dim=9)))
        except Exception:
            continue
    return out


def _interface_candidates(engine: Any) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = [("engine", engine)]
    Harness = getattr(SCRO, "SCROHarness", None)
    if Harness is None:
        try:
            from scro_harness import SCROHarness as Harness  # type: ignore
        except ImportError:
            Harness = None
    if Harness is not None:
        try:
            out.append(("SCROHarness(engine=engine)", Harness(engine=engine)))
        except Exception:
            pass
    out.append(("SCRO_module", SCRO))
    return out


# ==================================================================================================
# Call machinery (explicit invocation strategies)
# ==================================================================================================

def _attempt_call(
    fn: Any,
    interface: Any,
    fields: Mapping[str, Any],
    contract: OperatorContract | None = None,
) -> tuple[Any, str | None]:
    si = _split_signature(fn)
    if si.invocation_strategy == InvocationStrategy.UNSUPPORTED_OR_AMBIGUOUS:
        return None, "unsupported or ambiguous callable signature"

    kwargs = _filter_physics_kwargs(fn, fields, contract=contract)
    missing = _missing_required(fn, kwargs)
    if missing:
        return None, f"missing physics params: {missing}"

    try:
        if si.invocation_strategy == InvocationStrategy.POSITIONAL_INTERFACE:
            return fn(interface, **kwargs), None
        if si.invocation_strategy == InvocationStrategy.KEYWORD_INTERFACE:
            assert si.interface_param is not None
            return fn(**{si.interface_param: interface, **kwargs}), None
        if si.invocation_strategy == InvocationStrategy.PURE_PHYSICS:
            return fn(**kwargs), None
        return None, f"unhandled invocation strategy: {si.invocation_strategy}"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _invoke_on_engine(
    fn: Any,
    engine: Any,
    fields_a: Mapping[str, Any],
    fields_b: Mapping[str, Any],
    contract: OperatorContract | None = None,
) -> tuple[Any | None, Any | None, str | None, str | None]:
    """Try interface candidates against a specific engine, preserving all errors."""
    si = _split_signature(fn)
    if si.invocation_strategy == InvocationStrategy.UNSUPPORTED_OR_AMBIGUOUS:
        return None, None, "unsupported or ambiguous callable signature", None

    if si.invocation_strategy == InvocationStrategy.PURE_PHYSICS:
        rec_a, err_a = _attempt_call(fn, None, fields_a, contract=contract)
        if err_a is not None:
            return None, None, f"[pure_physics] A: {err_a}", None
        rec_b, err_b = _attempt_call(fn, None, fields_b, contract=contract)
        if err_b is not None:
            return None, None, f"[pure_physics] B: {err_b}", None
        return rec_a, rec_b, None, "pure_physics"

    errors: list[str] = []
    for iface_label, iface in _interface_candidates(engine):
        rec_a, err = _attempt_call(fn, iface, fields_a, contract=contract)
        if err is not None:
            errors.append(f"[{iface_label}] A: {err}")
            continue
        rec_b, err_b = _attempt_call(fn, iface, fields_b, contract=contract)
        if err_b is not None:
            errors.append(f"[{iface_label}] B: {err_b}")
            continue
        return rec_a, rec_b, None, iface_label
    return None, None, (" || ".join(errors) if errors else "no interface candidate worked"), None


# ==================================================================================================
# Density-operator diagnostics (strict validation + matrix-level comparisons)
# ==================================================================================================

@dataclass(frozen=True)
class DensityMatrixDiagnostics:
    available: bool
    validity: DensityValidity
    source: str
    is_full_matrix: bool = False
    shape: tuple[int, ...] | None = None
    validity_reasons: tuple[str, ...] = ()
    trace: float | None = None
    trace_imag: float | None = None
    trace_error: float | None = None
    hermiticity_error: float | None = None
    min_eigenvalue: float | None = None
    eigenvalues: tuple[float, ...] | None = None
    purity: float | None = None
    entropy_nats: float | None = None
    effective_rank: float | None = None
    algebraic_rank: int | None = None
    frobenius_norm: float | None = None
    inferred_structure: Mapping[str, Any] | None = None
    _matrix: np.ndarray | None = field(default=None, repr=False, compare=False)


def _diagnose_density(
    raw: Any,
    source: str,
    from_state_vector: bool = False,
    is_full_matrix: bool = True,
) -> DensityMatrixDiagnostics:
    try:
        arr = np.asarray(raw, dtype=np.complex128)
    except (TypeError, ValueError):
        return DensityMatrixDiagnostics(
            available=False, validity=DensityValidity.INVALID,
            source=source, is_full_matrix=False,
            validity_reasons=("non_numeric_payload",),
        )

    if from_state_vector or (arr.ndim == 1 and "state_vector" in source):
        if arr.ndim != 1 or arr.size == 0:
            return DensityMatrixDiagnostics(
                available=False, validity=DensityValidity.INVALID,
                source=source, is_full_matrix=False, shape=tuple(arr.shape),
                validity_reasons=("invalid_state_vector_shape",),
            )
        if not np.all(np.isfinite(arr)):
            return DensityMatrixDiagnostics(
                available=True, validity=DensityValidity.INVALID,
                source=source, is_full_matrix=False, shape=tuple(arr.shape),
                validity_reasons=("non_finite_state_vector",),
            )
        rho = np.outer(arr, arr.conj())
        source = f"{source}(outer_product)"
        is_full_matrix = True
    else:
        rho = arr

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1] or rho.shape[0] == 0:
        return DensityMatrixDiagnostics(
            available=False, validity=DensityValidity.INVALID,
            source=source, is_full_matrix=False, shape=tuple(rho.shape),
            validity_reasons=("non_square_or_empty_matrix",),
        )

    if not np.all(np.isfinite(rho)):
        return DensityMatrixDiagnostics(
            available=True, validity=DensityValidity.INVALID,
            source=source, is_full_matrix=is_full_matrix, shape=tuple(rho.shape),
            validity_reasons=("non_finite_entries",),
        )

    trace_c = np.trace(rho)
    trace = _finite_or_none(np.real(trace_c))
    trace_imag = _finite_or_none(np.imag(trace_c))
    if trace is None or trace_imag is None:
        return DensityMatrixDiagnostics(
            available=True, validity=DensityValidity.INVALID,
            source=source, is_full_matrix=is_full_matrix, shape=tuple(rho.shape),
            validity_reasons=("non_finite_trace",),
        )
    trace_err = abs(trace - 1.0) + abs(trace_imag)
    herm_err = float(np.linalg.norm(rho - rho.conj().T))

    rho_sym = 0.5 * (rho + rho.conj().T)
    try:
        eigs = np.linalg.eigvalsh(rho_sym)
    except np.linalg.LinAlgError:
        return DensityMatrixDiagnostics(
            available=True, validity=DensityValidity.INVALID,
            source=source, is_full_matrix=is_full_matrix, shape=tuple(rho.shape),
            trace=trace, trace_imag=trace_imag, trace_error=trace_err,
            hermiticity_error=herm_err,
            validity_reasons=("eigendecomposition_failed",),
        )

    min_eig = float(np.min(eigs))
    reasons: list[str] = []
    if herm_err > DENSITY_APPROX_TOL:
        reasons.append(f"non_hermitian(err={herm_err:.3e})")
    if trace_err > DENSITY_APPROX_TOL:
        reasons.append(f"trace_not_one(err={trace_err:.3e})")
    if min_eig < -DENSITY_APPROX_TOL:
        reasons.append(f"negative_eigenvalue(min={min_eig:.3e})")

    if reasons:
        validity = DensityValidity.INVALID
    elif (herm_err > DENSITY_STRICT_TOL or trace_err > DENSITY_STRICT_TOL
          or min_eig < -DENSITY_STRICT_TOL):
        validity = DensityValidity.APPROXIMATELY_VALID
        if herm_err > DENSITY_STRICT_TOL:
            reasons.append(f"approx_hermitian(err={herm_err:.3e})")
        if trace_err > DENSITY_STRICT_TOL:
            reasons.append(f"approx_trace(err={trace_err:.3e})")
        if min_eig < -DENSITY_STRICT_TOL:
            reasons.append(f"approx_psd(min={min_eig:.3e})")
    else:
        validity = DensityValidity.VALID

    eigs_sorted = np.sort(eigs)[::-1]
    eigs_pos = np.maximum(eigs, 0.0)
    s = float(np.sum(eigs_pos))
    if s > 0:
        p = eigs_pos / s
        pos = p[p > 1e-15]
        entropy = float(-np.sum(pos * np.log(pos))) if pos.size else 0.0
        purity = float(np.sum(p ** 2))
    else:
        entropy, purity = 0.0, 0.0
    max_eig = float(np.max(np.abs(eigs))) if eigs.size else 0.0
    algebraic_rank = int(np.sum(np.abs(eigs) > 1e-8 * (max_eig + 1e-15)))
    effective_rank = _finite_or_none(math.exp(min(entropy, 500.0)))
    frob = float(np.linalg.norm(rho))

    return DensityMatrixDiagnostics(
        available=True,
        validity=validity,
        source=source,
        is_full_matrix=is_full_matrix,
        shape=tuple(int(d) for d in rho.shape),
        validity_reasons=tuple(reasons),
        trace=trace,
        trace_imag=trace_imag,
        trace_error=trace_err,
        hermiticity_error=herm_err,
        min_eigenvalue=min_eig,
        eigenvalues=tuple(float(e) for e in eigs_sorted if math.isfinite(e)),
        purity=purity,
        entropy_nats=entropy,
        effective_rank=effective_rank,
        algebraic_rank=algebraic_rank,
        frobenius_norm=frob,
        _matrix=(rho.copy() if is_full_matrix else None),
    )


def _infer_structure(entropy: float | None, hs_norm: float | None) -> Mapping[str, Any] | None:
    if entropy is None or hs_norm is None:
        return None
    if abs(entropy) < 1e-6 and abs(hs_norm - 1.0) < 1e-6:
        return {"kind": "pure_state", "rank": 1}
    for r in range(2, 13):
        if abs(entropy - math.log(r)) < 0.05 and abs(hs_norm - 1.0 / math.sqrt(r)) < 0.05:
            return {"kind": "maximally_mixed", "rank": r}
    return {"kind": "mixed_unspecified", "effective_rank": _finite_or_none(math.exp(min(entropy, 500.0)))}


def _extract_density_diagnostics(snap: Any, engine: Any) -> DensityMatrixDiagnostics:
    md = getattr(snap, "metadata", {}) or {}
    token_str = str(getattr(snap, "token", ""))

    # 1. Engine-side direct access, if available
    if engine is not None:
        for method in ("get_density_matrix", "density_matrix_of", "state_vector_of"):
            if hasattr(engine, method):
                try:
                    raw = getattr(engine, method)(token_str)
                    if raw is not None:
                        return _diagnose_density(
                            raw,
                            source=f"engine.{method}",
                            from_state_vector=(method == "state_vector_of"),
                            is_full_matrix=True,
                        )
                except Exception:
                    continue

    # 2. Metadata payload
    if isinstance(md, Mapping):
        for key in ("density_matrix", "rho", "operator"):
            if key in md:
                try:
                    return _diagnose_density(
                        md[key], source=f"metadata.{key}",
                        from_state_vector=False, is_full_matrix=True,
                    )
                except Exception:
                    continue
        if "state_vector" in md:
            try:
                return _diagnose_density(
                    md["state_vector"], source="metadata.state_vector",
                    from_state_vector=True, is_full_matrix=True,
                )
            except Exception:
                pass
        if "eigenvalues" in md:
            try:
                eigs = np.sort(np.asarray(md["eigenvalues"], dtype=float))[::-1]
                rho_sym = np.diag(eigs)
                return _diagnose_density(
                    rho_sym, source="metadata.eigenvalues",
                    from_state_vector=False, is_full_matrix=False,
                )
            except Exception:
                pass

    # 3. Best-effort inference from exposed scalars
    ent_f = _finite_or_none(getattr(snap, "latent_entropy_nats", None))
    hs_f = _finite_or_none(getattr(snap, "latent_hs_norm", None))
    inferred = _infer_structure(ent_f, hs_f)
    return DensityMatrixDiagnostics(
        available=False,
        validity=DensityValidity.UNAVAILABLE,
        source="scalar_inference",
        is_full_matrix=False,
        entropy_nats=ent_f,
        effective_rank=(_finite_or_none(math.exp(min(ent_f, 500.0))) if ent_f is not None else None),
        frobenius_norm=hs_f,
        algebraic_rank=(1 if (ent_f is not None and abs(ent_f) < 1e-6) else None),
        inferred_structure=inferred,
    )


def _compare_densities(diag_a: DensityMatrixDiagnostics, diag_b: DensityMatrixDiagnostics) -> dict[str, Any]:
    out: dict[str, Any] = {
        "validity_a": diag_a.validity.value,
        "validity_b": diag_b.validity.value,
        "both_valid": (
            diag_a.validity in (DensityValidity.VALID, DensityValidity.APPROXIMATELY_VALID)
            and diag_b.validity in (DensityValidity.VALID, DensityValidity.APPROXIMATELY_VALID)
        ),
        "full_matrix_available": bool(diag_a.is_full_matrix and diag_b.is_full_matrix),
    }

    if diag_a.shape is not None or diag_b.shape is not None:
        out["shape_a"] = list(diag_a.shape) if diag_a.shape is not None else None
        out["shape_b"] = list(diag_b.shape) if diag_b.shape is not None else None
        out["shape_compatible"] = (
            diag_a.shape is not None and diag_b.shape is not None and diag_a.shape == diag_b.shape
        )

    if (diag_a._matrix is not None and diag_b._matrix is not None
            and diag_a._matrix.shape == diag_b._matrix.shape):
        diff = diag_a._matrix - diag_b._matrix
        out["matrix_frobenius_diff"] = _finite_or_none(np.linalg.norm(diff))
        out["matrix_max_abs_diff"] = _finite_or_none(np.max(np.abs(diff)))

    if diag_a.available and diag_b.available:
        if diag_a.eigenvalues and diag_b.eigenvalues:
            n = min(len(diag_a.eigenvalues), len(diag_b.eigenvalues))
            ea = np.asarray(diag_a.eigenvalues[:n])
            eb = np.asarray(diag_b.eigenvalues[:n])
            out["eigenvalue_l2_diff"] = _finite_or_none(np.linalg.norm(ea - eb))
        if diag_a.trace is not None and diag_b.trace is not None:
            out["trace_diff"] = _finite_or_none(abs(diag_a.trace - diag_b.trace))
        if diag_a.purity is not None and diag_b.purity is not None:
            out["purity_diff"] = _finite_or_none(abs(diag_a.purity - diag_b.purity))
        if diag_a.entropy_nats is not None and diag_b.entropy_nats is not None:
            out["entropy_diff"] = _finite_or_none(abs(diag_a.entropy_nats - diag_b.entropy_nats))
        if diag_a.min_eigenvalue is not None and diag_b.min_eigenvalue is not None:
            out["min_eigenvalue_a"] = diag_a.min_eigenvalue
            out["min_eigenvalue_b"] = diag_b.min_eigenvalue
    if diag_a.inferred_structure is not None and diag_b.inferred_structure is not None:
        ka = diag_a.inferred_structure.get("kind")
        kb = diag_b.inferred_structure.get("kind")
        out["inferred_kind_match"] = (ka == kb)
    return out


# ==================================================================================================
# Token namespace check (canonical operator identity aware)
# ==================================================================================================

def _extract_token_op_number(token_str: str) -> int | None:
    m = re.match(r"HSO_OP(\d+)_", token_str)
    if m:
        return int(m.group(1))
    return None


def _probe_op_number(op_id: str) -> int | None:
    m = re.search(r"(\d+)", op_id)
    if m:
        return int(m.group(1))
    return None


# ==================================================================================================
# Residual comparison & response ratios
# ==================================================================================================

def _get_residual_array(rec: Any) -> np.ndarray | None:
    for attr in ("residual", "field", "residual_field"):
        val = getattr(rec, attr, None)
        if isinstance(val, np.ndarray) and val.size > 0:
            return val
    return None


def _residual_comparison(
    rec_a: Any,
    rec_b: Any,
    input_l2_diff: float | None = None,
    input_max_abs_diff: float | None = None,
) -> dict[str, Any]:
    r_a_max = _finite_or_none(getattr(rec_a, "max_abs_residual", None))
    r_b_max = _finite_or_none(getattr(rec_b, "max_abs_residual", None))
    r_a_rms = _finite_or_none(getattr(rec_a, "rms_residual", None))
    r_b_rms = _finite_or_none(getattr(rec_b, "rms_residual", None))

    arr_a = _get_residual_array(rec_a)
    arr_b = _get_residual_array(rec_b)

    out: dict[str, Any] = {
        "max_abs_a": r_a_max,
        "max_abs_b": r_b_max,
        "array_exposed": bool(arr_a is not None and arr_b is not None),
    }
    if r_a_max is not None and r_b_max is not None:
        diff_max = abs(r_a_max - r_b_max)
        out["max_abs_diff"] = diff_max
        out["max_abs_relative"] = diff_max / max(abs(r_a_max), abs(r_b_max), 1e-300)
        if input_max_abs_diff is not None and input_max_abs_diff > 0:
            out["output_to_input_max_ratio"] = diff_max / input_max_abs_diff
    if r_a_rms is not None and r_b_rms is not None:
        diff_rms = abs(r_a_rms - r_b_rms)
        out["rms_a"] = r_a_rms
        out["rms_b"] = r_b_rms
        out["rms_diff"] = diff_rms
        out["rms_relative"] = diff_rms / max(abs(r_a_rms), abs(r_b_rms), 1e-300)

    if arr_a is not None and arr_b is not None:
        out["array_shape_a"] = list(arr_a.shape)
        out["array_shape_b"] = list(arr_b.shape)
        out["array_ndim_a"] = int(arr_a.ndim)
        if arr_a.shape == arr_b.shape:
            diff = arr_a - arr_b
            l2_diff = float(np.linalg.norm(diff))
            linf_diff = float(np.max(np.abs(diff)))
            out["array_l2_diff"] = l2_diff
            denom = max(float(np.linalg.norm(arr_a)), float(np.linalg.norm(arr_b)), 1e-300)
            out["array_l2_relative"] = l2_diff / denom
            out["array_linf_diff"] = linf_diff
            out["array_a_digest"] = hashlib.sha256(arr_a.tobytes()).hexdigest()[:16]
            out["array_b_digest"] = hashlib.sha256(arr_b.tobytes()).hexdigest()[:16]
            if input_l2_diff is not None and input_l2_diff > 0:
                out["output_to_input_l2_ratio"] = l2_diff / input_l2_diff
            if input_max_abs_diff is not None and input_max_abs_diff > 0:
                out["output_to_input_linf_ratio"] = linf_diff / input_max_abs_diff

    distinct_max = (out.get("max_abs_diff") or 0.0) > RESIDUAL_DISTINCT_FLOOR
    distinct_rms = (out.get("rms_diff") or 0.0) > RESIDUAL_DISTINCT_FLOOR
    distinct_arr = (out.get("array_l2_diff") or 0.0) > RESIDUAL_DISTINCT_FLOOR
    out["distinct"] = bool(distinct_max or distinct_rms or distinct_arr)
    out["distinct_floor"] = RESIDUAL_DISTINCT_FLOOR
    return out


# ==================================================================================================
# Probe model
# ==================================================================================================

@dataclass(frozen=True)
class OperatorProbe:
    scro_name: str
    op_id: str
    physical_role: str
    claimed_class: LatentClass


@dataclass(frozen=True)
class ChainStage:
    name: str
    differs: bool | None
    metric: Mapping[str, Any]


@dataclass(frozen=True)
class EngineOutcome:
    engine: str
    interface: str | None
    operator_engine: str
    snapshot_engine: str
    engine_consistency_ok: bool
    residual: Mapping[str, Any]
    snapshot_a: Mapping[str, Any]
    snapshot_b: Mapping[str, Any]
    density_a: DensityMatrixDiagnostics
    density_b: DensityMatrixDiagnostics
    density_comparison: Mapping[str, Any]
    token_namespace_a: str | None
    token_namespace_b: str | None
    canonical_operator_id: str
    token_namespace_mismatch: bool | None
    comparison: Mapping[str, Any] | None
    bures_distance: float | None
    uhlmann_fidelity: float | None
    probe_status: ProbeStatus
    measurement_status: MeasurementStatus
    observed_result: ObservedResult
    claim_consistency: ClaimConsistency
    validation_status: ValidationStatus
    verdict: ProbeVerdict
    chain: tuple[ChainStage, ...]
    earliest_indistinguishable_stage: str | None
    diagnostic: str | None


@dataclass(frozen=True)
class EpsilonSweepPoint:
    epsilon: float
    status: str
    error: str | None
    residual_max_abs_diff: float | None
    residual_rms_diff: float | None
    bures_distance: float | None
    uhlmann_fidelity: float | None
    latent_structure_a: Mapping[str, Any] | None
    latent_structure_b: Mapping[str, Any] | None


@dataclass(frozen=True)
class EpsilonSweepAnalysis:
    points: tuple[EpsilonSweepPoint, ...]
    attempted_count: int
    valid_physical_count: int
    valid_latent_count: int
    missing_count: int
    coverage_complete: bool
    physical_slope: float | None
    latent_slope: float | None
    physical_is_linear: bool | None
    latent_is_linear: bool | None
    collapse_at_all_epsilons: bool | None
    threshold_epsilon: float | None
    response_regime: str
    diagnostic: str | None


@dataclass(frozen=True)
class ProbeOutcome:
    probe: OperatorProbe
    canonical_op_id: str
    contract: OperatorContract | None
    probe_status: ProbeStatus
    measurement_status: MeasurementStatus
    observed_result: ObservedResult
    claim_consistency: ClaimConsistency
    validation_status: ValidationStatus
    claim_status: ClaimStatus
    primary_verdict: ProbeVerdict
    primary_engine: str | None
    per_engine: Mapping[str, EngineOutcome]
    signature: Mapping[str, Any] | None
    probe_construction: Mapping[str, Any]
    epsilon_sweep: EpsilonSweepAnalysis | None
    mode_matrix: Mapping[str, Mapping[str, Any]] | None = None
    mode_consistent: bool | None = None


PAPER_OPERATORS: tuple[OperatorProbe, ...] = (
    OperatorProbe("evaluate_einstein_vacuum_field", "OP_01",
                  "Vacuum Einstein field equation", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_einstein_matter_coupling", "OP_01",
                  "Coupled Einstein-matter field equation", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_flrw_trace_reversed_evolution", "OP_02",
                  "FLRW trace-reversed", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_adm_vacuum_hamiltonian", "OP_03",
                  "ADM vacuum Hamiltonian", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_adm_matter_hamiltonian", "OP_03",
                  "ADM matter Hamiltonian", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_schwarzschild_static_slice", "OP_03",
                  "Schwarzschild static slice", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_adm_shift_momentum_constraint", "OP_04",
                  "ADM shift / momentum constraint", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_spatial_metric_kinematics", "OP_05",
                  "ADM spatial metric kinematics", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_extrinsic_curvature_hyperbolic_step", "OP_06",
                  "Extrinsic curvature dynamics", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_relativistic_fluid_stress_conservation", "OP_07",
                  "Relativistic fluid stress conservation", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_maxwell_plasma_stress_divergence", "OP_07",
                  "Maxwell-plasma stress divergence", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_z4_hyperbolic_constraint_damping", "OP_08",
                  "Z4 hyperbolic damping", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_scalar_inflaton_field", "OP_09",
                  "Klein-Gordon scalar", LatentClass.SCALAR_COLLAPSED),
    OperatorProbe("evaluate_plasma_boundary_sheath_consistency", "OP_10",
                  "Plasma boundary sheath", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_coupled_adm_evolution_system", "OP_14",
                  "Coupled ADM block union", LatentClass.LINEAR_METRIC),
    OperatorProbe("evaluate_teukolsky_linearized_gravitational_wave", "OP_15",
                  "Spin-2 Teukolsky (paper xfail: alias to OP_09)", LatentClass.SCALAR_COLLAPSED),
)


# ==================================================================================================
# Verdict & separated evidence classification
# ==================================================================================================

def _evaluate_evidence_statuses(
    probe: OperatorProbe,
    bures: float | None,
    residual_distinct: bool,
    probe_valid: bool,
    operator_available: bool,
    density_a: DensityMatrixDiagnostics,
    density_b: DensityMatrixDiagnostics,
    token_namespace_mismatch: bool | None,
) -> tuple[
    ProbeStatus,
    MeasurementStatus,
    ObservedResult,
    ClaimConsistency,
    ValidationStatus,
    ProbeVerdict,
    ClaimStatus,
]:
    if not operator_available:
        return (
            ProbeStatus.UNAVAILABLE,
            MeasurementStatus.UNAVAILABLE,
            ObservedResult.UNMEASURED,
            ClaimConsistency.INCONCLUSIVE,
            ValidationStatus.INCONCLUSIVE,
            ProbeVerdict.OPERATOR_UNAVAILABLE,
            ClaimStatus.UNAVAILABLE,
        )

    if not probe_valid or not residual_distinct:
        return (
            ProbeStatus.INVALID_PROBE,
            MeasurementStatus.INVALID,
            ObservedResult.UNMEASURED,
            ClaimConsistency.INCONCLUSIVE,
            ValidationStatus.INCONCLUSIVE,
            ProbeVerdict.PROBE_INVALID,
            ClaimStatus.INVALID_PROBE,
        )

    if bures is None or not math.isfinite(bures) or bures < -1e-12:
        return (
            ProbeStatus.EXECUTED,
            MeasurementStatus.INVALID,
            ObservedResult.UNMEASURED,
            ClaimConsistency.INCONCLUSIVE,
            ValidationStatus.FAIL,
            ProbeVerdict.PROBE_INVALID,
            ClaimStatus.INVALID_PROBE,
        )

    if (density_a.validity == DensityValidity.INVALID
            or density_b.validity == DensityValidity.INVALID):
        return (
            ProbeStatus.EXECUTED,
            MeasurementStatus.INVALID,
            ObservedResult.UNMEASURED,
            ClaimConsistency.INCONCLUSIVE,
            ValidationStatus.FAIL,
            ProbeVerdict.PROBE_INVALID,
            ClaimStatus.INVALID_PROBE,
        )

    observed = (ObservedResult.DISTINGUISHABLE
                if bures > DISTINGUISHABILITY_FLOOR
                else ObservedResult.COLLAPSED)

    if probe.claimed_class == LatentClass.LINEAR_METRIC:
        verdict = (ProbeVerdict.DISTINGUISHABILITY_OBSERVED
                   if observed == ObservedResult.DISTINGUISHABLE
                   else ProbeVerdict.LATENT_COLLAPSE_OBSERVED)
        consistency = (ClaimConsistency.CONSISTENT
                       if observed == ObservedResult.DISTINGUISHABLE
                       else ClaimConsistency.CONTRADICTS)
    else:
        verdict = (ProbeVerdict.SCALAR_COLLAPSE_OBSERVED
                   if observed == ObservedResult.COLLAPSED
                   else ProbeVerdict.UNEXPECTED_DISTINGUISHABILITY)
        consistency = (ClaimConsistency.CONSISTENT
                       if observed == ObservedResult.COLLAPSED
                       else ClaimConsistency.CONTRADICTS)

    # Validation requires claim consistency AND no canonical namespace mismatch
    validation = (
        ValidationStatus.PASS
        if (consistency == ClaimConsistency.CONSISTENT and token_namespace_mismatch is not True)
        else ValidationStatus.FAIL
    )
    claim_status = (ClaimStatus.PASS if consistency == ClaimConsistency.CONSISTENT
                    else ClaimStatus.FAIL)

    return (
        ProbeStatus.EXECUTED,
        MeasurementStatus.VALID,
        observed,
        consistency,
        validation,
        verdict,
        claim_status,
    )


# ==================================================================================================
# Chain instrumentation
# ==================================================================================================

def _build_chain(
    residual: Mapping[str, Any],
    snap_a: Any, snap_b: Any,
    density_a: DensityMatrixDiagnostics, density_b: DensityMatrixDiagnostics,
    density_cmp: Mapping[str, Any],
    bures: float | None,
) -> tuple[tuple[ChainStage, ...], str | None]:
    stages: list[ChainStage] = []

    # Stage 1: physical input (by construction; caller has already checked)
    stages.append(ChainStage("physical_input", True, {"note": "A and B constructed distinct"}))

    # Stage 2: residual
    residual_differs = bool(residual.get("distinct", False))
    stages.append(ChainStage("residual", residual_differs, {
        "max_abs_diff": residual.get("max_abs_diff"),
        "rms_diff": residual.get("rms_diff"),
        "array_l2_diff": residual.get("array_l2_diff"),
    }))

    # Stage 3: latent structure (from snapshot scalars)
    ent_a = _finite_or_none(getattr(snap_a, "latent_entropy_nats", None))
    ent_b = _finite_or_none(getattr(snap_b, "latent_entropy_nats", None))
    hs_a = _finite_or_none(getattr(snap_a, "latent_hs_norm", None))
    hs_b = _finite_or_none(getattr(snap_b, "latent_hs_norm", None))
    if ent_a is not None and ent_b is not None and hs_a is not None and hs_b is not None:
        ent_diff = abs(ent_a - ent_b)
        hs_diff = abs(hs_a - hs_b)
        latent_differs = (ent_diff > 1e-8) or (hs_diff > 1e-8)
        stages.append(ChainStage("latent_structure", latent_differs, {
            "entropy_diff": ent_diff, "hs_norm_diff": hs_diff,
            "entropy_a": ent_a, "entropy_b": ent_b,
            "hs_norm_a": hs_a, "hs_norm_b": hs_b,
        }))
    else:
        stages.append(ChainStage("latent_structure", None, {"note": "scalars not exposed"}))

    # Stage 4: token registration
    tok_a = str(getattr(snap_a, "token", ""))
    tok_b = str(getattr(snap_b, "token", ""))
    tokens_distinct = (tok_a != tok_b)
    stages.append(ChainStage("token_registration", tokens_distinct, {
        "token_a": tok_a, "token_b": tok_b,
    }))

    # Stage 5: density matrix (prefer direct matrix Frobenius diff over eigenvalues alone)
    density_differs: bool | None = None
    if density_a.available and density_b.available:
        if density_cmp.get("shape_compatible") is False:
            density_differs = True
        elif "matrix_frobenius_diff" in density_cmp and density_cmp["matrix_frobenius_diff"] is not None:
            density_differs = (density_cmp["matrix_frobenius_diff"] > 1e-8)
        elif "eigenvalue_l2_diff" in density_cmp and density_cmp["eigenvalue_l2_diff"] is not None:
            density_differs = (density_cmp["eigenvalue_l2_diff"] > 1e-8)
    elif density_a.inferred_structure is not None and density_b.inferred_structure is not None:
        kind_match = density_cmp.get("inferred_kind_match")
        if kind_match is not None:
            density_differs = not kind_match
    stages.append(ChainStage("density_matrix", density_differs, dict(density_cmp)))

    # Stage 6: Bures
    bures_differs: bool | None = None if bures is None else (bures > DISTINGUISHABILITY_FLOOR)
    stages.append(ChainStage("bures", bures_differs,
                             {"bures_distance": bures,
                              "floor": DISTINGUISHABILITY_FLOOR}))

    # Determine earliest stage at which A and B become indistinguishable
    earliest: str | None = None
    for stage in stages:
        if stage.differs is False:
            earliest = stage.name
            break
        if stage.differs is None and stage.name == "density_matrix":
            if stage.metric.get("inferred_kind_match") is True:
                earliest = stage.name
                break

    return tuple(stages), earliest


# ==================================================================================================
# Single probe execution
# ==================================================================================================

def _make_unavailable_engine_outcome(
    engine_label: str, canonical_op_id: str, err: str | None,
) -> EngineOutcome:
    return EngineOutcome(
        engine=engine_label, interface=None,
        operator_engine=engine_label, snapshot_engine=engine_label,
        engine_consistency_ok=True,
        residual={}, snapshot_a={}, snapshot_b={},
        density_a=DensityMatrixDiagnostics(False, DensityValidity.UNAVAILABLE, "unavailable"),
        density_b=DensityMatrixDiagnostics(False, DensityValidity.UNAVAILABLE, "unavailable"),
        density_comparison={}, token_namespace_a=None, token_namespace_b=None,
        canonical_operator_id=canonical_op_id,
        token_namespace_mismatch=None, comparison=None,
        bures_distance=None, uhlmann_fidelity=None,
        probe_status=ProbeStatus.UNAVAILABLE,
        measurement_status=MeasurementStatus.UNAVAILABLE,
        observed_result=ObservedResult.UNMEASURED,
        claim_consistency=ClaimConsistency.INCONCLUSIVE,
        validation_status=ValidationStatus.INCONCLUSIVE,
        verdict=ProbeVerdict.OPERATOR_UNAVAILABLE,
        chain=(), earliest_indistinguishable_stage=None,
        diagnostic=err,
    )


def _execute_probe(
    engines: Sequence[tuple[str, Any]],
    probe: OperatorProbe,
    ws_clients: Mapping[str, HsoWorkspaceClient],
    shape: tuple[int, int, int],
    dx: float,
    mode: str,
    epsilon: float,
) -> ProbeOutcome:
    canonical_id = _canonical_op_id(probe.op_id)
    contract = OPERATOR_CONTRACTS.get(probe.scro_name)
    fn = getattr(SCRO, probe.scro_name, None)
    sig = _signature_summary(fn) if callable(fn) else None

    if not callable(fn):
        return ProbeOutcome(
            probe=probe, canonical_op_id=canonical_id, contract=contract,
            probe_status=ProbeStatus.UNAVAILABLE,
            measurement_status=MeasurementStatus.UNAVAILABLE,
            observed_result=ObservedResult.UNMEASURED,
            claim_consistency=ClaimConsistency.INCONCLUSIVE,
            validation_status=ValidationStatus.INCONCLUSIVE,
            claim_status=ClaimStatus.UNAVAILABLE,
            primary_verdict=ProbeVerdict.OPERATOR_UNAVAILABLE,
            primary_engine=None, per_engine={}, signature=sig,
            probe_construction={}, epsilon_sweep=None,
        )

    fields_a, _, _ = _build_probe_fields(
        fn, shape, dx, perturbed=False, mode=mode, epsilon=epsilon, contract=contract
    )
    fields_b, multipliers, construction = _build_probe_fields(
        fn, shape, dx, perturbed=True, mode=mode, epsilon=epsilon, contract=contract
    )

    # Fail closed if no family was perturbed
    if not multipliers:
        return ProbeOutcome(
            probe=probe, canonical_op_id=canonical_id, contract=contract,
            probe_status=ProbeStatus.INVALID_PROBE,
            measurement_status=MeasurementStatus.INVALID,
            observed_result=ObservedResult.UNMEASURED,
            claim_consistency=ClaimConsistency.INCONCLUSIVE,
            validation_status=ValidationStatus.INCONCLUSIVE,
            claim_status=ClaimStatus.INVALID_PROBE,
            primary_verdict=ProbeVerdict.PROBE_INVALID,
            primary_engine=None, per_engine={}, signature=sig,
            probe_construction=construction, epsilon_sweep=None,
        )

    input_l2_diff = _finite_or_none(construction.get("input_l2_diff"))
    input_max_diff = _finite_or_none(construction.get("input_max_abs_diff"))

    per_engine: dict[str, EngineOutcome] = {}
    primary_engine: str | None = None
    primary_eo: EngineOutcome | None = None

    for engine_label, engine in engines:
        ws = ws_clients.get(engine_label) or HsoWorkspaceClient(engine=engine)
        rec_a, rec_b, err, iface = _invoke_on_engine(
            fn, engine, fields_a, fields_b, contract=contract
        )

        if err is not None:
            per_engine[engine_label] = _make_unavailable_engine_outcome(
                engine_label, canonical_id, err
            )
            continue

        residual = _residual_comparison(
            rec_a, rec_b, input_l2_diff=input_l2_diff, input_max_abs_diff=input_max_diff
        )
        if not residual.get("distinct", False):
            per_engine[engine_label] = EngineOutcome(
                engine=engine_label, interface=iface,
                operator_engine=engine_label, snapshot_engine=engine_label,
                engine_consistency_ok=True,
                residual=residual, snapshot_a={}, snapshot_b={},
                density_a=DensityMatrixDiagnostics(False, DensityValidity.UNAVAILABLE, "unavailable"),
                density_b=DensityMatrixDiagnostics(False, DensityValidity.UNAVAILABLE, "unavailable"),
                density_comparison={}, token_namespace_a=None, token_namespace_b=None,
                canonical_operator_id=canonical_id,
                token_namespace_mismatch=None, comparison=None,
                bures_distance=None, uhlmann_fidelity=None,
                probe_status=ProbeStatus.INVALID_PROBE,
                measurement_status=MeasurementStatus.INVALID,
                observed_result=ObservedResult.UNMEASURED,
                claim_consistency=ClaimConsistency.INCONCLUSIVE,
                validation_status=ValidationStatus.INCONCLUSIVE,
                verdict=ProbeVerdict.PROBE_INVALID,
                chain=(), earliest_indistinguishable_stage=None,
                diagnostic=(
                    f"residuals indistinguishable (max_abs_diff={_fmt_sci(residual.get('max_abs_diff'))}, "
                    f"rms_diff={_fmt_sci(residual.get('rms_diff'))}, "
                    f"array_l2_diff={_fmt_sci(residual.get('array_l2_diff'))})"
                ),
            )
            continue

        snap_a = ws.extract_snapshot(rec_a)
        snap_b = ws.extract_snapshot(rec_b)
        cmp = ws.compare_states(snap_a.token, snap_b.token)
        d = _finite_or_none(getattr(cmp, "bures_distance", None))
        fid = _finite_or_none(getattr(cmp, "uhlmann_fidelity", None))

        # Density diagnostics
        density_a = _extract_density_diagnostics(snap_a, engine)
        density_b = _extract_density_diagnostics(snap_b, engine)
        density_cmp = _compare_densities(density_a, density_b)

        # Token namespace checked against CANONICAL operator identity (e.g. OP_15 -> OP_09)
        tok_a = str(snap_a.token)
        tok_b = str(snap_b.token)
        ns_a = _extract_token_op_number(tok_a)
        ns_b = _extract_token_op_number(tok_b)
        expected_canon_num = _probe_op_number(canonical_id)
        mismatch: bool | None = None
        if expected_canon_num is not None and (ns_a is not None or ns_b is not None):
            mismatch = any(ns != expected_canon_num for ns in (ns_a, ns_b) if ns is not None)

        # Chain instrumentation
        chain, earliest = _build_chain(
            residual, snap_a, snap_b, density_a, density_b, density_cmp, d
        )

        (
            probe_status,
            measurement_status,
            observed_result,
            claim_consistency,
            validation_status,
            verdict,
            _,
        ) = _evaluate_evidence_statuses(
            probe=probe,
            bures=d,
            residual_distinct=True,
            probe_valid=True,
            operator_available=True,
            density_a=density_a,
            density_b=density_b,
            token_namespace_mismatch=mismatch,
        )

        diag_parts: list[str] = []
        if verdict in (ProbeVerdict.LATENT_COLLAPSE_OBSERVED, ProbeVerdict.SCALAR_COLLAPSE_OBSERVED) and earliest:
            diag_parts.append(
                f"residual differs (max_abs_diff={_fmt_sci(residual.get('max_abs_diff'))}, "
                f"rms_diff={_fmt_sci(residual.get('rms_diff'))}) but "
                f"latent Bures distance is {_fmt_sci(d)}; earliest loss stage: {earliest}"
            )
        if measurement_status == MeasurementStatus.INVALID:
            diag_parts.append(
                f"invalid measurement (density_a={density_a.validity.value}, "
                f"density_b={density_b.validity.value}, bures={_fmt_sci(d)})"
            )
        if mismatch:
            diag_parts.append(
                f"token namespace mismatch: expected {canonical_id}, got OP{ns_a}/OP{ns_b}"
            )

        eo = EngineOutcome(
            engine=engine_label, interface=iface,
            operator_engine=engine_label, snapshot_engine=engine_label,
            engine_consistency_ok=True,
            residual=residual,
            snapshot_a={"token": tok_a,
                        "latent_entropy_nats": _finite_or_none(getattr(snap_a, "latent_entropy_nats", None)),
                        "latent_hs_norm": _finite_or_none(getattr(snap_a, "latent_hs_norm", None))},
            snapshot_b={"token": tok_b,
                        "latent_entropy_nats": _finite_or_none(getattr(snap_b, "latent_entropy_nats", None)),
                        "latent_hs_norm": _finite_or_none(getattr(snap_b, "latent_hs_norm", None))},
            density_a=density_a, density_b=density_b, density_comparison=density_cmp,
            token_namespace_a=(f"OP{ns_a}" if ns_a is not None else None),
            token_namespace_b=(f"OP{ns_b}" if ns_b is not None else None),
            canonical_operator_id=canonical_id,
            token_namespace_mismatch=mismatch,
            comparison={"method": str(cmp.method),
                        "bures_distance": d,
                        "uhlmann_fidelity": fid},
            bures_distance=d, uhlmann_fidelity=fid,
            probe_status=probe_status,
            measurement_status=measurement_status,
            observed_result=observed_result,
            claim_consistency=claim_consistency,
            validation_status=validation_status,
            verdict=verdict, chain=chain, earliest_indistinguishable_stage=earliest,
            diagnostic=("; ".join(diag_parts) if diag_parts else None),
        )
        per_engine[engine_label] = eo

        if primary_engine is None:
            primary_engine = engine_label
            primary_eo = eo

    if primary_eo is not None:
        p_status = primary_eo.probe_status
        m_status = primary_eo.measurement_status
        obs_res = primary_eo.observed_result
        c_cons = primary_eo.claim_consistency
        v_status = primary_eo.validation_status
        p_verdict = primary_eo.verdict
        c_status = (ClaimStatus.PASS if c_cons == ClaimConsistency.CONSISTENT
                    else ClaimStatus.FAIL if c_cons == ClaimConsistency.CONTRADICTS
                    else ClaimStatus.INVALID_PROBE)
    else:
        # All engines failed invocation or produced invalid probes
        any_invalid = any(eo.verdict == ProbeVerdict.PROBE_INVALID for eo in per_engine.values())
        p_status = ProbeStatus.INVALID_PROBE if any_invalid else ProbeStatus.UNAVAILABLE
        m_status = MeasurementStatus.INVALID if any_invalid else MeasurementStatus.UNAVAILABLE
        obs_res = ObservedResult.UNMEASURED
        c_cons = ClaimConsistency.INCONCLUSIVE
        v_status = ValidationStatus.INCONCLUSIVE
        p_verdict = ProbeVerdict.PROBE_INVALID if any_invalid else ProbeVerdict.OPERATOR_UNAVAILABLE
        c_status = ClaimStatus.INVALID_PROBE if any_invalid else ClaimStatus.UNAVAILABLE

    return ProbeOutcome(
        probe=probe, canonical_op_id=canonical_id, contract=contract,
        probe_status=p_status, measurement_status=m_status,
        observed_result=obs_res, claim_consistency=c_cons,
        validation_status=v_status, claim_status=c_status,
        primary_verdict=p_verdict, primary_engine=primary_engine,
        per_engine=per_engine, signature=sig,
        probe_construction=construction, epsilon_sweep=None,
    )


def _run_mode_matrix(
    probe: OperatorProbe,
    primary_engine_label: str,
    primary_engine: Any,
    ws: HsoWorkspaceClient,
    shape: tuple[int, int, int],
    dx: float,
    primary_mode: str,
    primary_eo: EngineOutcome | None,
) -> tuple[dict[str, dict[str, Any]], bool | None]:
    matrix: dict[str, dict[str, Any]] = {}
    for m in PROBE_MODES:
        if m == primary_mode and primary_eo is not None:
            matrix[m] = {
                "probe_status": primary_eo.probe_status.value,
                "measurement_status": primary_eo.measurement_status.value,
                "observed_result": primary_eo.observed_result.value,
                "claim_consistency": primary_eo.claim_consistency.value,
                "bures_distance": primary_eo.bures_distance,
                "verdict": primary_eo.verdict.value,
            }
            continue
        res = _execute_probe(
            [(primary_engine_label, primary_engine)],
            probe, {primary_engine_label: ws}, shape, dx, m, PROBE_EPS,
        )
        eo = res.per_engine.get(primary_engine_label)
        matrix[m] = {
            "probe_status": res.probe_status.value,
            "measurement_status": res.measurement_status.value,
            "observed_result": res.observed_result.value,
            "claim_consistency": res.claim_consistency.value,
            "bures_distance": eo.bures_distance if eo else None,
            "verdict": res.primary_verdict.value,
        }

    observed_vals = {
        entry["observed_result"] for entry in matrix.values()
        if entry["observed_result"] != ObservedResult.UNMEASURED.value
    }
    mode_consistent = (len(observed_vals) == 1) if observed_vals else None
    return matrix, mode_consistent


# ==================================================================================================
# Epsilon sweep (strict coverage & explicit response regimes)
# ==================================================================================================

def _loglog_slope(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    xs_arr = np.asarray(xs, dtype=float)
    ys_arr = np.asarray(ys, dtype=float)
    mask = (xs_arr > 0) & (ys_arr > 0) & np.isfinite(xs_arr) & np.isfinite(ys_arr)
    if int(mask.sum()) < 2:
        return None
    lx = np.log(xs_arr[mask])
    ly = np.log(ys_arr[mask])
    lx_mean, ly_mean = lx.mean(), ly.mean()
    denom = float(np.sum((lx - lx_mean) ** 2))
    if denom < 1e-15:
        return None
    return _finite_or_none(np.sum((lx - lx_mean) * (ly - ly_mean)) / denom)


def _epsilon_sweep(
    fn: Any, engine_label: str, engine: Any, ws: HsoWorkspaceClient,
    shape: tuple[int, int, int], dx: float, mode: str,
    contract: OperatorContract | None = None,
) -> EpsilonSweepAnalysis:
    points: list[EpsilonSweepPoint] = []
    for eps in EPSILON_SWEEP_VALUES:
        fields_a, _, _ = _build_probe_fields(
            fn, shape, dx, perturbed=False, mode=mode, epsilon=eps, contract=contract
        )
        fields_b, mult, construction = _build_probe_fields(
            fn, shape, dx, perturbed=True, mode=mode, epsilon=eps, contract=contract
        )
        if not mult:
            points.append(EpsilonSweepPoint(
                epsilon=eps, status="probe_invalid", error="no field family perturbed",
                residual_max_abs_diff=None, residual_rms_diff=None,
                bures_distance=None, uhlmann_fidelity=None,
                latent_structure_a=None, latent_structure_b=None,
            ))
            continue

        rec_a, rec_b, err, _ = _invoke_on_engine(fn, engine, fields_a, fields_b, contract=contract)
        if err is not None:
            points.append(EpsilonSweepPoint(
                epsilon=eps, status="call_failed", error=err,
                residual_max_abs_diff=None, residual_rms_diff=None,
                bures_distance=None, uhlmann_fidelity=None,
                latent_structure_a=None, latent_structure_b=None,
            ))
            continue

        residual = _residual_comparison(
            rec_a, rec_b,
            input_l2_diff=_finite_or_none(construction.get("input_l2_diff")),
            input_max_abs_diff=_finite_or_none(construction.get("input_max_abs_diff")),
        )
        res_max = _finite_or_none(residual.get("max_abs_diff"))
        res_rms = _finite_or_none(residual.get("rms_diff"))
        if not residual.get("distinct", False):
            points.append(EpsilonSweepPoint(
                epsilon=eps, status="residual_indistinguishable",
                error="residual difference below floor",
                residual_max_abs_diff=res_max, residual_rms_diff=res_rms,
                bures_distance=None, uhlmann_fidelity=None,
                latent_structure_a=None, latent_structure_b=None,
            ))
            continue

        snap_a = ws.extract_snapshot(rec_a)
        snap_b = ws.extract_snapshot(rec_b)
        cmp = ws.compare_states(snap_a.token, snap_b.token)
        bures = _finite_or_none(getattr(cmp, "bures_distance", None))
        fid = _finite_or_none(getattr(cmp, "uhlmann_fidelity", None))

        ent_a = _finite_or_none(getattr(snap_a, "latent_entropy_nats", None))
        hs_a = _finite_or_none(getattr(snap_a, "latent_hs_norm", None))
        ent_b = _finite_or_none(getattr(snap_b, "latent_entropy_nats", None))
        hs_b = _finite_or_none(getattr(snap_b, "latent_hs_norm", None))
        struct_a = _infer_structure(ent_a, hs_a)
        struct_b = _infer_structure(ent_b, hs_b)

        status = "ok" if (bures is not None and bures >= -1e-12) else "measurement_invalid"
        points.append(EpsilonSweepPoint(
            epsilon=eps, status=status,
            error=(None if status == "ok" else f"invalid bures_distance={bures}"),
            residual_max_abs_diff=res_max,
            residual_rms_diff=res_rms,
            bures_distance=bures,
            uhlmann_fidelity=fid,
            latent_structure_a=struct_a, latent_structure_b=struct_b,
        ))

    attempted = len(points)
    valid_phys = [p for p in points if p.residual_max_abs_diff is not None and p.residual_max_abs_diff > 0]
    valid_lat_pts = [p for p in points if p.status == "ok" and p.bures_distance is not None]
    missing = attempted - len(valid_lat_pts)
    coverage_complete = (attempted == len(EPSILON_SWEEP_VALUES) and missing == 0)

    phys_slope = _loglog_slope(
        [p.epsilon for p in valid_phys],
        [p.residual_max_abs_diff for p in valid_phys if p.residual_max_abs_diff is not None],
    )
    # Never substitute 0.0 for missing Bures measurements; compute slope only over valid positive points
    pos_lat_pts = [p for p in valid_lat_pts if p.bures_distance is not None and p.bures_distance > 0]
    latent_slope = _loglog_slope(
        [p.epsilon for p in pos_lat_pts],
        [p.bures_distance for p in pos_lat_pts if p.bures_distance is not None],
    )

    phys_linear = (phys_slope is not None and abs(phys_slope - 1.0) < LINEARITY_SLOPE_TOLERANCE)
    latent_linear = (latent_slope is not None and abs(latent_slope - 1.0) < LINEARITY_SLOPE_TOLERANCE)

    all_zero: bool | None = None
    if valid_lat_pts:
        all_zero = (coverage_complete and all(
            p.bures_distance is not None and p.bures_distance <= DISTINGUISHABILITY_FLOOR
            for p in valid_lat_pts
        ))

    threshold: float | None = None
    positive_eps = [p.epsilon for p in valid_lat_pts
                    if p.bures_distance is not None and p.bures_distance > DISTINGUISHABILITY_FLOOR]
    zero_eps = [p.epsilon for p in valid_lat_pts
                if p.bures_distance is not None and p.bures_distance <= DISTINGUISHABILITY_FLOOR]
    if positive_eps and zero_eps:
        threshold = float(min(positive_eps))

    if not valid_lat_pts or not coverage_complete and not all_zero and len(valid_lat_pts) < 2:
        regime = "insufficient_coverage"
        diag = (f"incomplete sweep coverage ({len(valid_lat_pts)}/{attempted} valid latent points; "
                f"{missing} missing)")
    elif all_zero:
        regime = "collapsed"
        diag = "latent collapse at every tested amplitude"
    elif threshold is not None:
        regime = "threshold"
        diag = f"threshold behaviour: collapse below eps={threshold:g}, distinguishable above"
    elif latent_linear:
        regime = "linear"
        diag = "latent response approximately linear in epsilon"
    elif latent_slope is not None and abs(latent_slope) < 0.05 and positive_eps:
        mean_b = float(np.mean([p.bures_distance for p in valid_lat_pts if p.bures_distance is not None]))
        regime = "scale_invariant_nonzero"
        diag = (f"scale-invariant nonzero latent (mean D_B={mean_b:.4f}, "
                f"latent_slope={latent_slope:.2e}); expected projective invariance tracking "
                f"direction/support rather than amplitude")
    elif not coverage_complete:
        regime = "insufficient_coverage"
        diag = f"incomplete sweep coverage ({len(valid_lat_pts)}/{attempted} valid)"
    else:
        regime = "nonlinear_nonzero"
        diag = f"nonlinear nonzero latent response (latent_slope={_fmt_sci(latent_slope)})"

    return EpsilonSweepAnalysis(
        points=tuple(points),
        attempted_count=attempted,
        valid_physical_count=len(valid_phys),
        valid_latent_count=len(valid_lat_pts),
        missing_count=missing,
        coverage_complete=coverage_complete,
        physical_slope=phys_slope,
        latent_slope=latent_slope,
        physical_is_linear=phys_linear,
        latent_is_linear=latent_linear,
        collapse_at_all_epsilons=all_zero,
        threshold_epsilon=threshold,
        response_regime=regime,
        diagnostic=diag,
    )


# ==================================================================================================
# Meta-checks: Richardson convergence, scheme validation, alias check, Bures invariants
# ==================================================================================================

def _analytic_r3_z_modulated_diag(z: np.ndarray, eps: float, k: float) -> np.ndarray:
    """
    Exact analytic 3D Ricci scalar R_3 for the diagonal metric
      ds^2 = f(z) dx^2 + dy^2 + dz^2,  f(z) = 1 + eps * sin(k * z).
    R_3(z) = -f''(z)/f(z) + (f'(z))^2 / (2 * f(z)^2).
    """
    f = 1.0 + eps * np.sin(k * z)
    fp = eps * k * np.cos(k * z)
    fpp = -eps * (k ** 2) * np.sin(k * z)
    return (-fpp / f) + (fp ** 2) / (2.0 * (f ** 2))


def _three_grid_orders(residuals: Sequence[float], noise_floor: float) -> list[float]:
    orders: list[float] = []
    for i in range(len(residuals) - 2):
        r0, r1, r2 = residuals[i], residuals[i + 1], residuals[i + 2]
        d1 = abs(r0 - r1)
        d2 = abs(r1 - r2)
        if (not math.isfinite(d1) or not math.isfinite(d2)
                or d1 < noise_floor or d2 < noise_floor):
            continue
        orders.append(math.log(d1 / d2) / math.log(2.0))
    return orders


def _measure_qr_op03(engine: Any) -> dict[str, Any]:
    L, k, eps = 1.0, 2.0 * math.pi, 1e-4
    resolutions = (16, 32, 64, 128)
    residuals: list[float] = []
    exact_r3_max_list: list[float] = []

    for n in resolutions:
        z_coords = np.linspace(0.0, L, n, endpoint=False)
        gamma = _flat_metric3((n, n, n))
        # Modulate gamma_xx along axis 2 (z): yields a genuinely curved 3-metric
        # with nonzero continuum R_3 (~3.9482e-3).
        gamma[0, 0] += eps * np.sin(k * z_coords)[None, None, :]
        exact_r3_max_list.append(float(np.max(np.abs(_analytic_r3_z_modulated_diag(z_coords, eps, k)))))
        try:
            rec = SCRO.evaluate_hamiltonian_from_fields(
                engine, gamma=gamma, K=np.zeros((3, 3, n, n, n)),
                rho_adm=np.zeros((n, n, n)), dx=L / n,
            )
            residuals.append(float(rec.max_abs_residual))
        except Exception as exc:
            return {"resolutions": list(resolutions), "residuals": residuals,
                    "three_grid_richardson_orders": [],
                    "three_grid_richardson_q_r": None,
                    "self_convergence_q_r": None, "paper_test_method_q_r": None,
                    "design_order": DESIGN_ORDER_OP03,
                    "asymptotic_regime_reached": False,
                    "self_convergence_within_tolerance": False,
                    "consistent_with_paper_test": None,
                    "reason": f"call failed at n={n}: {type(exc).__name__}: {exc}"}

    r16, r32 = residuals[0], residuals[1]
    paper_q = (
        math.log(r16 / r32) / math.log(2.0)
        if (math.isfinite(r16) and math.isfinite(r32) and r16 > 0 and r32 > 0)
        else None
    )

    # 3-grid Richardson estimates (eliminates R_continuum without treating finest grid as exact)
    three_grid = _three_grid_orders(residuals, NOISE_FLOOR_QR)
    three_grid_q = float(np.mean(three_grid)) if three_grid else None
    order_stability = (abs(three_grid[-1] - three_grid[-2])
                       if len(three_grid) >= 2 else None)
    asymptotic_ok = bool(
        three_grid_q is not None
        and abs(three_grid_q - DESIGN_ORDER_OP03) <= QR_TOLERANCE
        and (order_stability is None or order_stability <= QR_TOLERANCE)
    )

    # Noise-floor sensitivity
    noise_sensitivity: dict[str, float | None] = {}
    for nf in (1e-12, 1e-10, 1e-8):
        orders_nf = _three_grid_orders(residuals, nf)
        noise_sensitivity[f"{nf:.0e}"] = float(np.mean(orders_nf)) if orders_nf else None

    # Finest-grid proxy (kept for continuity, explicitly marked as non-continuum proxy)
    r_finest = residuals[-1]
    errors_vs_finest = [abs(r - r_finest) for r in residuals[:-1]]
    pairwise_vs_finest: list[float] = []
    for i in range(len(errors_vs_finest) - 1):
        e_lo, e_hi = errors_vs_finest[i], errors_vs_finest[i + 1]
        if (not math.isfinite(e_lo) or not math.isfinite(e_hi)
                or e_lo < NOISE_FLOOR_QR or e_hi < NOISE_FLOOR_QR):
            continue
        pairwise_vs_finest.append(math.log(e_lo / e_hi) / math.log(2.0))
    self_q = float(np.mean(pairwise_vs_finest)) if pairwise_vs_finest else None

    # Analytic continuum R_3 comparison (when residual scale matches |R_3| normalization)
    exact_finest = exact_r3_max_list[-1]
    norm_ratio = r_finest / exact_finest if exact_finest > 0 else None
    continuum_errors: list[float] | None = None
    continuum_orders: list[float] | None = None
    if norm_ratio is not None and abs(norm_ratio - 1.0) < 0.05:
        continuum_errors = [abs(r - ex) for r, ex in zip(residuals, exact_r3_max_list)]
        continuum_orders = []
        for i in range(len(continuum_errors) - 1):
            e_lo, e_hi = continuum_errors[i], continuum_errors[i + 1]
            if e_lo >= NOISE_FLOOR_QR and e_hi >= NOISE_FLOOR_QR:
                continuum_orders.append(math.log(e_lo / e_hi) / math.log(2.0))

    return {
        "resolutions": list(resolutions),
        "residuals": residuals,
        "three_grid_richardson_orders": three_grid,
        "three_grid_richardson_q_r": three_grid_q,
        "observed_order_stability": order_stability,
        "asymptotic_regime_reached": asymptotic_ok,
        "noise_floor_sensitivity": noise_sensitivity,
        "finest_grid_proxy_errors": errors_vs_finest,
        "self_convergence_q_r": self_q,
        "finest_grid_is_not_continuum": True,
        "continuum_reference_r3_max": exact_finest,
        "continuum_normalization_ratio": norm_ratio,
        "continuum_errors": continuum_errors,
        "continuum_convergence_orders": continuum_orders,
        "paper_test_method_q_r": paper_q,
        "design_order": DESIGN_ORDER_OP03,
        "self_convergence_within_tolerance": (
            three_grid_q is not None and abs(three_grid_q - DESIGN_ORDER_OP03) <= QR_TOLERANCE
        ),
        "consistent_with_paper_test": (
            paper_q is not None and abs(paper_q - DESIGN_ORDER_OP03) <= QR_TOLERANCE
        ),
        "note": (
            "Metric has nonzero continuum R_3 (~3.948e-3), so raw log2(r16/r32) is ~0. "
            "Three-grid Richardson estimates eliminate R_continuum directly without "
            "treating the finest grid as an exact continuum solution."
        ),
        "reason": None if (three_grid or pairwise_vs_finest) else "noise_dominated",
    }


def _check_scheme_independence() -> dict[str, Any]:
    factories = ("StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO")
    resolutions = (8, 16, 32)
    L, k, eps = 1.0, 2.0 * math.pi, 1e-3
    results: dict[str, dict[str, Any]] = {}

    exact_r3_32 = float(
        np.max(np.abs(_analytic_r3_z_modulated_diag(np.linspace(0.0, L, 32, endpoint=False), eps, k)))
    )

    for name in factories:
        cls = getattr(SCRO, name, None)
        if cls is None:
            results[name] = {"available": False}
            continue
        res_by_n: dict[str, float | None] = {}
        res_seq: list[float] = []
        boundary_vals: list[Any] = []
        err_msg: str | None = None
        for n in resolutions:
            shape = (n, n, n)
            x = np.linspace(0.0, L, n, endpoint=False)
            gamma = _flat_metric3(shape)
            gamma[0, 0] += eps * np.sin(k * x)[None, None, :]
            try:
                eng = cls(dx=L / n, target_dim=9)
                boundary_vals.append(getattr(eng, "boundary", "periodic"))
                rec = SCRO.evaluate_hamiltonian_from_fields(
                    eng, gamma=gamma, K=np.zeros((3, 3) + shape),
                    rho_adm=np.zeros(shape), dx=L / n,
                )
                val = float(rec.max_abs_residual)
                res_by_n[str(n)] = val
                res_seq.append(val)
            except Exception as exc:
                res_by_n[str(n)] = None
                err_msg = f"{type(exc).__name__}: {exc}"

        three_grid = _three_grid_orders(res_seq, NOISE_FLOOR_QR) if len(res_seq) == 3 else []
        r16 = res_by_n.get("16")
        r32 = res_by_n.get("32")
        rel_err_vs_analytic = (
            abs(r32 - exact_r3_32) / exact_r3_32
            if (r32 is not None and exact_r3_32 > 0)
            else None
        )
        results[name] = {
            "available": True,
            "residual_at_16": r16,
            "residual_at_32": r32,
            "residuals_by_resolution": res_by_n,
            "three_grid_order": three_grid[0] if three_grid else None,
            "normalized_diff_vs_analytic_r3_at_32": rel_err_vs_analytic,
            "boundary_consistent": all(b == "periodic" for b in boundary_vals) if boundary_vals else None,
            "error": err_msg,
        }

    # Reference scheme at n=32 (prefer FourierSpectralSCRO if available)
    ref_scheme = None
    ref_r32 = None
    for candidate in ("FourierSpectralSCRO", "HighOrderFD6SCRO", "StandardGridSCRO"):
        r32 = results.get(candidate, {}).get("residual_at_32")
        if r32 is not None:
            ref_scheme = candidate
            ref_r32 = r32
            break

    cross_scheme_diffs_32: dict[str, float | None] = {}
    for name, info in results.items():
        r32 = info.get("residual_at_32")
        if r32 is not None and ref_r32 is not None:
            cross_scheme_diffs_32[name] = abs(r32 - ref_r32) / max(abs(r32), abs(ref_r32), 1e-300)
        else:
            cross_scheme_diffs_32[name] = None

    # Descriptive ratio at n=16 (NOT used as acceptance criterion)
    vals_16 = [info.get("residual_at_16") for info in results.values()
               if info.get("residual_at_16") is not None]
    desc_ratio_16 = (max(vals_16) / max(min(vals_16), 1e-300)) if len(vals_16) >= 2 else None

    available_diffs = [d for d in cross_scheme_diffs_32.values() if d is not None]
    cross_agree_at_32 = bool(len(available_diffs) >= 2 and all(d < 1e-2 for d in available_diffs))

    # Require available FD schemes to show expected convergence OR already agree within 1e-3 of ref
    fd_checks_ok = True
    for fd_name, expected_min_order in (("StandardGridSCRO", 3.5), ("HighOrderFD6SCRO", 5.0)):
        info = results.get(fd_name, {})
        if not info.get("available"):
            continue
        order = info.get("three_grid_order")
        rel_diff = cross_scheme_diffs_32.get(fd_name)
        if order is not None:
            if order < expected_min_order and (rel_diff is None or rel_diff >= 1e-3):
                fd_checks_ok = False
        elif rel_diff is None or rel_diff >= 1e-3:
            fd_checks_ok = False

    validation_passed = bool(cross_agree_at_32 and fd_checks_ok)

    return {
        "resolutions_tested": list(resolutions),
        "reference_scheme": ref_scheme,
        "analytic_r3_max_at_32": exact_r3_32,
        "schemes": results,
        "cross_scheme_relative_diff_at_32": cross_scheme_diffs_32,
        "cross_scheme_agree_within_1pct_at_32": cross_agree_at_32,
        "validation_passed": validation_passed,
        "descriptive_ratio_max_min_at_16": desc_ratio_16,
        "nontrivial_field": True,
        "validation_note": (
            "Acceptance requires multi-resolution convergence and cross-scheme agreement "
            "(<1% at n=32) against reference; descriptive_ratio_max_min_at_16 is diagnostic only."
        ),
    }


def _verify_op15_op09_alias(
    engines: Sequence[tuple[str, Any]],
    ws_clients: Mapping[str, HsoWorkspaceClient],
    shape: tuple[int, int, int],
    dx: float,
) -> dict[str, Any]:
    fn_09 = getattr(SCRO, "evaluate_scalar_inflaton_field", None)
    fn_15 = getattr(SCRO, "evaluate_teukolsky_linearized_gravitational_wave", None)
    if not callable(fn_09) or not callable(fn_15):
        return {
            "verified": False,
            "status": "unavailable",
            "reason": "OP_09 or OP_15 callable unavailable",
        }

    engine_label, engine = engines[0]
    ws = ws_clients.get(engine_label) or HsoWorkspaceClient(engine=engine)
    c09 = OPERATOR_CONTRACTS.get("evaluate_scalar_inflaton_field")
    c15 = OPERATOR_CONTRACTS.get("evaluate_teukolsky_linearized_gravitational_wave")

    fields_09_a, _, _ = _build_probe_fields(fn_09, shape, dx, False, "field_family", PROBE_EPS, contract=c09)
    fields_09_b, _, _ = _build_probe_fields(fn_09, shape, dx, True, "field_family", PROBE_EPS, contract=c09)
    fields_15_a, _, _ = _build_probe_fields(fn_15, shape, dx, False, "field_family", PROBE_EPS, contract=c15)
    fields_15_b, _, _ = _build_probe_fields(fn_15, shape, dx, True, "field_family", PROBE_EPS, contract=c15)

    _, rec_09_b, err_09, _ = _invoke_on_engine(fn_09, engine, fields_09_a, fields_09_b, contract=c09)
    _, rec_15_b, err_15, _ = _invoke_on_engine(fn_15, engine, fields_15_a, fields_15_b, contract=c15)
    if err_09 is not None or err_15 is not None:
        return {
            "verified": False,
            "status": "call_failed",
            "error_op09": err_09,
            "error_op15": err_15,
        }

    snap_09 = ws.extract_snapshot(rec_09_b)
    snap_15 = ws.extract_snapshot(rec_15_b)
    ns_09 = _extract_token_op_number(str(snap_09.token))
    ns_15 = _extract_token_op_number(str(snap_15.token))
    cmp_cross = ws.compare_states(snap_09.token, snap_15.token)
    bures_09_15 = _finite_or_none(getattr(cmp_cross, "bures_distance", None))

    dens_09 = _extract_density_diagnostics(snap_09, engine)
    dens_15 = _extract_density_diagnostics(snap_15, engine)
    dens_cmp = _compare_densities(dens_09, dens_15)

    verified = bool(
        ns_09 == 9
        and ns_15 == 9
        and bures_09_15 is not None
        and bures_09_15 <= DISTINGUISHABILITY_FLOOR
    )

    return {
        "verified": verified,
        "status": "verified" if verified else "mismatch",
        "engine": engine_label,
        "same_python_callable": (fn_09 is fn_15),
        "token_op09": str(snap_09.token),
        "token_op15": str(snap_15.token),
        "token_namespace_op09": (f"OP{ns_09}" if ns_09 is not None else None),
        "token_namespace_op15": (f"OP{ns_15}" if ns_15 is not None else None),
        "cross_bures_distance_op09_vs_op15": bures_09_15,
        "density_comparison": dens_cmp,
    }


def _check_bures_invariants(
    engines: Sequence[tuple[str, Any]],
    ws_clients: Mapping[str, HsoWorkspaceClient],
    shape: tuple[int, int, int],
    dx: float,
) -> dict[str, Any]:
    engine_label, engine = engines[0]
    ws = ws_clients.get(engine_label) or HsoWorkspaceClient(engine=engine)
    op_name = "evaluate_adm_shift_momentum_constraint"
    fn = getattr(SCRO, op_name, None)
    contract = OPERATOR_CONTRACTS.get(op_name)
    if not callable(fn):
        return {"status": "unavailable", "reason": f"{op_name} unavailable"}

    fields_a, _, _ = _build_probe_fields(fn, shape, dx, False, "field_family", PROBE_EPS, contract=contract)
    fields_b, _, _ = _build_probe_fields(fn, shape, dx, True, "field_family", PROBE_EPS, contract=contract)
    fields_b_scaled, _, _ = _build_probe_fields(fn, shape, dx, True, "field_family", 10.0 * PROBE_EPS, contract=contract)
    fields_b_neg, _, _ = _build_probe_fields(fn, shape, dx, True, "field_family", -PROBE_EPS, contract=contract)

    rec_a, rec_b, err1, _ = _invoke_on_engine(fn, engine, fields_a, fields_b, contract=contract)
    rec_bs, rec_bn, err2, _ = _invoke_on_engine(fn, engine, fields_b_scaled, fields_b_neg, contract=contract)
    if err1 is not None or err2 is not None:
        return {"status": "unavailable", "error": err1 or err2}

    snap_a = ws.extract_snapshot(rec_a)
    snap_b = ws.extract_snapshot(rec_b)
    snap_bs = ws.extract_snapshot(rec_bs)
    snap_bn = ws.extract_snapshot(rec_bn)

    d_aa = _finite_or_none(ws.compare_states(snap_a.token, snap_a.token).bures_distance)
    d_ab = _finite_or_none(ws.compare_states(snap_a.token, snap_b.token).bures_distance)
    d_ba = _finite_or_none(ws.compare_states(snap_b.token, snap_a.token).bures_distance)
    d_scale = _finite_or_none(ws.compare_states(snap_b.token, snap_bs.token).bures_distance)
    d_sign = _finite_or_none(ws.compare_states(snap_b.token, snap_bn.token).bures_distance)

    identity_ok = (d_aa is not None and abs(d_aa) <= 1e-10)
    symmetry_ok = (d_ab is not None and d_ba is not None and abs(d_ab - d_ba) <= 1e-10)
    non_neg_ok = (d_ab is not None and d_ba is not None and d_ab >= -1e-12 and d_ba >= -1e-12)
    scale_inv_ok = (d_scale is not None and d_scale <= 1e-8)

    return {
        "status": "ok" if (identity_ok and symmetry_ok and non_neg_ok) else "failed",
        "probe_operator": op_name,
        "engine": engine_label,
        "bures_identity_d_aa": d_aa,
        "identity_ok": identity_ok,
        "bures_d_ab": d_ab,
        "bures_d_ba": d_ba,
        "symmetry_ok": symmetry_ok,
        "non_negativity_ok": non_neg_ok,
        "bures_projective_10x_scale": d_scale,
        "projective_scale_invariance_ok": scale_inv_ok,
        "bures_sign_reversal": d_sign,
    }


# ==================================================================================================
# Certificate and export
# ==================================================================================================

def _digest(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _density_dict(d: DensityMatrixDiagnostics) -> dict[str, Any]:
    return {
        "available": d.available,
        "validity": d.validity.value,
        "is_full_matrix": d.is_full_matrix,
        "shape": list(d.shape) if d.shape is not None else None,
        "validity_reasons": list(d.validity_reasons),
        "source": d.source,
        "trace": d.trace,
        "trace_imag": d.trace_imag,
        "trace_error": d.trace_error,
        "hermiticity_error": d.hermiticity_error,
        "min_eigenvalue": d.min_eigenvalue,
        "eigenvalues": list(d.eigenvalues) if d.eigenvalues is not None else None,
        "purity": d.purity,
        "entropy_nats": d.entropy_nats,
        "effective_rank": d.effective_rank,
        "algebraic_rank": d.algebraic_rank,
        "frobenius_norm": d.frobenius_norm,
        "inferred_structure": dict(d.inferred_structure) if d.inferred_structure else None,
    }


def _engine_outcome_dict(eo: EngineOutcome) -> dict[str, Any]:
    return {
        "probe_status": eo.probe_status.value,
        "measurement_status": eo.measurement_status.value,
        "observed_result": eo.observed_result.value,
        "claim_consistency": eo.claim_consistency.value,
        "validation_status": eo.validation_status.value,
        "verdict": eo.verdict.value,
        "interface": eo.interface,
        "operator_engine": eo.operator_engine,
        "snapshot_engine": eo.snapshot_engine,
        "engine_consistency_ok": eo.engine_consistency_ok,
        "residual": dict(eo.residual),
        "snapshot_a": dict(eo.snapshot_a),
        "snapshot_b": dict(eo.snapshot_b),
        "density_a": _density_dict(eo.density_a),
        "density_b": _density_dict(eo.density_b),
        "density_comparison": dict(eo.density_comparison),
        "token_namespace_a": eo.token_namespace_a,
        "token_namespace_b": eo.token_namespace_b,
        "canonical_operator_id": eo.canonical_operator_id,
        "token_namespace_mismatch": eo.token_namespace_mismatch,
        "comparison": dict(eo.comparison) if eo.comparison else None,
        "chain": [
            {"name": st.name, "differs": st.differs, "metric": dict(st.metric)}
            for st in eo.chain
        ],
        "earliest_indistinguishable_stage": eo.earliest_indistinguishable_stage,
        "diagnostic": eo.diagnostic,
    }


def _sweep_dict(sw: EpsilonSweepAnalysis) -> dict[str, Any]:
    return {
        "points": [
            {"epsilon": p.epsilon,
             "status": p.status,
             "error": p.error,
             "residual_max_abs_diff": p.residual_max_abs_diff,
             "residual_rms_diff": p.residual_rms_diff,
             "bures_distance": p.bures_distance,
             "uhlmann_fidelity": p.uhlmann_fidelity,
             "latent_structure_a": dict(p.latent_structure_a) if p.latent_structure_a else None,
             "latent_structure_b": dict(p.latent_structure_b) if p.latent_structure_b else None}
            for p in sw.points
        ],
        "attempted_count": sw.attempted_count,
        "valid_physical_count": sw.valid_physical_count,
        "valid_latent_count": sw.valid_latent_count,
        "missing_count": sw.missing_count,
        "coverage_complete": sw.coverage_complete,
        "physical_slope": sw.physical_slope,
        "latent_slope": sw.latent_slope,
        "physical_is_linear": sw.physical_is_linear,
        "latent_is_linear": sw.latent_is_linear,
        "collapse_at_all_epsilons": sw.collapse_at_all_epsilons,
        "threshold_epsilon": sw.threshold_epsilon,
        "response_regime": sw.response_regime,
        "diagnostic": sw.diagnostic,
    }


def _certificate(outcome: ProbeOutcome) -> dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": f"PRESENT-DAY-{outcome.probe.op_id}-{outcome.probe.scro_name}",
        "operator_id": outcome.probe.op_id,
        "canonical_operator_id": outcome.canonical_op_id,
        "scro_name": outcome.probe.scro_name,
        "physical_role": outcome.probe.physical_role,
        "claimed_latent_class": outcome.probe.claimed_class.value,
        "contract": outcome.contract.to_dict() if outcome.contract else None,
        "probe_status": outcome.probe_status.value,
        "measurement_status": outcome.measurement_status.value,
        "observed_result": outcome.observed_result.value,
        "claim_consistency": outcome.claim_consistency.value,
        "validation_status": outcome.validation_status.value,
        "claim_status": outcome.claim_status.value,
        "claim_scope": "operator-level latent classification over probed domain; not a general metric proof",
        "primary_engine": outcome.primary_engine,
        "primary_verdict": outcome.primary_verdict.value,
        "signature": outcome.signature,
        "probe_construction": dict(outcome.probe_construction),
        "per_engine": {label: _engine_outcome_dict(eo) for label, eo in outcome.per_engine.items()},
        "mode_matrix": ({k: dict(v) for k, v in outcome.mode_matrix.items()}
                        if outcome.mode_matrix else None),
        "mode_consistent": outcome.mode_consistent,
        "epsilon_sweep": _sweep_dict(outcome.epsilon_sweep) if outcome.epsilon_sweep else None,
    }
    payload["content_digest"] = _digest(payload)
    return payload


def _lean_module(certs: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "/-",
        "  PresentDayEvidenceIndex.lean",
        "  Index of Python-computed evidence for the paper's §3 operator claim.",
        "  This file records what the Python pipeline computed.  It does NOT",
        "  formalize the underlying numerical claim; each entry is a `def : String`.",
        f"  Suite digest: {_digest({'certs': [c['content_digest'] for c in certs]})}",
        "-/",
        "",
        "namespace PresentDayEvidenceIndex",
        "",
    ]
    for c in certs:
        ident = "op_" + c["operator_id"] + "_" + c["scro_name"].replace("-", "_")
        sweep = c.get("epsilon_sweep") or {}
        lines.append(
            f"-- {c['operator_id']} (canon={c['canonical_operator_id']})  "
            f"probe={c['probe_status']}  obs={c['observed_result']}  "
            f"consistency={c['claim_consistency']}  validation={c['validation_status']}"
        )
        lines.append(f"def {ident}_probe_status : String := {json.dumps(c['probe_status'])}")
        lines.append(f"def {ident}_measurement_status : String := {json.dumps(c['measurement_status'])}")
        lines.append(f"def {ident}_observed_result : String := {json.dumps(c['observed_result'])}")
        lines.append(f"def {ident}_claim_consistency : String := {json.dumps(c['claim_consistency'])}")
        lines.append(f"def {ident}_validation_status : String := {json.dumps(c['validation_status'])}")
        lines.append(f"def {ident}_claim_status : String := {json.dumps(c['claim_status'])}")
        lines.append(f"def {ident}_primary_verdict : String := {json.dumps(c['primary_verdict'])}")
        if sweep and sweep.get("physical_slope") is not None:
            lines.append(f"def {ident}_physical_slope : Float := {sweep['physical_slope']!r}")
        if sweep and sweep.get("latent_slope") is not None:
            lines.append(f"def {ident}_latent_slope : Float := {sweep['latent_slope']!r}")
        lines.append("")
    lines.append("end PresentDayEvidenceIndex")
    lines.append("")
    return "\n".join(lines)


def _export(
    outcomes: Sequence[ProbeOutcome],
    meta: Mapping[str, Any],
    provenance: Mapping[str, Any],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lean_dir = out_dir / "lean"
    lean_dir.mkdir(parents=True, exist_ok=True)

    certs: list[dict[str, Any]] = []
    for outcome in outcomes:
        cert = _certificate(outcome)
        fname = f"{outcome.probe.op_id}-{outcome.probe.scro_name}.json"
        (out_dir / fname).write_text(
            json.dumps(cert, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        certs.append(cert)

    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "provenance": dict(provenance),
        "lean_verification_status": "index_only_not_formal_proof",
        "caveats": [
            "Certificates separate execution (probe_status), measurement quality "
            "(measurement_status), empirical observation (observed_result), "
            "hypothesis agreement (claim_consistency), and gate outcome "
            "(validation_status). A valid experiment falsifying a claim records "
            "probe_status=EXECUTED, measurement_status=VALID, "
            "claim_consistency=CONTRADICTS, validation_status=FAIL.",
            "R -> L -> rho -> D_B: Bures distance D_B is a metric on valid density "
            "operators rho, while its pullback through L is in general a pseudometric "
            "on physical residuals R. Projective trace normalization implies scale "
            "invariance D_B(rho(r), rho(c*r)) = 0 for c != 0.",
            "OP_15 is canonically mapped to OP_09 via CANONICAL_OPERATOR_ID and "
            "checked directly in meta.op15_op09_alias_verification.",
            "Density-matrix diagnostics check raw Hermiticity, trace, and PSD "
            "tolerances without silent pre-symmetrization, convert state_vector_of "
            "via outer product, and compare full matrices by Frobenius norm.",
            "epsilon_sweep records every attempted amplitude with explicit status, "
            "never substitutes 0.0 for missing measurements, and distinguishes "
            "collapsed, threshold, linear, scale_invariant_nonzero, and "
            "insufficient_coverage regimes.",
            "q_r_op03 uses 3-grid Richardson estimates (eliminating nonzero continuum "
            "R_3 without assuming the finest grid is exact) plus analytic R_3 "
            "comparison.",
            "scheme_independence requires cross-scheme agreement at n=32 and "
            "multi-resolution convergence; descriptive_ratio_max_min_at_16 is "
            "diagnostic only.",
            "PresentDayEvidenceIndex.lean records computed values as defs; it is "
            "not a formal proof.",
        ],
        "operators": [
            {
                "operator_id": c["operator_id"],
                "canonical_operator_id": c["canonical_operator_id"],
                "scro_name": c["scro_name"],
                "claimed_latent_class": c["claimed_latent_class"],
                "probe_status": c["probe_status"],
                "measurement_status": c["measurement_status"],
                "observed_result": c["observed_result"],
                "claim_consistency": c["claim_consistency"],
                "validation_status": c["validation_status"],
                "claim_status": c["claim_status"],
                "primary_verdict": c["primary_verdict"],
                "primary_engine": c["primary_engine"],
                "mode_consistent": c["mode_consistent"],
                "signature": (c["signature"] or {}).get("required_params", []),
                "probe_construction": c["probe_construction"],
                "per_engine_verdicts": {
                    label: eo["verdict"] for label, eo in c["per_engine"].items()
                },
                "earliest_indistinguishable_stage": next(
                    (eo["earliest_indistinguishable_stage"]
                     for eo in c["per_engine"].values()
                     if eo.get("earliest_indistinguishable_stage")), None),
                "epsilon_sweep_present": c.get("epsilon_sweep") is not None,
                "digest": c["content_digest"],
            }
            for c in certs
        ],
        "meta": dict(meta),
        "summary": {
            "n_operators": len(certs),
            "n_executed": sum(1 for c in certs if c["probe_status"] == "EXECUTED"),
            "n_valid_measurements": sum(1 for c in certs if c["measurement_status"] == "VALID"),
            "n_consistent": sum(1 for c in certs if c["claim_consistency"] == "CONSISTENT"),
            "n_contradicts": sum(1 for c in certs if c["claim_consistency"] == "CONTRADICTS"),
            "n_validation_pass": sum(1 for c in certs if c["validation_status"] == "PASS"),
            "n_validation_fail": sum(1 for c in certs if c["validation_status"] == "FAIL"),
            "n_pass": sum(1 for c in certs if c["claim_status"] == "PASS"),
            "n_fail": sum(1 for c in certs if c["claim_status"] == "FAIL"),
            "n_invalid_probe": sum(1 for c in certs if c["probe_status"] == "INVALID_PROBE"),
            "n_unavailable": sum(1 for c in certs if c["probe_status"] == "UNAVAILABLE"),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (lean_dir / "PresentDayEvidenceIndex.lean").write_text(_lean_module(certs), encoding="utf-8")


# ==================================================================================================
# Suite runner
# ==================================================================================================

def run_present_day_checker(
    grid_size: int = 8,
    dx: float = 0.1,
    out_dir: Path | None = None,
    probe_mode: str = DEFAULT_PROBE_MODE,
    verbose: bool = False,
    enable_epsilon_sweep: bool = True,
    enable_mode_matrix: bool = True,
) -> list[ProbeOutcome]:
    print("=" * 108)
    print(f"PRESENT-DAY LATENT-COLLAPSE CHECKER v{SCHEMA_VERSION}")
    print("=" * 108)
    print(f"  grid={grid_size}  dx={dx}  probe_eps={PROBE_EPS:g}  probe_mode={probe_mode}")
    print(f"  distinguishability_floor={DISTINGUISHABILITY_FLOOR:g}")
    print(f"  epsilon_sweep={'on' if enable_epsilon_sweep else 'off'} "
          f"values={EPSILON_SWEEP_VALUES}  mode_matrix={'on' if enable_mode_matrix else 'off'}")

    shape = (grid_size, grid_size, grid_size)
    engine_cls = getattr(SCRO, "StandardGridSCRO")
    default_engine = engine_cls(dx=dx, target_dim=9, emit_self_check_warnings=False)
    engines = _engine_candidates(default_engine, dx)
    ws_clients: dict[str, HsoWorkspaceClient] = {
        label: HsoWorkspaceClient(engine=eng) for label, eng in engines
    }
    print(f"  engines: {', '.join(label for label, _ in engines)}")

    print("\n[1/2] Probing every paper operator on every engine ...")
    outcomes: list[ProbeOutcome] = []
    eng_map = dict(engines)

    for probe in PAPER_OPERATORS:
        outcome = _execute_probe(engines, probe, ws_clients, shape, dx,
                                 probe_mode, PROBE_EPS)

        # Multi-mode matrix (primary engine)
        mode_matrix: dict[str, dict[str, Any]] | None = None
        mode_consistent: bool | None = None
        if enable_mode_matrix and outcome.primary_engine is not None:
            p_eng = eng_map.get(outcome.primary_engine)
            p_ws = ws_clients.get(outcome.primary_engine)
            p_eo = outcome.per_engine.get(outcome.primary_engine)
            if p_eng is not None and p_ws is not None:
                mode_matrix, mode_consistent = _run_mode_matrix(
                    probe, outcome.primary_engine, p_eng, p_ws,
                    shape, dx, probe_mode, p_eo,
                )

        # Optional epsilon sweep (primary engine only)
        sweep: EpsilonSweepAnalysis | None = None
        if (enable_epsilon_sweep and probe.op_id in EPSILON_SWEEP_OPERATORS
                and outcome.primary_engine is not None):
            fn = getattr(SCRO, probe.scro_name, None)
            eng = eng_map.get(outcome.primary_engine)
            ws = ws_clients.get(outcome.primary_engine)
            if fn is not None and eng is not None and ws is not None:
                sweep = _epsilon_sweep(fn, outcome.primary_engine, eng, ws,
                                       shape, dx, probe_mode, contract=outcome.contract)

        # If mode matrix uncovered mode inconsistency, reflect in validation_status
        v_status = outcome.validation_status
        if mode_consistent is False and v_status == ValidationStatus.PASS:
            v_status = ValidationStatus.FAIL

        outcome = ProbeOutcome(
            probe=outcome.probe,
            canonical_op_id=outcome.canonical_op_id,
            contract=outcome.contract,
            probe_status=outcome.probe_status,
            measurement_status=outcome.measurement_status,
            observed_result=outcome.observed_result,
            claim_consistency=outcome.claim_consistency,
            validation_status=v_status,
            claim_status=outcome.claim_status,
            primary_verdict=outcome.primary_verdict,
            primary_engine=outcome.primary_engine,
            per_engine=outcome.per_engine,
            signature=outcome.signature,
            probe_construction=outcome.probe_construction,
            epsilon_sweep=sweep,
            mode_matrix=mode_matrix,
            mode_consistent=mode_consistent,
        )
        outcomes.append(outcome)

        d_str = "n/a"
        earliest_str = ""
        if outcome.primary_engine and outcome.per_engine.get(outcome.primary_engine):
            eo = outcome.per_engine[outcome.primary_engine]
            if eo.bures_distance is not None:
                d_str = f"{eo.bures_distance:.3e}"
            if eo.earliest_indistinguishable_stage:
                earliest_str = f"  loss_at={eo.earliest_indistinguishable_stage}"

        engines_str = ",".join(f"{lbl[:6]}:{eo.verdict.value[:12]}"
                               for lbl, eo in outcome.per_engine.items())
        print(f"  {outcome.probe.op_id:<6} {outcome.probe.scro_name[:40]:<40} "
              f"{outcome.probe.claimed_class.value:<16} "
              f"{outcome.claim_consistency.value:<12} val={outcome.validation_status.value:<12} "
              f"D_B={d_str:<12}{earliest_str}  {engines_str}")

        if sweep is not None:
            print(f"         . sweep: regime={sweep.response_regime} "
                  f"cov={sweep.valid_latent_count}/{sweep.attempted_count} "
                  f"phys_slope={_fmt_sci(sweep.physical_slope)} "
                  f"lat_slope={_fmt_sci(sweep.latent_slope)}")
            if sweep.diagnostic:
                print(f"         . {sweep.diagnostic}")

        if verbose:
            pc = outcome.probe_construction
            print(f"         . families={list(pc.get('families_perturbed', {}).keys())} "
                  f"in_l2={_fmt_sci(pc.get('input_l2_diff'))} "
                  f"mode_consistent={outcome.mode_consistent}")
            if pc.get("aliases_rejected_shape"):
                print(f"         . rejected_shape={pc['aliases_rejected_shape']}")
            for label, eo in outcome.per_engine.items():
                if eo.diagnostic:
                    print(f"         . {label}: {eo.diagnostic}")

    print("\n[2/2] Meta-checks ...")
    meta = {
        "q_r_op03": _measure_qr_op03(default_engine),
        "scheme_independence": _check_scheme_independence(),
        "op15_op09_alias_verification": _verify_op15_op09_alias(engines, ws_clients, shape, dx),
        "bures_invariants": _check_bures_invariants(engines, ws_clients, shape, dx),
    }
    qr = meta["q_r_op03"]
    tq = qr.get("three_grid_richardson_q_r")
    pt = qr.get("paper_test_method_q_r")
    print(f"  . Q_R OP_03 (3-grid Rich.)  : {'n/a' if tq is None else f'{tq:.4f}'} "
          f"asymptotic_ok: {qr.get('asymptotic_regime_reached')}")
    print(f"  . Q_R OP_03 (paper-test)    : {'n/a' if pt is None else f'{pt:.6f}'} "
          f"consistent_with_paper_test: {qr.get('consistent_with_paper_test')}")
    si = meta["scheme_independence"]
    print(f"  . 3-scheme validation       : passed={si.get('validation_passed')} "
          f"agree_32={si.get('cross_scheme_agree_within_1pct_at_32')} "
          f"(desc_ratio_16={_fmt_sci(si.get('descriptive_ratio_max_min_at_16'))})")
    av = meta["op15_op09_alias_verification"]
    print(f"  . OP_15 <-> OP_09 alias     : verified={av.get('verified')} "
          f"status={av.get('status')} D_B={_fmt_sci(av.get('cross_bures_distance_op09_vs_op15'))}")
    bi = meta["bures_invariants"]
    print(f"  . Bures invariants          : status={bi.get('status')} "
          f"id={bi.get('identity_ok')} sym={bi.get('symmetry_ok')} "
          f"nonneg={bi.get('non_negativity_ok')} scale_inv={bi.get('projective_scale_invariance_ok')}")

    out = out_dir or (_REPO_ROOT / "results" / "present_day_latent_certificates")
    provenance: dict[str, Any] = {
        "grid_size": grid_size,
        "grid_spacing": dx,
        "engine_class": engine_cls.__name__,
        "engine_target_dim": 9,
        "probe_eps": PROBE_EPS,
        "probe_mode": probe_mode,
        "mode_matrix_enabled": enable_mode_matrix,
        "engines_swept": [label for label, _ in engines],
        "epsilon_sweep_enabled": enable_epsilon_sweep,
        "epsilon_sweep_values": list(EPSILON_SWEEP_VALUES),
        "epsilon_sweep_operators": sorted(EPSILON_SWEEP_OPERATORS),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema_version": SCHEMA_VERSION,
    }
    ver = getattr(SCRO, "__version__", None)
    if ver is not None:
        provenance["scro_version"] = ver
    _export(outcomes, meta, provenance, out)

    print("\n" + "=" * 108)
    print(f"[done] {len(outcomes)} certificates -> {out}")
    print("=" * 108)
    return outcomes


# ==================================================================================================
# CLI
# ==================================================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Present-day latent-collapse checker (information-loss localisation).")
    parser.add_argument("--grid-size", type=int, default=8)
    parser.add_argument("--dx", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--probe-mode", choices=PROBE_MODES, default=DEFAULT_PROBE_MODE)
    parser.add_argument("--no-epsilon-sweep", action="store_true",
                        help="Disable the epsilon sweep (default: on)")
    parser.add_argument("--no-mode-matrix", action="store_true",
                        help="Disable multi-mode validation matrix (default: on)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    run_present_day_checker(
        grid_size=args.grid_size, dx=args.dx, out_dir=args.output_dir,
        probe_mode=args.probe_mode, verbose=args.verbose,
        enable_epsilon_sweep=not args.no_epsilon_sweep,
        enable_mode_matrix=not args.no_mode_matrix,
    )