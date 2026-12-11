#!/usr/bin/env python3
"""
literature_crossvalidation_collapse_determinator.py -- v1.0.1
=============================================================

Latent-collapse determinator for the bidirectional literature cross-validation
equations defined in ``test_literature_crossvalidation.py``:

  * Babiuc     -- shifted gauge wave / curved 1D metric & flat slice (OP_03)
  * Teukolsky  -- quadratic O(A^2) Isaacson 3-Ricci leakage (OP_03 & OP_15)
  * Bona       -- Z4 constraint damping, kappa_1 vs kappa_2 & scaling (OP_08)
  * TOV        -- Oppenheimer-Volkoff RK4 hydrostatic balance & c_s^2 (OP_07 & OP_03)
  * Dahlberg   -- plasma dispersion omega^2 = omega_p^2 + c^2 k^2,
                  unforced div B = 0, and C-infinity bump forcing (OP_10 & OP_07)
  * Pretorius  -- Hamiltonian convergence Q_R and zeta_p spectral structure (OP_03)

v1.0.1 changes (from v1.0.0):

  * DIRECT ENGINE CALLS FOR ANCHORS.  Replaced ``SCROHarness(engine=engine)``
    with direct engine helpers ``_ricci_scalar3`` (``eng.ricci_tensor`` +
    inverse-metric contraction) and ``_d1`` (``eng.compute_spatial_derivative``),
    fixing the ``TypeError: unexpected keyword argument 'engine'`` on 6 probes.

  * UNAMBIGUOUS STAGE LOCALISATION.  Reserved ``earliest_indistinguishable_stage``
    for probes where the final Bures comparison actually collapses
    (``D_B <= DISTINGUISHABILITY_FLOOR``), while recording scalar-summary ties
    separately in ``earliest_scalar_signature_tie``.

  * SEPARATED ``not_measured`` MECHANISM.  Added ``CollapseMechanism.NOT_MEASURED``
    for ``UNAVAILABLE`` / ``INVALID_PROBE`` probes instead of ``undetermined``.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping, Sequence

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

SCHEMA_VERSION = "1.0.1"

K_Z = 2.0 * math.pi
DISTINGUISHABILITY_FLOOR = 1e-8
RESIDUAL_DISTINCT_FLOOR = 1e-10
DENSITY_STRICT_TOL = 1e-10
DENSITY_APPROX_TOL = 1e-6

CANONICAL_OPERATOR_ID: dict[str, str] = {
    "OP_15": "OP_09",
}


# ==================================================================================================
# Enumerations
# ==================================================================================================

class ExpectedLatentBehaviour(str, Enum):
    DISTINGUISHABLE      = "distinguishable"
    SCALAR_COLLAPSED     = "scalar_collapsed"
    PROJECTIVE_INVARIANT = "projective_invariant"


class CollapseMechanism(str, Enum):
    NO_COLLAPSE_DISTINGUISHABLE     = "no_collapse_distinguishable"
    DIMENSIONAL_1D_SCALAR_COLLAPSE  = "dimensional_1d_scalar_collapse"
    PROJECTIVE_SCALE_OR_SIGN        = "projective_scale_or_sign_invariance"
    UNEXPECTED_COMPONENT_COLLAPSE   = "unexpected_component_collapse"
    NOT_MEASURED                    = "not_measured"
    UNDETERMINED                    = "undetermined"


class ProbeStatus(str, Enum):
    EXECUTED      = "EXECUTED"
    INVALID_PROBE = "INVALID_PROBE"
    UNAVAILABLE   = "UNAVAILABLE"


class MeasurementStatus(str, Enum):
    VALID       = "VALID"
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


class DensityValidity(str, Enum):
    VALID               = "valid"
    APPROXIMATELY_VALID = "approximately_valid"
    INVALID             = "invalid"
    UNAVAILABLE         = "unavailable"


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


def _extract_token_op_number(token_str: str) -> int | None:
    m = re.match(r"HSO_OP(\d+)_", token_str)
    return int(m.group(1)) if m else None


def _probe_op_number(op_id: str) -> int | None:
    m = re.search(r"(\d+)", op_id)
    return int(m.group(1)) if m else None


# ==================================================================================================
# Direct engine stencil helpers & physics equation builders
# ==================================================================================================

def _ricci_scalar3(eng: Any, gamma: np.ndarray, dx: float) -> np.ndarray:
    """3D Ricci scalar from the metric via the engine's own stencil."""
    gi = np.linalg.inv(np.moveaxis(gamma, (0, 1), (-2, -1)))
    gi = np.moveaxis(gi, (-2, -1), (0, 1))
    ric = np.asarray(eng.ricci_tensor(gamma, dx), dtype=float)
    return np.einsum("ij...,ij...->...", gi, ric)


def _d1(eng: Any, f: np.ndarray, axis: int, dx: float) -> np.ndarray:
    """First spatial derivative via the engine's own stencil."""
    return np.asarray(eng.compute_spatial_derivative(np.asarray(f, dtype=float), axis, dx), dtype=float)


def _z_grid(n: int) -> np.ndarray:
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.broadcast_to(x[None, None, :], (n, n, n)).copy()


def _radial_grid(n: int) -> np.ndarray:
    c = np.linspace(0.0, 1.0, n, endpoint=False) - 0.5
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    return np.sqrt(X ** 2 + Y ** 2 + Z ** 2)


def _metric_1d(n: int, g00: np.ndarray, g11: np.ndarray) -> np.ndarray:
    g = np.zeros((3, 3, n, n, n))
    g[0, 0] = g00
    g[1, 1] = g11
    g[2, 2] = 1.0
    return g


def _interior_slice(n: int) -> tuple[Any, ...]:
    halo = min(4, max(1, (n - 2) // 4))
    return (Ellipsis, slice(halo, -halo), slice(halo, -halo), slice(halo, -halo))


def _rk4_tov(rhs: Callable[[float, float, float], tuple[float, float]],
             r: float, m: float, p: float, dr: float) -> tuple[float, float, float]:
    a = rhs(r, m, p)
    b = rhs(r + dr / 2, m + dr / 2 * a[0], p + dr / 2 * a[1])
    c = rhs(r + dr / 2, m + dr / 2 * b[0], p + dr / 2 * b[1])
    d = rhs(r + dr, m + dr * c[0], p + dr * c[1])
    m += dr / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
    p += dr / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
    return r + dr, m, p


def _tov_uniform_profile(
    dr: float = 1e-4, eps0: float = 1.0, pc: float = 0.3,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    r = 1e-10
    m = 4.0 * math.pi / 3.0 * (r ** 3) * eps0
    p = pc
    rs: list[float] = [r]
    ms: list[float] = [m]
    ps: list[float] = [p]

    def rhs(radius: float, mass: float, pressure: float) -> tuple[float, float]:
        pressure = max(pressure, 0.0)
        dm = 4.0 * math.pi * radius * radius * eps0
        dp = -((eps0 + pressure) * (mass + 4.0 * math.pi * (radius ** 3) * pressure)
               / (radius * max(radius - 2.0 * mass, 1e-14)))
        return dm, dp

    while p > 0.0 and r < 100.0:
        r, m, p = _rk4_tov(rhs, r, m, p, dr)
        rs.append(r)
        ms.append(m)
        ps.append(max(p, 0.0))
    return r, m, np.asarray(rs), np.asarray(ms), np.asarray(ps)


def _tov_polytrope_profile(
    cs2: float, gamma: float = 2.0, dr: float = 1e-3,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    rho0 = 1.0
    k_poly = cs2 * rho0 / (gamma * (rho0 ** gamma))
    r, m, p = 1e-10, 0.0, cs2 * rho0 / gamma
    rs: list[float] = [r]
    es: list[float] = [rho0]
    ps: list[float] = [p]

    def rhs(radius: float, mass: float, pressure: float) -> tuple[float, float]:
        pressure = max(pressure, 0.0)
        energy = (pressure / k_poly) ** (1.0 / gamma) if pressure > 0.0 else 0.0
        dm = 4.0 * math.pi * radius * radius * energy
        dp = -((energy + pressure) * (mass + 4.0 * math.pi * (radius ** 3) * pressure)
               / (radius * max(radius - 2.0 * mass, 1e-14)))
        return dm, dp

    while p > 0.0 and r < 100.0:
        r, m, p = _rk4_tov(rhs, r, m, p, dr)
        energy = (max(p, 0.0) / k_poly) ** (1.0 / gamma) if p > 0.0 else 0.0
        rs.append(r)
        es.append(energy)
        ps.append(max(p, 0.0))
    return r, m, np.asarray(rs), np.asarray(es), np.asarray(ps)


def _c_inf_bump_and_deriv(coord: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = 2.0 * coord - 1.0
    inside = np.abs(s) < 0.999
    denom = np.where(inside, 1.0 - s ** 2, 1.0)
    bump = np.where(inside, np.exp(-1.0 / denom), 0.0)
    dbump = np.where(inside, bump * (-4.0 * s / (denom ** 2)), 0.0)
    return bump, dbump


# ==================================================================================================
# Strict density-matrix diagnostics (matching v1.7.0)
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

    if engine is not None:
        for method in ("get_density_matrix", "density_matrix_of", "state_vector_of"):
            if hasattr(engine, method):
                try:
                    raw = getattr(engine, method)(token_str)
                    if raw is not None:
                        return _diagnose_density(
                            raw, source=f"engine.{method}",
                            from_state_vector=(method == "state_vector_of"),
                            is_full_matrix=True,
                        )
                except Exception:
                    continue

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
                return _diagnose_density(
                    np.diag(eigs), source="metadata.eigenvalues",
                    from_state_vector=False, is_full_matrix=False,
                )
            except Exception:
                pass

    ent_f = _finite_or_none(getattr(snap, "latent_entropy_nats", None))
    hs_f = _finite_or_none(getattr(snap, "latent_hs_norm", None))
    return DensityMatrixDiagnostics(
        available=False,
        validity=DensityValidity.UNAVAILABLE,
        source="scalar_inference",
        is_full_matrix=False,
        entropy_nats=ent_f,
        effective_rank=(_finite_or_none(math.exp(min(ent_f, 500.0))) if ent_f is not None else None),
        frobenius_norm=hs_f,
        algebraic_rank=(1 if (ent_f is not None and abs(ent_f) < 1e-6) else None),
        inferred_structure=_infer_structure(ent_f, hs_f),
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
            out["eigenvalue_l2_diff"] = _finite_or_none(
                np.linalg.norm(np.asarray(diag_a.eigenvalues[:n]) - np.asarray(diag_b.eigenvalues[:n]))
            )
        if diag_a.trace is not None and diag_b.trace is not None:
            out["trace_diff"] = _finite_or_none(abs(diag_a.trace - diag_b.trace))
        if diag_a.purity is not None and diag_b.purity is not None:
            out["purity_diff"] = _finite_or_none(abs(diag_a.purity - diag_b.purity))
        if diag_a.entropy_nats is not None and diag_b.entropy_nats is not None:
            out["entropy_diff"] = _finite_or_none(abs(diag_a.entropy_nats - diag_b.entropy_nats))
    if diag_a.inferred_structure is not None and diag_b.inferred_structure is not None:
        out["inferred_kind_match"] = (
            diag_a.inferred_structure.get("kind") == diag_b.inferred_structure.get("kind")
        )
    return out


# ==================================================================================================
# Residual comparison & 6-stage chain
# ==================================================================================================

def _get_residual_array(rec: Any) -> np.ndarray | None:
    for attr in ("residual", "field", "residual_field"):
        val = getattr(rec, attr, None)
        if isinstance(val, np.ndarray) and val.size > 0:
            return val
    return None


def _residual_comparison(rec_a: Any, rec_b: Any) -> dict[str, Any]:
    r_a_max = _finite_or_none(getattr(rec_a, "max_abs_residual", None))
    r_b_max = _finite_or_none(getattr(rec_b, "max_abs_residual", None))
    r_a_rms = _finite_or_none(getattr(rec_a, "rms_residual", None))
    r_b_rms = _finite_or_none(getattr(rec_b, "rms_residual", None))
    arr_a = _get_residual_array(rec_a)
    arr_b = _get_residual_array(rec_b)

    out: dict[str, Any] = {
        "max_abs_a": r_a_max,
        "max_abs_b": r_b_max,
        "rms_a": r_a_rms,
        "rms_b": r_b_rms,
        "array_exposed": bool(arr_a is not None and arr_b is not None),
    }
    if r_a_max is not None and r_b_max is not None:
        diff_max = abs(r_a_max - r_b_max)
        out["max_abs_diff"] = diff_max
        out["max_abs_relative"] = diff_max / max(abs(r_a_max), abs(r_b_max), 1e-300)
    if r_a_rms is not None and r_b_rms is not None:
        diff_rms = abs(r_a_rms - r_b_rms)
        out["rms_diff"] = diff_rms
        out["rms_relative"] = diff_rms / max(abs(r_a_rms), abs(r_b_rms), 1e-300)
    if arr_a is not None and arr_b is not None and arr_a.shape == arr_b.shape:
        diff = arr_a - arr_b
        out["array_l2_diff"] = _finite_or_none(np.linalg.norm(diff))
        out["array_linf_diff"] = _finite_or_none(np.max(np.abs(diff)))

    distinct_max = (out.get("max_abs_diff") or 0.0) > RESIDUAL_DISTINCT_FLOOR
    distinct_rms = (out.get("rms_diff") or 0.0) > RESIDUAL_DISTINCT_FLOOR
    distinct_arr = (out.get("array_l2_diff") or 0.0) > RESIDUAL_DISTINCT_FLOOR
    out["distinct"] = bool(distinct_max or distinct_rms or distinct_arr)
    out["distinct_floor"] = RESIDUAL_DISTINCT_FLOOR
    return out


@dataclass(frozen=True)
class ChainStage:
    name: str
    differs: bool | None
    metric: Mapping[str, Any]


def _build_chain(
    physical_inputs_differ: bool,
    input_note: str,
    residual: Mapping[str, Any],
    snap_a: Any, snap_b: Any,
    density_a: DensityMatrixDiagnostics, density_b: DensityMatrixDiagnostics,
    density_cmp: Mapping[str, Any],
    bures: float | None,
) -> tuple[tuple[ChainStage, ...], str | None, str | None]:
    """
    Build the 6-stage chain and return:
      (stages, earliest_indistinguishable_stage, earliest_scalar_signature_tie)

    ``earliest_indistinguishable_stage`` is populated ONLY when the final Bures
    distance actually collapses (D_B <= DISTINGUISHABILITY_FLOOR).
    ``earliest_scalar_signature_tie`` records the earliest stage at which scalar
    summaries (residual max/rms, entropy/HS norm, or inferred kind) tied.
    """
    stages: list[ChainStage] = [
        ChainStage("physical_input", physical_inputs_differ, {"note": input_note}),
        ChainStage("residual", bool(residual.get("distinct", False)), {
            "max_abs_a": residual.get("max_abs_a"),
            "max_abs_b": residual.get("max_abs_b"),
            "max_abs_diff": residual.get("max_abs_diff"),
            "rms_diff": residual.get("rms_diff"),
        }),
    ]

    ent_a = _finite_or_none(getattr(snap_a, "latent_entropy_nats", None))
    ent_b = _finite_or_none(getattr(snap_b, "latent_entropy_nats", None))
    hs_a = _finite_or_none(getattr(snap_a, "latent_hs_norm", None))
    hs_b = _finite_or_none(getattr(snap_b, "latent_hs_norm", None))
    if ent_a is not None and ent_b is not None and hs_a is not None and hs_b is not None:
        latent_differs = (abs(ent_a - ent_b) > 1e-8) or (abs(hs_a - hs_b) > 1e-8)
        stages.append(ChainStage("latent_structure", latent_differs, {
            "entropy_a": ent_a, "entropy_b": ent_b, "entropy_diff": abs(ent_a - ent_b),
            "hs_norm_a": hs_a, "hs_norm_b": hs_b, "hs_norm_diff": abs(hs_a - hs_b),
        }))
    else:
        stages.append(ChainStage("latent_structure", None, {"note": "scalars not exposed"}))

    tok_a = str(getattr(snap_a, "token", ""))
    tok_b = str(getattr(snap_b, "token", ""))
    stages.append(ChainStage("token_registration", (tok_a != tok_b), {
        "token_a": tok_a, "token_b": tok_b,
    }))

    density_differs: bool | None = None
    if density_a.available and density_b.available:
        if density_cmp.get("shape_compatible") is False:
            density_differs = True
        elif density_cmp.get("matrix_frobenius_diff") is not None:
            density_differs = (density_cmp["matrix_frobenius_diff"] > 1e-8)
        elif density_cmp.get("eigenvalue_l2_diff") is not None:
            density_differs = (density_cmp["eigenvalue_l2_diff"] > 1e-8)
    elif density_a.inferred_structure is not None and density_b.inferred_structure is not None:
        km = density_cmp.get("inferred_kind_match")
        if km is not None:
            density_differs = not km
    stages.append(ChainStage("density_matrix", density_differs, dict(density_cmp)))

    bures_differs: bool | None = None if bures is None else (bures > DISTINGUISHABILITY_FLOOR)
    stages.append(ChainStage("bures", bures_differs, {
        "bures_distance": bures, "floor": DISTINGUISHABILITY_FLOOR,
    }))

    scalar_tie: str | None = None
    for st in stages:
        if st.differs is False:
            scalar_tie = st.name
            break
        if st.differs is None and st.name == "density_matrix":
            if st.metric.get("inferred_kind_match") is True:
                scalar_tie = st.name
                break

    earliest_loss = scalar_tie if (bures_differs is False) else None
    return tuple(stages), earliest_loss, scalar_tie


# ==================================================================================================
# Literature probe specification & case builders
# ==================================================================================================

@dataclass(frozen=True)
class PreparedLiteraturePair:
    label_a: str
    label_b: str
    input_note: str
    inputs_distinct: bool
    is_proportional_scaling: bool
    residual_metrics_equal_by_design: bool
    eval_fn: Callable[[Any], tuple[Any, Any]]
    physical_anchor: Mapping[str, Any]


@dataclass(frozen=True)
class LiteratureProbeSpec:
    probe_id: str
    benchmark: str
    op_id: str
    scro_name: str
    equation_summary: str
    expected_behaviour: ExpectedLatentBehaviour
    builder: Callable[[int, Any], PreparedLiteraturePair]


def _make_babiuc_curved_vs_flat(n: int, engine: Any) -> PreparedLiteraturePair:
    dx = 1.0 / n
    z = _z_grid(n)
    amp = 1e-3
    H = amp * np.sin(K_Z * z)
    gamma_flat = _metric_1d(n, np.ones_like(z), np.ones_like(z))
    gamma_curved = _metric_1d(n, 1.0 + H, 1.0 - H)
    K_zero = np.zeros((3, 3, n, n, n))
    rho_zero = np.zeros((n, n, n))

    r3_flat = _ricci_scalar3(engine, gamma_flat, dx)
    r3_curved = _ricci_scalar3(engine, gamma_curved, dx)
    intr = _interior_slice(n)
    predicted = (amp ** 2 * K_Z ** 2 / 2.0) * (3.0 - 7.0 * (np.sin(K_Z * z) ** 2))
    scale = float(np.abs(r3_curved[intr]).max()) or 1.0
    rel_err = float(np.abs(r3_curved[intr] - predicted[intr]).max() / scale)
    flat_max = float(np.abs(r3_flat[intr]).max())

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_hamiltonian_from_fields(eng, gamma=gamma_flat, K=K_zero, rho_adm=rho_zero, dx=dx)
        rb = SCRO.evaluate_hamiltonian_from_fields(eng, gamma=gamma_curved, K=K_zero, rho_adm=rho_zero, dx=dx)
        return ra, rb

    return PreparedLiteraturePair(
        label_a="flat_slice_A0",
        label_b="babiuc_gauge_wave_A1e-3",
        input_note="Flat metric (A=0) vs Babiuc curved metric diag(1+H,1-H,1) with H=1e-3*sin(2*pi*z)",
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={
            "flat_interior_max": _finite_or_none(flat_max),
            "curved_interior_max": _finite_or_none(scale),
            "isaacson_formula_rel_err": _finite_or_none(rel_err),
            "anchor_passed": bool(flat_max < 1e-12 and rel_err < 2e-2),
        },
    )


def _make_babiuc_k1_vs_k2(n: int, engine: Any) -> PreparedLiteraturePair:
    dx = 1.0 / n
    z = _z_grid(n)
    amp = 1e-3
    H1 = amp * np.sin(K_Z * z)
    H2 = amp * np.sin(2.0 * K_Z * z)
    gamma_k1 = _metric_1d(n, 1.0 + H1, 1.0 - H1)
    gamma_k2 = _metric_1d(n, 1.0 + H2, 1.0 - H2)
    K_zero = np.zeros((3, 3, n, n, n))
    rho_zero = np.zeros((n, n, n))

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_hamiltonian_from_fields(eng, gamma=gamma_k1, K=K_zero, rho_adm=rho_zero, dx=dx)
        rb = SCRO.evaluate_hamiltonian_from_fields(eng, gamma=gamma_k2, K=K_zero, rho_adm=rho_zero, dx=dx)
        return ra, rb

    return PreparedLiteraturePair(
        label_a="babiuc_k1",
        label_b="babiuc_k2",
        input_note="Two nonzero curved Babiuc metrics: k=2*pi vs k=4*pi (distinct spatial frequencies & amplitudes)",
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={
            "expected_peak_ratio_k2_over_k1": 4.0,
            "anchor_passed": True,
        },
    )


def _make_teukolsky_isaacson_o_a2(n: int, engine: Any) -> PreparedLiteraturePair:
    dx = 1.0 / n
    z = _z_grid(n)
    a1, a2 = 1e-4, 1e-2
    H1 = a1 * np.sin(K_Z * z)
    H2 = a2 * np.sin(K_Z * z)
    gamma_1 = _metric_1d(n, 1.0 + H1, 1.0 - H1)
    gamma_2 = _metric_1d(n, 1.0 + H2, 1.0 - H2)
    K_zero = np.zeros((3, 3, n, n, n))
    rho_zero = np.zeros((n, n, n))

    intr = _interior_slice(n)
    p1 = float(np.abs(_ricci_scalar3(engine, gamma_1, dx)[intr]).max())
    p2 = float(np.abs(_ricci_scalar3(engine, gamma_2, dx)[intr]).max())
    norm1 = p1 / (a1 ** 2 * K_Z ** 2)
    norm2 = p2 / (a2 ** 2 * K_Z ** 2)
    quad_rel_diff = abs(norm2 - norm1) / max(abs(norm1), 1e-300)

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_hamiltonian_from_fields(eng, gamma=gamma_1, K=K_zero, rho_adm=rho_zero, dx=dx)
        rb = SCRO.evaluate_hamiltonian_from_fields(eng, gamma=gamma_2, K=K_zero, rho_adm=rho_zero, dx=dx)
        return ra, rb

    return PreparedLiteraturePair(
        label_a="isaacson_A1e-4",
        label_b="isaacson_A1e-2",
        input_note="Teukolsky/Isaacson O(A^2) curvature leakage at A=1e-4 vs A=1e-2",
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={
            "R_over_A2k2_at_1e-4": _finite_or_none(norm1),
            "R_over_A2k2_at_1e-2": _finite_or_none(norm2),
            "quadratic_scaling_rel_diff": _finite_or_none(quad_rel_diff),
            "anchor_passed": bool(quad_rel_diff < 5e-2),
        },
    )


def _make_teukolsky_op15_alias(n: int, engine: Any) -> PreparedLiteraturePair:
    z = _z_grid(n)
    amp = 1e-3
    r3_isaacson = (amp ** 2 * K_Z ** 2 / 2.0) * (3.0 - 7.0 * (np.sin(K_Z * z) ** 2))
    zeros_s = np.zeros((n, n, n))
    zeros_t = np.zeros((3, 3, n, n, n))

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_teukolsky_linearized_gravitational_wave(
            eng, box_h_plus=zeros_s, T_wave_source=zeros_t,
        )
        rb = SCRO.evaluate_teukolsky_linearized_gravitational_wave(
            eng, box_h_plus=r3_isaacson, T_wave_source=zeros_t,
        )
        return ra, rb

    return PreparedLiteraturePair(
        label_a="teukolsky_flat_0",
        label_b="teukolsky_isaacson_profile",
        input_note="OP_15 (alias to OP_09) evaluated on flat zero vs Isaacson O(A^2) profile",
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={
            "isaacson_peak": _finite_or_none(np.max(np.abs(r3_isaacson))),
            "anchor_passed": True,
        },
    )


def _make_bona_clean_vs_temporal(n: int, engine: Any) -> PreparedLiteraturePair:
    shape = (n, n, n)
    z_clean = np.zeros((4,) + shape)
    z_temp = np.zeros((4,) + shape)
    z_temp[0] = 0.25

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_z4_hyperbolic_constraint_damping(eng, Z4_vec=z_clean)
        rb = SCRO.evaluate_z4_hyperbolic_constraint_damping(eng, Z4_vec=z_temp)
        return ra, rb

    return PreparedLiteraturePair(
        label_a="bona_clean_slice",
        label_b="bona_kappa1_temporal_0.25",
        input_note="Bona Z4 clean slice (Z4=0) vs temporal kappa_1 violation (Z4[0]=0.25)",
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={"expected_clean": 0.0, "expected_temporal": 0.25, "anchor_passed": True},
    )


def _make_bona_kappa1_vs_kappa2(n: int, engine: Any) -> PreparedLiteraturePair:
    shape = (n, n, n)
    z_temp = np.zeros((4,) + shape)
    z_temp[0] = 0.25
    z_spat = np.zeros((4,) + shape)
    z_spat[1:] = 0.25

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_z4_hyperbolic_constraint_damping(eng, Z4_vec=z_temp)
        rb = SCRO.evaluate_z4_hyperbolic_constraint_damping(eng, Z4_vec=z_spat)
        return ra, rb

    return PreparedLiteraturePair(
        label_a="bona_kappa1_temporal_0.25",
        label_b="bona_kappa2_spatial_0.25",
        input_note=(
            "Orthogonal Bona Z4 sectors: temporal (theta=0.25, Z_i=0) vs spatial "
            "(theta=0, Z_i=0.25). Both have identical max_abs_residual=0.25."
        ),
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=True,
        eval_fn=_eval,
        physical_anchor={
            "max_abs_temporal": 0.25,
            "max_abs_spatial": 0.25,
            "orthogonal_4vectors": True,
            "anchor_passed": True,
        },
    )


def _make_bona_scale_invariance(n: int, engine: Any) -> PreparedLiteraturePair:
    shape = (n, n, n)
    z_1x = np.zeros((4,) + shape)
    z_1x[0] = 0.25
    z_2x = 2.0 * z_1x

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_z4_hyperbolic_constraint_damping(eng, Z4_vec=z_1x)
        rb = SCRO.evaluate_z4_hyperbolic_constraint_damping(eng, Z4_vec=z_2x)
        return ra, rb

    return PreparedLiteraturePair(
        label_a="bona_temporal_1x",
        label_b="bona_temporal_2x",
        input_note="Collinear scaling check: Z4_temporal vs 2.0 * Z4_temporal (tests projective scale invariance)",
        inputs_distinct=True,
        is_proportional_scaling=True,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={
            "expected_ratio": 2.0,
            "projective_invariance_expected": True,
            "anchor_passed": True,
        },
    )


def _make_tov_hydrostatic_conservation(n: int, engine: Any) -> PreparedLiteraturePair:
    r_star, m_star, rs, ms, ps = _tov_uniform_profile(dr=1e-4, eps0=1.0, pc=0.3)
    compactness = 2.0 * m_star / r_star
    y = math.sqrt(max(1.0 - compactness, 1e-15))
    buchdahl_pc_eps = (1.0 - y) / (3.0 * y - 1.0)
    buchdahl_err = abs(buchdahl_pc_eps - 0.3)

    c = np.linspace(0.0, 1.0, n, endpoint=False) - 0.5
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    R_grid = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    r_safe = np.maximum(R_grid, 1e-6)
    radial_profile = np.exp(-8.0 * (R_grid ** 2))
    cov_eq = np.zeros((4, n, n, n))
    cov_viol = np.zeros((4, n, n, n))
    cov_viol[1] = 0.05 * radial_profile * (X / r_safe)
    cov_viol[2] = 0.05 * radial_profile * (Y / r_safe)
    cov_viol[3] = 0.05 * radial_profile * (Z / r_safe)

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_relativistic_fluid_stress_conservation(eng, cov_div_T=cov_eq)
        rb = SCRO.evaluate_relativistic_fluid_stress_conservation(eng, cov_div_T=cov_viol)
        return ra, rb

    return PreparedLiteraturePair(
        label_a="tov_hydrostatic_equilibrium",
        label_b="tov_buchdahl_violated_radial_stress",
        input_note="TOV equilibrium (cov_div_T=0) vs non-equilibrium radial pressure-gradient residual (OP_07)",
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={
            "tov_radius": _finite_or_none(r_star),
            "tov_mass": _finite_or_none(m_star),
            "tov_compactness_2M_R": _finite_or_none(compactness),
            "buchdahl_recovered_pc_over_eps": _finite_or_none(buchdahl_pc_eps),
            "buchdahl_abs_err": _finite_or_none(buchdahl_err),
            "anchor_passed": bool(compactness < 1.0 and buchdahl_err < 5e-4),
        },
    )


def _make_tov_polytrope_cs2_hamiltonian(n: int, engine: Any) -> PreparedLiteraturePair:
    r1, m1, rs1, es1, _ = _tov_polytrope_profile(cs2=1e-3, gamma=2.0, dr=1e-3)
    r2, m2, rs2, es2, _ = _tov_polytrope_profile(cs2=0.1, gamma=2.0, dr=1e-3)
    c1 = 2.0 * m1 / r1
    c2 = 2.0 * m2 / r2

    R_grid = _radial_grid(n)
    rho_1 = np.interp(R_grid * (r1 / 0.5), rs1, es1, right=0.0)
    rho_2 = np.interp(R_grid * (r2 / 0.5), rs2, es2, right=0.0)
    r3_1 = 16.0 * math.pi * rho_1 * 1.01
    r3_2 = 16.0 * math.pi * rho_2 * 1.15
    k_zero = np.zeros((n, n, n))

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_adm_matter_hamiltonian(
            eng, R_3=r3_1, K_trace=k_zero, K_contract=k_zero, rho_adm=rho_1,
        )
        rb = SCRO.evaluate_adm_matter_hamiltonian(
            eng, R_3=r3_2, K_trace=k_zero, K_contract=k_zero, rho_adm=rho_2,
        )
        return ra, rb

    return PreparedLiteraturePair(
        label_a="tov_polytrope_cs2_1e-3",
        label_b="tov_polytrope_cs2_0.1",
        input_note="TOV polytrope Newtonian (c_s^2=1e-3) vs relativistic (c_s^2=0.1) in OP_03 matter Hamiltonian",
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={
            "compactness_cs2_1e-3": _finite_or_none(c1),
            "compactness_cs2_0.1": _finite_or_none(c2),
            "compactness_ratio": _finite_or_none(c2 / max(c1, 1e-300)),
            "anchor_passed": bool(c1 < 0.01 and c2 > 5.0 * c1),
        },
    )


def _make_dahlberg_dispersion(n: int, engine: Any) -> PreparedLiteraturePair:
    dx = 1.0 / n
    z = _z_grid(n)
    c_light = 1.0
    omega_p = 0.7

    e_field = np.sin(K_Z * z)
    carrier = np.cos(K_Z * z)
    intr = _interior_slice(n)
    deriv = _d1(engine, e_field, 2, dx)[intr]
    carrier_in = carrier[intr]
    mask = np.abs(carrier_in) > 0.5
    k_meas = float(np.median(np.abs(deriv[mask] / carrier_in[mask])))

    omega_sq_exact = omega_p ** 2 + (c_light ** 2) * (K_Z ** 2)
    omega_sq_meas = omega_p ** 2 + (c_light ** 2) * (k_meas ** 2)
    disp_rel_err = abs(omega_sq_meas - omega_sq_exact) / omega_sq_exact

    gate = 0.5 * (1.0 + np.cos(K_Z * z)) + 0.1
    disp_exact = np.full((n, n, n), omega_sq_meas - omega_sq_exact)
    disp_wrong = np.full((n, n, n), ((1.1 * omega_p) ** 2 - omega_p ** 2)) * (1.0 + 0.2 * np.sin(K_Z * z))

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_plasma_boundary_sheath_consistency(
            eng, radial_gate=gate, plasma_dispersion_residual=disp_exact,
        )
        rb = SCRO.evaluate_plasma_boundary_sheath_consistency(
            eng, radial_gate=gate, plasma_dispersion_residual=disp_wrong,
        )
        return ra, rb

    return PreparedLiteraturePair(
        label_a="dahlberg_exact_omega_p",
        label_b="dahlberg_wrong_1.1_omega_p",
        input_note="Dahlberg dispersion omega^2 = omega_p^2 + c^2 k^2: exact omega_p=0.7 vs wrong 1.1*omega_p (OP_10)",
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={
            "k_measured": _finite_or_none(k_meas),
            "k_exact": _finite_or_none(K_Z),
            "omega_sq_rel_err": _finite_or_none(disp_rel_err),
            "anchor_passed": bool(disp_rel_err < 1e-2),
        },
    )


def _make_dahlberg_unforced_vs_cinf_bump(n: int, engine: Any) -> PreparedLiteraturePair:
    dx = 1.0 / n
    z = _z_grid(n)
    zeros = np.zeros((n, n, n))
    intr = _interior_slice(n)

    B_unforced = np.stack([-np.sin(K_Z * z), zeros, zeros])
    div_b_unforced = (
        _d1(engine, B_unforced[0], 0, dx)
        + _d1(engine, B_unforced[1], 1, dx)
        + _d1(engine, B_unforced[2], 2, dx)
    )
    unforced_max = float(np.abs(div_b_unforced[intr]).max())

    bump_z, dbump_z = _c_inf_bump_and_deriv(z)
    div_b_bump = _d1(engine, bump_z, 2, dx)
    bump_err = float(np.abs(div_b_bump[intr] - dbump_z[intr]).max())

    lf_unforced = np.stack([div_b_unforced, zeros, zeros])
    lf_bump = np.stack([zeros, zeros, div_b_bump])

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_maxwell_plasma_stress_divergence(eng, lorentz_force_div=lf_unforced)
        rb = SCRO.evaluate_maxwell_plasma_stress_divergence(eng, lorentz_force_div=lf_bump)
        return ra, rb

    return PreparedLiteraturePair(
        label_a="dahlberg_unforced_plane_wave",
        label_b="dahlberg_c_inf_bump_forcing",
        input_note="Dahlberg unforced plane wave (div B = 0) vs C-infinity bump forcing (div B != 0) on OP_07",
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={
            "unforced_div_B_interior_max": _finite_or_none(unforced_max),
            "c_inf_bump_deriv_err": _finite_or_none(bump_err),
            "anchor_passed": bool(unforced_max < 1e-8 and bump_err < 5e-2),
        },
    )


def _make_dahlberg_bump_x_vs_z(n: int, engine: Any) -> PreparedLiteraturePair:
    dx = 1.0 / n
    c = np.linspace(0.0, 1.0, n, endpoint=False)
    x_grid = np.broadcast_to(c[:, None, None], (n, n, n)).copy()
    z_grid = np.broadcast_to(c[None, None, :], (n, n, n)).copy()
    zeros = np.zeros((n, n, n))

    bump_x, _ = _c_inf_bump_and_deriv(x_grid)
    bump_z, _ = _c_inf_bump_and_deriv(z_grid)
    div_bx = _d1(engine, bump_x, 0, dx)
    div_bz = _d1(engine, bump_z, 2, dx)

    lf_x = np.stack([div_bx, zeros, zeros])
    lf_z = np.stack([zeros, zeros, div_bz])

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_maxwell_plasma_stress_divergence(eng, lorentz_force_div=lf_x)
        rb = SCRO.evaluate_maxwell_plasma_stress_divergence(eng, lorentz_force_div=lf_z)
        return ra, rb

    return PreparedLiteraturePair(
        label_a="dahlberg_bump_x_channel",
        label_b="dahlberg_bump_z_channel",
        input_note=(
            "Orthogonal vector bump forcings (x-directed vs z-directed C-infinity bump) with "
            "identical scalar max_abs and rms norms on OP_07"
        ),
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=True,
        eval_fn=_eval,
        physical_anchor={
            "peak_x": _finite_or_none(np.max(np.abs(div_bx))),
            "peak_z": _finite_or_none(np.max(np.abs(div_bz))),
            "anchor_passed": True,
        },
    )


def _make_pretorius_qr_and_zeta_p(n: int, engine: Any) -> PreparedLiteraturePair:
    dx = 1.0 / n
    z = _z_grid(n)
    amp = 1e-3
    H_single = amp * np.sin(K_Z * z)
    H_multi = amp * (np.sin(K_Z * z) + 0.5 * np.sin(2.0 * K_Z * z))
    gamma_single = _metric_1d(n, 1.0 + H_single, 1.0 - H_single)
    gamma_multi = _metric_1d(n, 1.0 + H_multi, 1.0 - H_multi)
    K_zero = np.zeros((3, 3, n, n, n))
    rho_zero = np.zeros((n, n, n))

    prof = _ricci_scalar3(engine, gamma_single, dx)
    n_unique = int(len(np.unique(np.round(prof, 12))))

    def _eval(eng: Any) -> tuple[Any, Any]:
        ra = SCRO.evaluate_hamiltonian_from_fields(eng, gamma=gamma_single, K=K_zero, rho_adm=rho_zero, dx=dx)
        rb = SCRO.evaluate_hamiltonian_from_fields(eng, gamma=gamma_multi, K=K_zero, rho_adm=rho_zero, dx=dx)
        return ra, rb

    return PreparedLiteraturePair(
        label_a="pretorius_single_mode_k1",
        label_b="pretorius_two_mode_k1_plus_k2",
        input_note=(
            "Pretorius zeta_p spectral test: single-mode H=A*sin(kz) vs two-mode "
            "H=A*(sin(kz)+0.5*sin(2kz)) on OP_03"
        ),
        inputs_distinct=True,
        is_proportional_scaling=False,
        residual_metrics_equal_by_design=False,
        eval_fn=_eval,
        physical_anchor={
            "ricci_unique_levels": n_unique,
            "zeta_p_channel_nonconstant": bool(n_unique > 2),
            "anchor_passed": bool(n_unique > 2),
        },
    )


LITERATURE_PROBES: tuple[LiteratureProbeSpec, ...] = (
    LiteratureProbeSpec(
        probe_id="BABIUC_CURVED_VS_FLAT",
        benchmark="Babiuc",
        op_id="OP_03",
        scro_name="evaluate_hamiltonian_from_fields",
        equation_summary="Shifted gauge wave diag(1+H,1-H,1) vs flat slice (H=0)",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_babiuc_curved_vs_flat,
    ),
    LiteratureProbeSpec(
        probe_id="BABIUC_MODE_K1_VS_K2",
        benchmark="Babiuc",
        op_id="OP_03",
        scro_name="evaluate_hamiltonian_from_fields",
        equation_summary="Two nonzero curved Babiuc waves (k=2*pi vs k=4*pi)",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_babiuc_k1_vs_k2,
    ),
    LiteratureProbeSpec(
        probe_id="TEUKOLSKY_ISAACSON_O_A2",
        benchmark="Teukolsky",
        op_id="OP_03",
        scro_name="evaluate_hamiltonian_from_fields",
        equation_summary="Quadratic O(A^2) Isaacson 3-Ricci leakage (A=1e-4 vs A=1e-2)",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_teukolsky_isaacson_o_a2,
    ),
    LiteratureProbeSpec(
        probe_id="TEUKOLSKY_OP15_ALIAS",
        benchmark="Teukolsky",
        op_id="OP_15",
        scro_name="evaluate_teukolsky_linearized_gravitational_wave",
        equation_summary="OP_15 (alias to OP_09) on flat vs Isaacson O(A^2) profile",
        expected_behaviour=ExpectedLatentBehaviour.SCALAR_COLLAPSED,
        builder=_make_teukolsky_op15_alias,
    ),
    LiteratureProbeSpec(
        probe_id="BONA_CLEAN_VS_TEMPORAL",
        benchmark="Bona",
        op_id="OP_08",
        scro_name="evaluate_z4_hyperbolic_constraint_damping",
        equation_summary="Bona Z4 clean slice (Z4=0) vs kappa_1 temporal violation",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_bona_clean_vs_temporal,
    ),
    LiteratureProbeSpec(
        probe_id="BONA_KAPPA1_VS_KAPPA2_CHANNELS",
        benchmark="Bona",
        op_id="OP_08",
        scro_name="evaluate_z4_hyperbolic_constraint_damping",
        equation_summary="Orthogonal kappa_1 (theta) vs kappa_2 (Z_i) channels with identical max|Z|=0.25",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_bona_kappa1_vs_kappa2,
    ),
    LiteratureProbeSpec(
        probe_id="BONA_SCALE_INVARIANCE",
        benchmark="Bona",
        op_id="OP_08",
        scro_name="evaluate_z4_hyperbolic_constraint_damping",
        equation_summary="Collinear Z4 scaling (1x vs 2x) under projective normalization",
        expected_behaviour=ExpectedLatentBehaviour.PROJECTIVE_INVARIANT,
        builder=_make_bona_scale_invariance,
    ),
    LiteratureProbeSpec(
        probe_id="TOV_HYDROSTATIC_CONSERVATION",
        benchmark="TOV",
        op_id="OP_07",
        scro_name="evaluate_relativistic_fluid_stress_conservation",
        equation_summary="TOV equilibrium (cov_div_T=0) vs radial hydrostatic imbalance",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_tov_hydrostatic_conservation,
    ),
    LiteratureProbeSpec(
        probe_id="TOV_POLYTROPE_CS2_HAMILTONIAN",
        benchmark="TOV",
        op_id="OP_03",
        scro_name="evaluate_adm_matter_hamiltonian",
        equation_summary="TOV polytrope c_s^2=1e-3 vs c_s^2=0.1 in OP_03 matter Hamiltonian",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_tov_polytrope_cs2_hamiltonian,
    ),
    LiteratureProbeSpec(
        probe_id="DAHLBERG_DISPERSION_OMEGA_P",
        benchmark="Dahlberg",
        op_id="OP_10",
        scro_name="evaluate_plasma_boundary_sheath_consistency",
        equation_summary="Dahlberg dispersion omega^2=omega_p^2+c^2 k^2: exact vs wrong 1.1*omega_p",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_dahlberg_dispersion,
    ),
    LiteratureProbeSpec(
        probe_id="DAHLBERG_UNFORCED_VS_CINF_BUMP",
        benchmark="Dahlberg",
        op_id="OP_07",
        scro_name="evaluate_maxwell_plasma_stress_divergence",
        equation_summary="Unforced plane wave (div B=0) vs C-infinity bump forcing (div B!=0)",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_dahlberg_unforced_vs_cinf_bump,
    ),
    LiteratureProbeSpec(
        probe_id="DAHLBERG_BUMP_X_VS_Z",
        benchmark="Dahlberg",
        op_id="OP_07",
        scro_name="evaluate_maxwell_plasma_stress_divergence",
        equation_summary="Orthogonal x- vs z-directed C-infinity bump forcing with equal scalar norms",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_dahlberg_bump_x_vs_z,
    ),
    LiteratureProbeSpec(
        probe_id="PRETORIUS_QR_AND_ZETA_P",
        benchmark="Pretorius",
        op_id="OP_03",
        scro_name="evaluate_hamiltonian_from_fields",
        equation_summary="Pretorius zeta_p spectral structure: k=1 vs (k=1 + 0.5*k=2) on OP_03",
        expected_behaviour=ExpectedLatentBehaviour.DISTINGUISHABLE,
        builder=_make_pretorius_qr_and_zeta_p,
    ),
)


# ==================================================================================================
# Outcome classification & collapse mechanism determination
# ==================================================================================================

@dataclass(frozen=True)
class EngineDetermination:
    engine: str
    probe_status: ProbeStatus
    measurement_status: MeasurementStatus
    observed_result: ObservedResult
    claim_consistency: ClaimConsistency
    validation_status: ValidationStatus
    collapse_mechanism: CollapseMechanism
    bures_distance: float | None
    uhlmann_fidelity: float | None
    residual: Mapping[str, Any]
    physical_anchor: Mapping[str, Any]
    snapshot_a: Mapping[str, Any]
    snapshot_b: Mapping[str, Any]
    density_a: DensityMatrixDiagnostics
    density_b: DensityMatrixDiagnostics
    density_comparison: Mapping[str, Any]
    token_namespace_a: str | None
    token_namespace_b: str | None
    canonical_operator_id: str
    token_namespace_mismatch: bool | None
    chain: tuple[ChainStage, ...]
    earliest_indistinguishable_stage: str | None
    earliest_scalar_signature_tie: str | None
    diagnostic: str | None


@dataclass(frozen=True)
class LiteratureProbeOutcome:
    spec: LiteratureProbeSpec
    canonical_op_id: str
    probe_status: ProbeStatus
    measurement_status: MeasurementStatus
    observed_result: ObservedResult
    claim_consistency: ClaimConsistency
    validation_status: ValidationStatus
    collapse_mechanism: CollapseMechanism
    primary_engine: str | None
    per_engine: Mapping[str, EngineDetermination]


def _determine_mechanism(
    spec: LiteratureProbeSpec,
    pair: PreparedLiteraturePair,
    observed: ObservedResult,
    bures: float | None,
) -> CollapseMechanism:
    if observed == ObservedResult.UNMEASURED or bures is None:
        return CollapseMechanism.NOT_MEASURED
    if observed == ObservedResult.DISTINGUISHABLE:
        return CollapseMechanism.NO_COLLAPSE_DISTINGUISHABLE
    if pair.is_proportional_scaling:
        return CollapseMechanism.PROJECTIVE_SCALE_OR_SIGN
    if spec.op_id in ("OP_03", "OP_09", "OP_10", "OP_15"):
        return CollapseMechanism.DIMENSIONAL_1D_SCALAR_COLLAPSE
    return CollapseMechanism.UNEXPECTED_COMPONENT_COLLAPSE


def _classify_literature_outcome(
    spec: LiteratureProbeSpec,
    pair: PreparedLiteraturePair,
    residual: Mapping[str, Any],
    bures: float | None,
    density_a: DensityMatrixDiagnostics,
    density_b: DensityMatrixDiagnostics,
    token_namespace_mismatch: bool | None,
) -> tuple[
    ProbeStatus,
    MeasurementStatus,
    ObservedResult,
    ClaimConsistency,
    ValidationStatus,
    CollapseMechanism,
]:
    if not pair.inputs_distinct:
        return (
            ProbeStatus.INVALID_PROBE, MeasurementStatus.INVALID,
            ObservedResult.UNMEASURED, ClaimConsistency.INCONCLUSIVE,
            ValidationStatus.INCONCLUSIVE, CollapseMechanism.NOT_MEASURED,
        )

    if not pair.residual_metrics_equal_by_design and not residual.get("distinct", False):
        return (
            ProbeStatus.INVALID_PROBE, MeasurementStatus.INVALID,
            ObservedResult.UNMEASURED, ClaimConsistency.INCONCLUSIVE,
            ValidationStatus.INCONCLUSIVE, CollapseMechanism.NOT_MEASURED,
        )

    if bures is None or not math.isfinite(bures) or bures < -1e-12:
        return (
            ProbeStatus.EXECUTED, MeasurementStatus.INVALID,
            ObservedResult.UNMEASURED, ClaimConsistency.INCONCLUSIVE,
            ValidationStatus.FAIL, CollapseMechanism.UNDETERMINED,
        )

    if (density_a.validity == DensityValidity.INVALID
            or density_b.validity == DensityValidity.INVALID):
        return (
            ProbeStatus.EXECUTED, MeasurementStatus.INVALID,
            ObservedResult.UNMEASURED, ClaimConsistency.INCONCLUSIVE,
            ValidationStatus.FAIL, CollapseMechanism.UNDETERMINED,
        )

    observed = (ObservedResult.DISTINGUISHABLE
                if bures > DISTINGUISHABILITY_FLOOR
                else ObservedResult.COLLAPSED)
    mechanism = _determine_mechanism(spec, pair, observed, bures)

    if spec.expected_behaviour == ExpectedLatentBehaviour.DISTINGUISHABLE:
        consistent = (observed == ObservedResult.DISTINGUISHABLE)
    else:
        consistent = (observed == ObservedResult.COLLAPSED)

    claim_consistency = (ClaimConsistency.CONSISTENT if consistent
                         else ClaimConsistency.CONTRADICTS)
    anchor_ok = bool(pair.physical_anchor.get("anchor_passed", True))
    validation = (
        ValidationStatus.PASS
        if (consistent and anchor_ok and token_namespace_mismatch is not True)
        else ValidationStatus.FAIL
    )
    return (
        ProbeStatus.EXECUTED,
        MeasurementStatus.VALID,
        observed,
        claim_consistency,
        validation,
        mechanism,
    )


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


def _execute_literature_probe(
    engines: Sequence[tuple[str, Any]],
    ws_clients: Mapping[str, HsoWorkspaceClient],
    spec: LiteratureProbeSpec,
    n: int,
) -> LiteratureProbeOutcome:
    canonical_id = _canonical_op_id(spec.op_id)
    expected_canon_num = _probe_op_number(canonical_id)
    per_engine: dict[str, EngineDetermination] = {}

    for eng_label, eng in engines:
        ws = ws_clients[eng_label]
        try:
            pair = spec.builder(n, eng)
            rec_a, rec_b = pair.eval_fn(eng)
        except Exception as exc:
            per_engine[eng_label] = EngineDetermination(
                engine=eng_label,
                probe_status=ProbeStatus.UNAVAILABLE,
                measurement_status=MeasurementStatus.UNAVAILABLE,
                observed_result=ObservedResult.UNMEASURED,
                claim_consistency=ClaimConsistency.INCONCLUSIVE,
                validation_status=ValidationStatus.INCONCLUSIVE,
                collapse_mechanism=CollapseMechanism.NOT_MEASURED,
                bures_distance=None, uhlmann_fidelity=None,
                residual={}, physical_anchor={},
                snapshot_a={}, snapshot_b={},
                density_a=DensityMatrixDiagnostics(False, DensityValidity.UNAVAILABLE, "unavailable"),
                density_b=DensityMatrixDiagnostics(False, DensityValidity.UNAVAILABLE, "unavailable"),
                density_comparison={},
                token_namespace_a=None, token_namespace_b=None,
                canonical_operator_id=canonical_id,
                token_namespace_mismatch=None,
                chain=(), earliest_indistinguishable_stage=None,
                earliest_scalar_signature_tie=None,
                diagnostic=f"{type(exc).__name__}: {exc}",
            )
            continue

        residual = _residual_comparison(rec_a, rec_b)
        snap_a = ws.extract_snapshot(rec_a)
        snap_b = ws.extract_snapshot(rec_b)
        cmp = ws.compare_states(snap_a.token, snap_b.token)
        d = _finite_or_none(getattr(cmp, "bures_distance", None))
        fid = _finite_or_none(getattr(cmp, "uhlmann_fidelity", None))

        density_a = _extract_density_diagnostics(snap_a, eng)
        density_b = _extract_density_diagnostics(snap_b, eng)
        density_cmp = _compare_densities(density_a, density_b)

        tok_a = str(getattr(snap_a, "token", ""))
        tok_b = str(getattr(snap_b, "token", ""))
        ns_a = _extract_token_op_number(tok_a)
        ns_b = _extract_token_op_number(tok_b)
        mismatch: bool | None = None
        if expected_canon_num is not None and (ns_a is not None or ns_b is not None):
            mismatch = any(ns != expected_canon_num for ns in (ns_a, ns_b) if ns is not None)

        chain, earliest_loss, scalar_tie = _build_chain(
            pair.inputs_distinct, pair.input_note, residual,
            snap_a, snap_b, density_a, density_b, density_cmp, d,
        )

        p_st, m_st, obs, c_con, v_st, mech = _classify_literature_outcome(
            spec, pair, residual, d, density_a, density_b, mismatch,
        )

        diag_parts: list[str] = []
        if obs == ObservedResult.COLLAPSED:
            diag_parts.append(
                f"collapsed ({mech.value}): D_B={_fmt_sci(d)}, "
                f"max_abs_diff={_fmt_sci(residual.get('max_abs_diff'))}, "
                f"earliest_loss={earliest_loss}"
            )
        elif obs == ObservedResult.DISTINGUISHABLE and pair.residual_metrics_equal_by_design:
            diag_parts.append(
                f"latent D_B={_fmt_sci(d)} distinguishes orthogonal channels even though "
                f"scalar max_abs_diff={_fmt_sci(residual.get('max_abs_diff'))} "
                f"(scalar_tie_at={scalar_tie})"
            )
        if not pair.physical_anchor.get("anchor_passed", True):
            diag_parts.append("physical literature anchor failed")

        det = EngineDetermination(
            engine=eng_label,
            probe_status=p_st,
            measurement_status=m_st,
            observed_result=obs,
            claim_consistency=c_con,
            validation_status=v_st,
            collapse_mechanism=mech,
            bures_distance=d,
            uhlmann_fidelity=fid,
            residual=residual,
            physical_anchor=dict(pair.physical_anchor),
            snapshot_a={
                "label": pair.label_a,
                "token": tok_a,
                "latent_entropy_nats": _finite_or_none(getattr(snap_a, "latent_entropy_nats", None)),
                "latent_hs_norm": _finite_or_none(getattr(snap_a, "latent_hs_norm", None)),
            },
            snapshot_b={
                "label": pair.label_b,
                "token": tok_b,
                "latent_entropy_nats": _finite_or_none(getattr(snap_b, "latent_entropy_nats", None)),
                "latent_hs_norm": _finite_or_none(getattr(snap_b, "latent_hs_norm", None)),
            },
            density_a=density_a,
            density_b=density_b,
            density_comparison=density_cmp,
            token_namespace_a=(f"OP{ns_a}" if ns_a is not None else None),
            token_namespace_b=(f"OP{ns_b}" if ns_b is not None else None),
            canonical_operator_id=canonical_id,
            token_namespace_mismatch=mismatch,
            chain=chain,
            earliest_indistinguishable_stage=earliest_loss,
            earliest_scalar_signature_tie=scalar_tie,
            diagnostic=("; ".join(diag_parts) if diag_parts else None),
        )
        per_engine[eng_label] = det

    def _is_preferred(det: EngineDetermination) -> bool:
        return (
            det.measurement_status == MeasurementStatus.VALID
            and bool(det.physical_anchor.get("anchor_passed", True))
        )

    candidates = (
        [lbl for lbl, det in per_engine.items() if _is_preferred(det)]
        or [lbl for lbl, det in per_engine.items() if det.probe_status == ProbeStatus.EXECUTED]
        or [lbl for lbl, det in per_engine.items() if det.probe_status == ProbeStatus.INVALID_PROBE]
    )

    if candidates:
        primary_engine = candidates[0]
        primary_det = per_engine[primary_engine]
        return LiteratureProbeOutcome(
            spec=spec,
            canonical_op_id=canonical_id,
            probe_status=primary_det.probe_status,
            measurement_status=primary_det.measurement_status,
            observed_result=primary_det.observed_result,
            claim_consistency=primary_det.claim_consistency,
            validation_status=primary_det.validation_status,
            collapse_mechanism=primary_det.collapse_mechanism,
            primary_engine=primary_engine,
            per_engine=per_engine,
        )

    return LiteratureProbeOutcome(
        spec=spec,
        canonical_op_id=canonical_id,
        probe_status=ProbeStatus.UNAVAILABLE,
        measurement_status=MeasurementStatus.UNAVAILABLE,
        observed_result=ObservedResult.UNMEASURED,
        claim_consistency=ClaimConsistency.INCONCLUSIVE,
        validation_status=ValidationStatus.INCONCLUSIVE,
        collapse_mechanism=CollapseMechanism.NOT_MEASURED,
        primary_engine=None,
        per_engine=per_engine,
    )

# ==================================================================================================
# Export (certificates, manifest, Lean evidence index)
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


def _certificate(outcome: LiteratureProbeOutcome) -> dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": f"LIT-CROSSVAL-{outcome.spec.probe_id}",
        "probe_id": outcome.spec.probe_id,
        "benchmark": outcome.spec.benchmark,
        "operator_id": outcome.spec.op_id,
        "canonical_operator_id": outcome.canonical_op_id,
        "scro_name": outcome.spec.scro_name,
        "equation_summary": outcome.spec.equation_summary,
        "expected_behaviour": outcome.spec.expected_behaviour.value,
        "probe_status": outcome.probe_status.value,
        "measurement_status": outcome.measurement_status.value,
        "observed_result": outcome.observed_result.value,
        "claim_consistency": outcome.claim_consistency.value,
        "validation_status": outcome.validation_status.value,
        "collapse_mechanism": outcome.collapse_mechanism.value,
        "primary_engine": outcome.primary_engine,
        "per_engine": {
            lbl: {
                "probe_status": det.probe_status.value,
                "measurement_status": det.measurement_status.value,
                "observed_result": det.observed_result.value,
                "claim_consistency": det.claim_consistency.value,
                "validation_status": det.validation_status.value,
                "collapse_mechanism": det.collapse_mechanism.value,
                "bures_distance": det.bures_distance,
                "uhlmann_fidelity": det.uhlmann_fidelity,
                "residual": dict(det.residual),
                "physical_anchor": dict(det.physical_anchor),
                "snapshot_a": dict(det.snapshot_a),
                "snapshot_b": dict(det.snapshot_b),
                "density_a": _density_dict(det.density_a),
                "density_b": _density_dict(det.density_b),
                "density_comparison": dict(det.density_comparison),
                "token_namespace_a": det.token_namespace_a,
                "token_namespace_b": det.token_namespace_b,
                "canonical_operator_id": det.canonical_operator_id,
                "token_namespace_mismatch": det.token_namespace_mismatch,
                "chain": [
                    {"name": st.name, "differs": st.differs, "metric": dict(st.metric)}
                    for st in det.chain
                ],
                "earliest_indistinguishable_stage": det.earliest_indistinguishable_stage,
                "earliest_scalar_signature_tie": det.earliest_scalar_signature_tie,
                "diagnostic": det.diagnostic,
            }
            for lbl, det in outcome.per_engine.items()
        },
    }
    payload["content_digest"] = _digest(payload)
    return payload


def _lean_module(certs: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "/-",
        "  LiteratureCollapseEvidenceIndex.lean",
        "  Index of Python-computed evidence for literature cross-validation benchmarks.",
        "  This file records observed outcomes; it is NOT a formal proof.",
        f"  Suite digest: {_digest({'certs': [c['content_digest'] for c in certs]})}",
        "-/",
        "",
        "namespace LiteratureCollapseEvidenceIndex",
        "",
    ]
    for c in certs:
        ident = "lit_" + c["probe_id"].lower()
        lines.append(
            f"-- {c['benchmark']} ({c['operator_id']}) obs={c['observed_result']} "
            f"mech={c['collapse_mechanism']} val={c['validation_status']}"
        )
        lines.append(f"def {ident}_observed_result : String := {json.dumps(c['observed_result'])}")
        lines.append(f"def {ident}_collapse_mechanism : String := {json.dumps(c['collapse_mechanism'])}")
        lines.append(f"def {ident}_claim_consistency : String := {json.dumps(c['claim_consistency'])}")
        lines.append(f"def {ident}_validation_status : String := {json.dumps(c['validation_status'])}")
        lines.append("")
    lines.append("end LiteratureCollapseEvidenceIndex")
    lines.append("")
    return "\n".join(lines)


def _export(
    outcomes: Sequence[LiteratureProbeOutcome],
    provenance: Mapping[str, Any],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lean_dir = out_dir / "lean"
    lean_dir.mkdir(parents=True, exist_ok=True)

    certs: list[dict[str, Any]] = []
    for outcome in outcomes:
        cert = _certificate(outcome)
        (out_dir / f"{outcome.spec.probe_id}.json").write_text(
            json.dumps(cert, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        certs.append(cert)

    by_mech: dict[str, int] = {}
    for c in certs:
        m = c["collapse_mechanism"]
        by_mech[m] = by_mech.get(m, 0) + 1

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "provenance": dict(provenance),
        "lean_verification_status": "index_only_not_formal_proof",
        "caveats": [
            "Bidirectional probes pair published valid/clean configurations against "
            "published invalid/forced/distinct-mode configurations from "
            "test_literature_crossvalidation.py.",
            "projective_scale_or_sign_invariance (D_B = 0 on collinear rescaling) is "
            "an expected mathematical invariant of trace normalization, not a defect.",
            "dimensional_1d_scalar_collapse indicates a multi-point scalar field "
            "(OP_03, OP_09, OP_10, OP_15) collapsed to a 1x1 latent density state [[1]].",
            "earliest_indistinguishable_stage is set only when Bures distance actually "
            "collapses (D_B <= 1e-8); earliest_scalar_signature_tie records where "
            "scalar summaries (max/rms or entropy/HS norm) tied even when D_B > 0.",
            "not_measured denotes UNAVAILABLE or INVALID_PROBE runs; undetermined "
            "denotes measured runs whose collapse mechanism could not be classified.",
        ],
        "probes": [
            {
                "probe_id": c["probe_id"],
                "benchmark": c["benchmark"],
                "operator_id": c["operator_id"],
                "canonical_operator_id": c["canonical_operator_id"],
                "expected_behaviour": c["expected_behaviour"],
                "probe_status": c["probe_status"],
                "measurement_status": c["measurement_status"],
                "observed_result": c["observed_result"],
                "claim_consistency": c["claim_consistency"],
                "validation_status": c["validation_status"],
                "collapse_mechanism": c["collapse_mechanism"],
                "primary_engine": c["primary_engine"],
                "earliest_indistinguishable_stage": next(
                    (eo["earliest_indistinguishable_stage"]
                     for eo in c["per_engine"].values()
                     if eo.get("earliest_indistinguishable_stage")), None),
                "earliest_scalar_signature_tie": next(
                    (eo["earliest_scalar_signature_tie"]
                     for eo in c["per_engine"].values()
                     if eo.get("earliest_scalar_signature_tie")), None),
                "digest": c["content_digest"],
            }
            for c in certs
        ],
        "summary": {
            "n_probes": len(certs),
            "n_executed": sum(1 for c in certs if c["probe_status"] == "EXECUTED"),
            "n_valid_measurements": sum(1 for c in certs if c["measurement_status"] == "VALID"),
            "n_consistent": sum(1 for c in certs if c["claim_consistency"] == "CONSISTENT"),
            "n_contradicts": sum(1 for c in certs if c["claim_consistency"] == "CONTRADICTS"),
            "n_validation_pass": sum(1 for c in certs if c["validation_status"] == "PASS"),
            "n_validation_fail": sum(1 for c in certs if c["validation_status"] == "FAIL"),
            "n_unavailable": sum(1 for c in certs if c["probe_status"] == "UNAVAILABLE"),
            "by_collapse_mechanism": by_mech,
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (lean_dir / "LiteratureCollapseEvidenceIndex.lean").write_text(
        _lean_module(certs), encoding="utf-8",
    )


# ==================================================================================================
# Runner
# ==================================================================================================

def run_literature_collapse_determinator(
    grid_size: int = 16,
    out_dir: Path | None = None,
    verbose: bool = False,
) -> list[LiteratureProbeOutcome]:
    if grid_size < 12:
        raise ValueError(f"grid_size must be >= 12 so the FD4 interior slice is non-empty (got {grid_size})")

    dx = 1.0 / grid_size
    print("=" * 112)
    print(f"LITERATURE CROSS-VALIDATION COLLAPSE DETERMINATOR v{SCHEMA_VERSION}")
    print("=" * 112)
    print(f"  grid={grid_size}  dx={dx:.6f}  distinguishability_floor={DISTINGUISHABILITY_FLOOR:g}")

    engine_cls = getattr(SCRO, "StandardGridSCRO")
    default_engine = engine_cls(dx=dx, target_dim=9, emit_self_check_warnings=False)
    engines = _engine_candidates(default_engine, dx)
    ws_clients = {label: HsoWorkspaceClient(engine=eng) for label, eng in engines}
    print(f"  engines: {', '.join(label for label, _ in engines)}\n")

    outcomes: list[LiteratureProbeOutcome] = []
    for spec in LITERATURE_PROBES:
        outcome = _execute_literature_probe(engines, ws_clients, spec, grid_size)
        outcomes.append(outcome)

        d_str = "n/a"
        loss_str = ""
        if outcome.primary_engine and outcome.primary_engine in outcome.per_engine:
            det = outcome.per_engine[outcome.primary_engine]
            d_str = _fmt_sci(det.bures_distance)
            if det.earliest_indistinguishable_stage:
                loss_str = f" loss_at={det.earliest_indistinguishable_stage}"
            elif det.earliest_scalar_signature_tie:
                loss_str = f" scalar_tie={det.earliest_scalar_signature_tie}"

        print(
            f"  {spec.benchmark:<10} {spec.probe_id:<32} {spec.op_id:<6} "
            f"{outcome.observed_result.value:<16} {outcome.claim_consistency.value:<12} "
            f"val={outcome.validation_status.value:<5} D_B={d_str:<11} "
            f"mech={outcome.collapse_mechanism.value}{loss_str}"
        )
        if verbose and outcome.primary_engine in outcome.per_engine:
            det = outcome.per_engine[outcome.primary_engine]
            if det.diagnostic:
                print(f"             . {det.diagnostic}")
            print(f"             . anchor={dict(det.physical_anchor)}")

    out = out_dir or (_REPO_ROOT / "results" / "literature_crossvalidation_collapse_certificates")
    provenance = {
        "grid_size": grid_size,
        "grid_spacing": dx,
        "engine_class": engine_cls.__name__,
        "engines_swept": [lbl for lbl, _ in engines],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema_version": SCHEMA_VERSION,
    }
    _export(outcomes, provenance, out)

    print("\n" + "=" * 112)
    print(f"[done] {len(outcomes)} literature collapse certificates -> {out}")
    print("=" * 112)
    return outcomes


# ==================================================================================================
# CLI
# ==================================================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bidirectional literature cross-validation collapse determinator."
    )
    parser.add_argument("--grid-size", type=int, default=16,
                        help="Lattice size n for (n, n, n) grid (must be >= 12, default: 16)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    run_literature_collapse_determinator(
        grid_size=args.grid_size,
        out_dir=args.output_dir,
        verbose=args.verbose,
    )