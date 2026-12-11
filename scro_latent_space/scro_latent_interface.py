#!/usr/bin/env python3
"""
scro_latent_interface.py
========================

Typed interface and evidence models for the SCRO / HSO latent-space boundary.

Design principles
-----------------
* Backend observations are authoritative only when successfully returned and validated.
* Missing measurements remain unavailable; they are never silently converted to zero.
* Tokens identify backend objects but do not, by themselves, prove state inequality.
* Local Raychaudhuri diagnostics are not promoted into global topological-censorship claims.
* Python-generated Lean output is an evidence record, not a proof of the underlying physics.
* Numerical values, provenance, and verdicts are kept separate.

This module deliberately treats the Python/Rust boundary as an untrusted input boundary.
It uses ``object`` at dynamic boundaries and validates values before constructing typed
value objects. It requires NumPy for trajectory calculations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Final, Mapping, Protocol, Sequence, TypeAlias

import numpy as np
from numpy.typing import NDArray


# ======================================================================================
# 1. Constants and scalar types
# ======================================================================================

F64Array: TypeAlias = NDArray[np.float64]
Metadata: TypeAlias = Mapping[str, object]

SCHEMA_VERSION: Final[str] = "2.4.0"
FX_SCALE: Final[int] = 10**12

# These are numerical policy defaults, not universal physical constants.
NULL_ENERGY_TOL: Final[float] = 1e-14
EFE_RESIDUAL_TOL: Final[float] = 1e-10
ENTROPY_PARITY_TOL: Final[float] = 1e-6
BACKEND_SHAPE_TOL: Final[float] = 0.25
HSO_RESPONSE_FLOOR: Final[float] = 1e-12

PHYSICAL_NORM_UNITS: Final[str] = "weighted_mandel10_norm_absolute_unnormalized"
LATENT_DISTANCE_UNITS: Final[str] = "bures_distance_dimensionless"


class BackendLatentStatus(str, Enum):
    VERIFIED = "VERIFIED"
    DIVERGENT = "DIVERGENT"
    UNRESPONSIVE = "UNRESPONSIVE"
    EXPECTED_COLLAPSE = "EXPECTED_COLLAPSE"
    UNAVAILABLE = "UNAVAILABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class GeometricCollapseStatus(str, Enum):
    """Local throat/focusing assessment; not a global censorship theorem."""
    LOCAL_FOCUSING_OBSTRUCTION = "LOCAL_FOCUSING_OBSTRUCTION"
    NEC_VIOLATION_DETECTED = "NEC_VIOLATION_DETECTED"
    NOT_EVALUATED = "NOT_EVALUATED"


class SpectralVerdict(str, Enum):
    ZERO_VARIANCE = "ZERO_VARIANCE"
    EXACT_RANK1 = "EXACT_RANK1"
    NUMERICAL_RANK1 = "NUMERICAL_RANK1"
    LOW_ENTROPY_DOMINANT_MODE = "LOW_ENTROPY_DOMINANT_MODE"
    LOW_ENTROPY = "LOW_ENTROPY"
    FULL_RANK_LOW_AMPLITUDE = "FULL_RANK_LOW_AMPLITUDE"
    FULL_RANK_DISPERSED = "FULL_RANK_DISPERSED"
    NOT_EVALUATED = "NOT_EVALUATED"


class CouplingVerdict(str, Enum):
    NOT_EVALUATED = "NOT_EVALUATED"
    NO_MATTER_SOURCE = "NO_MATTER_SOURCE"
    MATTER_GEOMETRY_DECOUPLED = "MATTER_GEOMETRY_DECOUPLED"
    WEAK_BACKREACTION = "WEAK_BACKREACTION"
    COUPLED_BACKREACTION = "COUPLED_BACKREACTION"
    COUPLED_INCONSISTENT_EFE = "COUPLED_INCONSISTENT_EFE"
    HSO_REPRESENTATION_FAILURE = "HSO_REPRESENTATION_FAILURE"


# ======================================================================================
# 2. Validation and serialization helpers
# ======================================================================================

def _finite_float(value: object, name: str) -> float:
    """Parse a finite real scalar without silently substituting a default."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, not bool")
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be a real number; received {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite; received {result!r}")
    return result


def _nonnegative_float(value: object, name: str) -> float:
    result = _finite_float(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative; received {result}")
    return result


def _required_mapping_value(mapping: Mapping[str, object], key: str) -> object:
    if key not in mapping:
        raise ValueError(f"Backend response is missing required field {key!r}")
    return mapping[key]


def _json_safe(value: object) -> object:
    """Convert supported values to deterministic JSON-compatible data."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float cannot be serialized")
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, HsoToken):
        return value.value
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    raise TypeError(f"Unsupported value in canonical JSON payload: {type(value).__name__}")


def _canonical_digest(payload: Mapping[str, object]) -> str:
    raw = json.dumps(
        _json_safe(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _to_fx(value: float | None) -> int | None:
    """Convert a finite scalar to a fixed-point integer; preserve missing values."""
    if value is None:
        return None
    number = _finite_float(value, "fixed-point input")
    return int(round(number * FX_SCALE))


def _lean_string(value: str) -> str:
    """Escape a Python string as a Lean string literal."""
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _lean_identifier(value: str, prefix: str = "cert") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", value)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "unnamed"
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return f"{prefix}_{cleaned}"


# ======================================================================================
# 3. Opaque HSO tokens and validated comparison values
# ======================================================================================

@dataclass(frozen=True, slots=True)
class HsoToken:
    """Opaque backend token. Equality means identifier equality, not independently
    verified density-matrix equality.
    """
    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, str) or not self.value:
            raise ValueError("HsoToken must contain a non-empty string")
        if re.fullmatch(r"HSO_[A-Za-z0-9_]+", self.value) is None:
            raise ValueError(f"Malformed HSO token: {self.value!r}")

    @property
    def operator_prefix(self) -> str:
        parts = self.value.split("_")
        if len(parts) >= 3 and parts[1] == "OP":
            return f"OP_{parts[2]}"
        if len(parts) >= 2:
            return parts[1]
        return "UNKNOWN"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class HsoComparison:
    token_a: HsoToken
    token_b: HsoToken
    bures_distance: float
    uhlmann_fidelity: float
    method: str
    is_identity: bool = False

    def __post_init__(self) -> None:
        distance = _nonnegative_float(self.bures_distance, "bures_distance")
        fidelity = _finite_float(self.uhlmann_fidelity, "uhlmann_fidelity")
        if not 0.0 <= fidelity <= 1.0:
            raise ValueError(f"Uhlmann fidelity must be in [0, 1], got {fidelity}")
        if not self.method:
            raise ValueError("Comparison method must be non-empty")
        if self.is_identity and self.token_a != self.token_b:
            raise ValueError("Identity shortcut requires identical token identifiers")
        if self.is_identity and (distance != 0.0 or fidelity != 1.0):
            raise ValueError("Identity shortcut must report distance 0 and fidelity 1")
        object.__setattr__(self, "bures_distance", distance)
        object.__setattr__(self, "uhlmann_fidelity", fidelity)


@dataclass(frozen=True, slots=True)
class HsoStateSnapshot:
    token: HsoToken
    latent_hs_norm: float
    latent_entropy_nats: float | None
    entropy_is_default_artifact: bool
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        norm = _nonnegative_float(self.latent_hs_norm, "latent_hs_norm")
        entropy = self.latent_entropy_nats
        if entropy is not None:
            entropy = _nonnegative_float(entropy, "latent_entropy_nats")
        copied = dict(self.metadata)
        object.__setattr__(self, "latent_hs_norm", norm)
        object.__setattr__(self, "latent_entropy_nats", entropy)
        object.__setattr__(self, "metadata", MappingProxyType(copied))


# ======================================================================================
# 4. Local Raychaudhuri / throat diagnostic
# ======================================================================================

@dataclass(frozen=True, slots=True)
class TopologicalCensorshipReport:
    """A conservative local diagnostic.

    A positive lower bound on T_kk, together with a stationary-throat assumption,
    the usual Einstein-equation sign convention, and a sufficiently small EFE
    residual, implies a local focusing obstruction to positive null flaring at
    theta=0. This is not by itself a proof of global topological censorship,
    horizon formation, or dynamical pinch-off.
    """
    nec_satisfied: bool | None
    min_null_energy_density: float
    flaring_condition_satisfied: bool | None
    raychaudhuri_focusing_mandated: bool
    status: GeometricCollapseStatus
    efe_max_abs_residual: float
    assumptions_checked: tuple[str, ...]
    mechanism: str
    mathematical_statement: str

    @classmethod
    def evaluate(
        cls,
        min_null_energy_density: float,
        is_stationary_throat_claim: bool,
        efe_max_abs_residual: float,
        *,
        nec_tolerance: float = NULL_ENERGY_TOL,
        efe_tolerance: float = EFE_RESIDUAL_TOL,
    ) -> "TopologicalCensorshipReport":
        tkk = _finite_float(min_null_energy_density, "min_null_energy_density")
        efe_residual = _nonnegative_float(efe_max_abs_residual, "efe_max_abs_residual")
        nec_tol = _nonnegative_float(nec_tolerance, "nec_tolerance")
        efe_tol = _nonnegative_float(efe_tolerance, "efe_tolerance")

        nec_ok = tkk >= -nec_tol
        assumptions = (
            "Einstein-equation convention R_ab k^a k^b = 8*pi*T_ab k^a k^b",
            "affinely parameterized null congruence",
            "four-dimensional null Raychaudhuri equation",
            "evaluation at a candidate throat with theta = 0",
            "non-negative shear-squared contribution",
        )

        if not nec_ok:
            return cls(
                nec_satisfied=False,
                min_null_energy_density=tkk,
                flaring_condition_satisfied=None,
                raychaudhuri_focusing_mandated=False,
                status=GeometricCollapseStatus.NEC_VIOLATION_DETECTED,
                efe_max_abs_residual=efe_residual,
                assumptions_checked=assumptions,
                mechanism=(
                    "The supplied null-energy lower bound violates the configured NEC "
                    "tolerance. This does not establish that a throat exists or that "
                    "its flaring condition is satisfied."
                ),
                mathematical_statement=(
                    f"T_kk,min={tkk:.17g} < -tol={-nec_tol:.17g}; "
                    "the NEC is not established for this sample."
                ),
            )

        if not is_stationary_throat_claim:
            return cls(
                nec_satisfied=True,
                min_null_energy_density=tkk,
                flaring_condition_satisfied=None,
                raychaudhuri_focusing_mandated=False,
                status=GeometricCollapseStatus.NOT_EVALUATED,
                efe_max_abs_residual=efe_residual,
                assumptions_checked=assumptions,
                mechanism=(
                    "The input does not assert a stationary throat. No throat-flaring "
                    "or collapse conclusion is drawn."
                ),
                mathematical_statement="No stationary-throat proposition was evaluated.",
            )

        if efe_residual > efe_tol:
            return cls(
                nec_satisfied=True,
                min_null_energy_density=tkk,
                flaring_condition_satisfied=None,
                raychaudhuri_focusing_mandated=False,
                status=GeometricCollapseStatus.NOT_EVALUATED,
                efe_max_abs_residual=efe_residual,
                assumptions_checked=assumptions,
                mechanism=(
                    "The EFE residual exceeds the configured tolerance. The local "
                    "Raychaudhuri implication is not promoted to a physical verdict."
                ),
                mathematical_statement=(
                    f"|EFE residual|_max={efe_residual:.17g} > tol={efe_tol:.17g}."
                ),
            )

        if tkk > nec_tol:
            return cls(
                nec_satisfied=True,
                min_null_energy_density=tkk,
                flaring_condition_satisfied=False,
                raychaudhuri_focusing_mandated=True,
                status=GeometricCollapseStatus.LOCAL_FOCUSING_OBSTRUCTION,
                efe_max_abs_residual=efe_residual,
                assumptions_checked=assumptions,
                mechanism=(
                    "Under the stated local assumptions, strictly positive T_kk "
                    "makes the null expansion derivative negative at theta=0. "
                    "This obstructs the positive null flaring condition for the "
                    "candidate stationary throat."
                ),
                mathematical_statement=(
                    "At theta=0, d(theta)/d(lambda) = "
                    "-sigma_ab*sigma^ab - 8*pi*T_kk < 0 "
                    "when T_kk>0 (with the stated convention)."
                ),
            )

        return cls(
            nec_satisfied=True,
            min_null_energy_density=tkk,
            flaring_condition_satisfied=None,
            raychaudhuri_focusing_mandated=False,
            status=GeometricCollapseStatus.NOT_EVALUATED,
            efe_max_abs_residual=efe_residual,
            assumptions_checked=assumptions,
            mechanism=(
                "The supplied null-energy lower bound is non-negative within "
                "tolerance but is not strictly positive enough to establish the "
                "claimed focusing obstruction."
            ),
            mathematical_statement=(
                f"T_kk,min={tkk:.17g} is not greater than tolerance {nec_tol:.17g}."
            ),
        )


# ======================================================================================
# 5. Latent trajectories and susceptibility
# ======================================================================================

@dataclass(frozen=True, slots=True)
class LatentSweepPoint:
    alpha: float
    physical_response_b: float
    hso_bures_proxy_b: float
    backend_hso_distance: float | None
    backend_token: HsoToken
    hamiltonian_residual: float
    momentum_residual: float
    efe_relative_residual: float
    rust_entropy_nats: float | None
    python_entropy_nats: float | None

    def __post_init__(self) -> None:
        for name in (
            "alpha", "physical_response_b", "hso_bures_proxy_b",
            "hamiltonian_residual", "momentum_residual", "efe_relative_residual",
        ):
            _finite_float(getattr(self, name), name)
        if self.hso_bures_proxy_b < 0.0:
            raise ValueError("hso_bures_proxy_b must be non-negative")
        if self.backend_hso_distance is not None:
            _nonnegative_float(self.backend_hso_distance, "backend_hso_distance")
        for name in ("rust_entropy_nats", "python_entropy_nats"):
            value = getattr(self, name)
            if value is not None:
                _nonnegative_float(value, name)


def _compute_linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        raise ValueError("Slope requires equal-length sequences with at least two points")
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
        raise ValueError("Slope inputs must be finite")
    dx = x_arr - float(np.mean(x_arr))
    denominator = float(np.dot(dx, dx))
    if denominator <= 0.0:
        raise ValueError("Alpha values must not all be identical")
    return float(np.dot(dx, y_arr - float(np.mean(y_arr))) / denominator)


def _normalized_shape(values: Sequence[float], floor: float) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    scale = float(np.max(np.abs(arr))) if arr.size else 0.0
    return arr / scale if scale > floor else np.zeros_like(arr)


@dataclass(frozen=True, slots=True)
class BackendLatentTrajectory:
    alphas: tuple[float, ...]
    backend_distances: tuple[float | None, ...]
    python_bures_proxies: tuple[float, ...]
    physical_responses: tuple[float, ...]
    tokens: tuple[HsoToken, ...]
    chi_backend: float | None
    chi_physical: float | None
    chi_python_hso: float | None
    shape_max_deviation: float | None
    status: BackendLatentStatus
    unresponsive: bool
    diagnostic_reason: str | None

    @classmethod
    def analyze(
        cls,
        alphas: Sequence[float],
        backend_distances: Sequence[float | None],
        python_proxies: Sequence[float],
        physical_responses: Sequence[float],
        tokens: Sequence[HsoToken],
        collapse_expected: bool = False,
    ) -> "BackendLatentTrajectory":
        alpha_values = tuple(_finite_float(v, "alpha") for v in alphas)
        backend_values = tuple(
            None if v is None else _nonnegative_float(v, "backend distance")
            for v in backend_distances
        )
        python_values = tuple(
            _nonnegative_float(v, "Python Bures proxy") for v in python_proxies
        )
        physical_values = tuple(
            _finite_float(v, "physical response") for v in physical_responses
        )
        token_values = tuple(tokens)

        lengths = {
            len(alpha_values), len(backend_values), len(python_values),
            len(physical_values), len(token_values),
        }
        if len(lengths) != 1:
            raise ValueError(
                "Trajectory arrays must have identical lengths: "
                f"alphas={len(alpha_values)}, backend={len(backend_values)}, "
                f"python={len(python_values)}, physical={len(physical_values)}, "
                f"tokens={len(token_values)}"
            )
        if len(alpha_values) < 2:
            raise ValueError("At least two trajectory points are required")
        if len(set(alpha_values)) < 2:
            raise ValueError("At least two distinct alpha values are required")

        if any(value is None for value in backend_values):
            return cls(
                alpha_values, backend_values, python_values, physical_values,
                token_values, None, _compute_linear_slope(alpha_values, physical_values),
                _compute_linear_slope(alpha_values, python_values), None,
                BackendLatentStatus.UNAVAILABLE, False,
                "One or more authoritative backend distances are unavailable.",
            )

        backend_nonnull = tuple(float(value) for value in backend_values if value is not None)
        chi_backend = _compute_linear_slope(alpha_values, backend_nonnull)
        chi_physical = _compute_linear_slope(alpha_values, physical_values)
        chi_python = _compute_linear_slope(alpha_values, python_values)

        backend_max = max(backend_nonnull, default=0.0)
        physical_span = max(physical_values) - min(physical_values)
        unresponsive = (
            not collapse_expected
            and backend_max <= HSO_RESPONSE_FLOOR
            and physical_span > HSO_RESPONSE_FLOOR
        )

        backend_shape = _normalized_shape(backend_nonnull, HSO_RESPONSE_FLOOR)
        python_shape = _normalized_shape(python_values, HSO_RESPONSE_FLOOR)
        shape_deviation = float(np.max(np.abs(backend_shape - python_shape)))

        if collapse_expected and backend_max <= HSO_RESPONSE_FLOOR:
            status = BackendLatentStatus.EXPECTED_COLLAPSE
            reason = "Backend response is below the response floor, as prescribed."
        elif unresponsive:
            status = BackendLatentStatus.UNRESPONSIVE
            reason = (
                "The physical response varies across the sweep, but the authoritative "
                "backend distance remains below the configured response floor."
            )
        elif shape_deviation <= BACKEND_SHAPE_TOL:
            status = BackendLatentStatus.VERIFIED
            reason = None
        else:
            status = BackendLatentStatus.DIVERGENT
            reason = (
                f"Normalized backend/Python trajectory shape deviation "
                f"{shape_deviation:.6g} exceeds tolerance {BACKEND_SHAPE_TOL:.6g}."
            )

        return cls(
            alpha_values, backend_values, python_values, physical_values, token_values,
            chi_backend, chi_physical, chi_python, shape_deviation,
            status, unresponsive, reason,
        )


# ======================================================================================
# 6. Lean evidence records (not generated mathematical proofs)
# ======================================================================================

@dataclass(frozen=True, slots=True)
class LeanProofObligation:
    """A named proposition and its externally computed observation.

    ``holds`` is evidence supplied by the Python experiment. It is not a Lean proof.
    """
    name: str
    statement: str
    holds: bool

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Proof-obligation name must be non-empty")
        if not self.statement.strip():
            raise ValueError("Proof-obligation statement must be non-empty")


@dataclass(frozen=True, slots=True)
class LeanFixedPointCertificate:
    experiment_id: str
    digest: str
    chi_physical_fx: int | None
    chi_backend_fx: int | None
    efe_relative_error_fx: int | None
    bures_distance_fx: int | None
    psd_verified: bool | None
    throat_focusing_obstruction: bool
    certified: bool
    obligations: tuple[LeanProofObligation, ...]

    def to_lean_module(self) -> str:
        """Emit a self-contained Lean evidence data module.

        The generated definitions store observations. They deliberately do not
        manufacture theorem declarations from Python booleans.
        """
        ident = _lean_identifier(self.experiment_id)
        obligation_lines = []
        for obligation in self.obligations:
            obligation_lines.append(
                "  { name := "
                + _lean_string(obligation.name)
                + ", statement := "
                + _lean_string(obligation.statement)
                + ", observed := "
                + ("true" if obligation.holds else "false")
                + " }"
            )
        obligations_literal = "[\n" + ",\n".join(obligation_lines) + "\n]"

        def option_int(value: int | None) -> str:
            return "none" if value is None else f"some {value}"

        def option_bool(value: bool | None) -> str:
            return "none" if value is None else ("some true" if value else "some false")

        return f'''/-
  Auto-generated SCRO evidence record.
  This module records numerical observations; it does not prove the physical claims.
  Digest: {self.digest}
-/

structure EvidenceObligation where
  name : String
  statement : String
  observed : Bool
deriving Repr

structure EvidenceCertificate where
  experimentId : String
  digest : String
  chiPhysicalFx : Option Int
  chiBackendFx : Option Int
  efeRelativeErrorFx : Option Int
  buresDistanceFx : Option Int
  psdVerified : Option Bool
  throatFocusingObstruction : Bool
  certified : Bool
  obligations : List EvidenceObligation
deriving Repr

def {ident} : EvidenceCertificate := {{
  experimentId := {_lean_string(self.experiment_id)}
  digest := {_lean_string(self.digest)}
  chiPhysicalFx := {option_int(self.chi_physical_fx)}
  chiBackendFx := {option_int(self.chi_backend_fx)}
  efeRelativeErrorFx := {option_int(self.efe_relative_error_fx)}
  buresDistanceFx := {option_int(self.bures_distance_fx)}
  psdVerified := {option_bool(self.psd_verified)}
  throatFocusingObstruction := {str(self.throat_focusing_obstruction).lower()}
  certified := {str(self.certified).lower()}
  obligations := {obligations_literal}
}}
'''


# ======================================================================================
# 7. Unified analysis object
# ======================================================================================

@dataclass(frozen=True, slots=True)
class HsoUnifiedAnalysis:
    experiment_id: str
    topological_censorship: TopologicalCensorshipReport
    backend_trajectory: BackendLatentTrajectory
    spectral_verdict: SpectralVerdict
    numerical_rank: int
    von_neumann_entropy_nats: float | None
    relative_variance_energy: float
    coupling_verdict: CouplingVerdict
    overall_collapse_verdict: str
    certified: bool
    efe_relative_residual: float | None = None
    psd_verified: bool | None = None
    schema_version: str = SCHEMA_VERSION
    proof_obligations: tuple[LeanProofObligation, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.experiment_id.strip():
            raise ValueError("experiment_id must be non-empty")
        if self.numerical_rank < 0:
            raise ValueError("numerical_rank must be non-negative")
        if self.von_neumann_entropy_nats is not None:
            _nonnegative_float(self.von_neumann_entropy_nats, "von_neumann_entropy_nats")
        variance = _nonnegative_float(self.relative_variance_energy, "relative_variance_energy")
        if self.efe_relative_residual is not None:
            _nonnegative_float(self.efe_relative_residual, "efe_relative_residual")
        if not self.schema_version:
            raise ValueError("schema_version must be non-empty")
        object.__setattr__(self, "relative_variance_energy", variance)

    @property
    def throat_collapse_mandated(self) -> bool:
        """Compatibility property; this means local focusing obstruction only."""
        return (
            self.topological_censorship.status
            == GeometricCollapseStatus.LOCAL_FOCUSING_OBSTRUCTION
        )

    @property
    def operator_latent_unresponsive(self) -> bool:
        return self.backend_trajectory.unresponsive

    def _digest_payload(self) -> dict[str, object]:
        trajectory = self.backend_trajectory
        geometry = self.topological_censorship
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "overall_collapse_verdict": self.overall_collapse_verdict,
            "certified": self.certified,
            "efe_relative_residual": self.efe_relative_residual,
            "psd_verified": self.psd_verified,
            "geometry": {
                "nec_satisfied": geometry.nec_satisfied,
                "min_null_energy_density": geometry.min_null_energy_density,
                "flaring_condition_satisfied": geometry.flaring_condition_satisfied,
                "raychaudhuri_focusing_mandated": geometry.raychaudhuri_focusing_mandated,
                "status": geometry.status.value,
                "efe_max_abs_residual": geometry.efe_max_abs_residual,
                "assumptions_checked": geometry.assumptions_checked,
                "mechanism": geometry.mechanism,
                "mathematical_statement": geometry.mathematical_statement,
            },
            "trajectory": {
                "alphas": trajectory.alphas,
                "backend_distances": trajectory.backend_distances,
                "python_bures_proxies": trajectory.python_bures_proxies,
                "physical_responses": trajectory.physical_responses,
                "tokens": [token.value for token in trajectory.tokens],
                "chi_backend": trajectory.chi_backend,
                "chi_physical": trajectory.chi_physical,
                "chi_python_hso": trajectory.chi_python_hso,
                "shape_max_deviation": trajectory.shape_max_deviation,
                "status": trajectory.status.value,
                "unresponsive": trajectory.unresponsive,
                "diagnostic_reason": trajectory.diagnostic_reason,
            },
            "spectral": {
                "verdict": self.spectral_verdict.value,
                "numerical_rank": self.numerical_rank,
                "entropy_nats": self.von_neumann_entropy_nats,
                "relative_variance_energy": self.relative_variance_energy,
            },
            "coupling_verdict": self.coupling_verdict.value,
            "proof_obligations": [
                {"name": ob.name, "statement": ob.statement, "holds": ob.holds}
                for ob in self.proof_obligations
            ],
        }

    def compute_digest(self) -> str:
        return _canonical_digest(self._digest_payload())

    def export_lean_fixed_point(self) -> LeanFixedPointCertificate:
        trajectory = self.backend_trajectory
        last_backend_distance = (
            trajectory.backend_distances[-1] if trajectory.backend_distances else None
        )
        return LeanFixedPointCertificate(
            experiment_id=self.experiment_id,
            digest=self.compute_digest(),
            chi_physical_fx=_to_fx(trajectory.chi_physical),
            chi_backend_fx=_to_fx(trajectory.chi_backend),
            efe_relative_error_fx=_to_fx(self.efe_relative_residual),
            bures_distance_fx=_to_fx(last_backend_distance),
            psd_verified=self.psd_verified,
            throat_focusing_obstruction=self.throat_collapse_mandated,
            certified=self.certified,
            obligations=self.proof_obligations,
        )

    def to_json_dict(self) -> dict[str, object]:
        """Return a JSON-safe, complete public representation."""
        geometry = self.topological_censorship
        trajectory = self.backend_trajectory
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "content_digest": self.compute_digest(),
            "overall_collapse_verdict": self.overall_collapse_verdict,
            "spacetime_geometry": {
                "nec_satisfied": geometry.nec_satisfied,
                "topological_censorship_status": geometry.status.value,
                "local_focusing_obstruction": self.throat_collapse_mandated,
                "flaring_condition_satisfied": geometry.flaring_condition_satisfied,
                "null_energy_density_min": geometry.min_null_energy_density,
                "efe_max_abs_residual": geometry.efe_max_abs_residual,
                "assumptions_checked": list(geometry.assumptions_checked),
                "mechanism": geometry.mechanism,
                "mathematical_statement": geometry.mathematical_statement,
            },
            "abstract_scro_latent_workspace": {
                "backend_status": trajectory.status.value,
                "unresponsive": trajectory.unresponsive,
                "authoritative_chi_backend": trajectory.chi_backend,
                "chi_python_hso": trajectory.chi_python_hso,
                "shape_max_deviation": trajectory.shape_max_deviation,
                "alphas": list(trajectory.alphas),
                "tokens": [str(token) for token in trajectory.tokens],
                "measured_distances": list(trajectory.backend_distances),
                "latent_units": LATENT_DISTANCE_UNITS,
                "diagnostic_reason": trajectory.diagnostic_reason,
            },
            "spectral_representation_proxy": {
                "spectral_verdict": self.spectral_verdict.value,
                "numerical_rank": self.numerical_rank,
                "von_neumann_entropy_nats": self.von_neumann_entropy_nats,
                "relative_variance_energy": self.relative_variance_energy,
                "psd_verified": self.psd_verified,
            },
            "coupling": {
                "coupling_verdict": self.coupling_verdict.value,
                "chi_physical": trajectory.chi_physical,
                "physical_units": PHYSICAL_NORM_UNITS,
                "efe_relative_residual": self.efe_relative_residual,
            },
            "verification": {
                "certified": self.certified,
                "proof_obligations": [
                    {"name": ob.name, "statement": ob.statement, "observed": ob.holds}
                    for ob in self.proof_obligations
                ],
                "lean_export_semantics": "evidence_record_not_physical_proof",
            },
        }


# ======================================================================================
# 8. AbstractSCRO transport boundary
# ======================================================================================

class ScroFlatTransport(Protocol):
    def scro_flat_call(
        self,
        payload: Mapping[str, object] | None = None,
        **kwargs: object,
    ) -> Mapping[str, object]:
        ...


class HsoEngine(Protocol):
    def compare_latent_states(
        self, token_a: str, token_b: str
    ) -> Mapping[str, object]:
        ...


class HsoWorkspaceClient:
    """Validated adapter around either a live engine or the flat SCRO transport."""

    def __init__(
        self,
        engine: HsoEngine | None = None,
        transport: ScroFlatTransport | None = None,
        engine_id: str = "default_hso_engine",
    ) -> None:
        if engine is None and transport is None:
            raise ValueError("Provide either a live HSO engine or a flat transport")
        if not engine_id.strip():
            raise ValueError("engine_id must be non-empty")
        self._engine = engine
        self._transport = transport
        self._engine_id = engine_id

    def extract_snapshot(self, record: object) -> HsoStateSnapshot:
        """Extract and validate a snapshot-like object.

        A missing token is an error. No synthetic token is generated.
        """
        raw_token = getattr(record, "latent_operator_token", None)
        if not isinstance(raw_token, str) or not raw_token:
            raise ValueError("Snapshot record has no valid latent_operator_token")
        token = HsoToken(raw_token)

        raw_norm = getattr(record, "latent_hs_norm", 1.0)
        hs_norm = _nonnegative_float(raw_norm, "latent_hs_norm")

        raw_metadata = getattr(record, "metadata", {})
        metadata: dict[str, object]
        if isinstance(raw_metadata, Mapping):
            metadata = {str(key): value for key, value in raw_metadata.items()}
        else:
            metadata = {}

        raw_entropy = getattr(record, "latent_entropy_nats", None)
        if raw_entropy is None:
            raw_entropy = metadata.get("latent_entropy_nats")

        entropy: float | None = None
        entropy_is_artifact = raw_entropy is None
        if raw_entropy is not None:
            entropy = _nonnegative_float(raw_entropy, "latent_entropy_nats")

        return HsoStateSnapshot(
            token=token,
            latent_hs_norm=hs_norm,
            latent_entropy_nats=entropy,
            entropy_is_default_artifact=entropy_is_artifact,
            metadata=metadata,
        )

    @staticmethod
    def _parse_comparison(
        token_a: HsoToken,
        token_b: HsoToken,
        response: Mapping[str, object],
        method: str,
    ) -> HsoComparison:
        raw_distance = _required_mapping_value(response, "bures_distance")
        raw_fidelity = _required_mapping_value(response, "uhlmann_fidelity")
        distance = _nonnegative_float(raw_distance, "backend bures_distance")
        fidelity = _finite_float(raw_fidelity, "backend uhlmann_fidelity")
        return HsoComparison(
            token_a=token_a,
            token_b=token_b,
            bures_distance=distance,
            uhlmann_fidelity=fidelity,
            method=method,
            is_identity=False,
        )

    def compare_states(self, token_a: HsoToken, token_b: HsoToken) -> HsoComparison:
        """Compare two backend tokens.

        Identical token identifiers use an explicit identity shortcut, relying on the
        backend contract that a token immutably identifies one registered state.
        """
        if token_a == token_b:
            return HsoComparison(
                token_a=token_a,
                token_b=token_b,
                bures_distance=0.0,
                uhlmann_fidelity=1.0,
                method="token_identity_shortcut",
                is_identity=True,
            )

        if self._engine is not None:
            response = self._engine.compare_latent_states(str(token_a), str(token_b))
            return self._parse_comparison(
                token_a, token_b, response, "engine.compare_latent_states"
            )

        if self._transport is not None:
            payload: dict[str, object] = {
                "op": "compare_latent_states",
                "token_a": str(token_a),
                "token_b": str(token_b),
                "engine_id": self._engine_id,
            }
            response = self._transport.scro_flat_call(payload)
            return self._parse_comparison(
                token_a, token_b, response, "flat:compare_latent_states"
            )

        # Constructor prevents this, but retain a defensive runtime guard.
        raise RuntimeError("No HSO comparison backend is configured.")


# ======================================================================================
# 9. Public exports
# ======================================================================================

__all__ = [
    "BackendLatentStatus",
    "BackendLatentTrajectory",
    "CouplingVerdict",
    "GeometricCollapseStatus",
    "HsoComparison",
    "HsoEngine",
    "HsoStateSnapshot",
    "HsoToken",
    "HsoUnifiedAnalysis",
    "HsoWorkspaceClient",
    "LeanFixedPointCertificate",
    "LeanProofObligation",
    "LatentSweepPoint",
    "ScroFlatTransport",
    "SpectralVerdict",
    "TopologicalCensorshipReport",
]
