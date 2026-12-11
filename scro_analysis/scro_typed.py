#!/usr/bin/env python3
"""
Strictly typed client for the flat SCRO interface (``scro_interface.scro_flat_call``)
plus the utilities shared by the corpus analyzers.

Every SCRO evaluation made by the analyzers goes through the *flat* request/response
dictionary transport.  This module is the only place where that untyped transport is
touched: requests are built from typed arguments, responses are decoded and validated
into frozen dataclasses, and nothing downstream of here sees ``Any``.

Design notes
------------
* Engine lifecycle uses the interface's own ``create_engine`` / ``destroy_engine`` ops
  and its process-wide ``engine_id`` pool.
* Operator evaluations (OP_05/07/09/11/19) go through ``SCROHarness.call``, the
  harness's flat transport, so the ``RequirementLedger`` keeps recording coverage.
* Differential tools (``compute_spatial_derivative`` ...) are not operator residuals;
  they are dispatched directly and recorded with status ``DERIVED``, matching what
  ``SCROHarness.d1/d2`` wrote to the ledger.
* Optional third-party packages (pyarrow, huggingface_hub, yaml) are imported lazily
  through ``importlib`` and described by ``Protocol`` classes, so ``mypy --strict`` is
  clean whether or not their stubs are installed.
"""
from __future__ import annotations

import dataclasses
import importlib
import itertools
import math
import os
import resource
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Literal, NotRequired, Protocol, TypeAlias, TypedDict

import json

import numpy as np
from numpy.typing import NDArray

# ==================================================================================================
# 1. Core type aliases
# ==================================================================================================

F64Array: TypeAlias = NDArray[np.float64]

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]

Scheme: TypeAlias = Literal["StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO"]
Boundary: TypeAlias = Literal["periodic", "one_sided"]
Method: TypeAlias = Literal["direct", "chain_rule"]
CoordMode: TypeAlias = Literal["cartesian", "cylindrical_rz"]
Op19Sector: TypeAlias = Literal["ADM_31", "MAXWELL", "SPIN2", "Z4"]
Spacing: TypeAlias = float | Sequence[float]
Verdict: TypeAlias = Literal["PASS", "FAIL", "NOT_EVALUATED"]

OP19_SECTORS: tuple[Op19Sector, ...] = ("ADM_31", "MAXWELL", "SPIN2", "Z4")


class ScroTransportError(RuntimeError):
    """The flat transport returned something this client cannot decode."""


class ScroLicenceError(RuntimeError):
    """The SCRO evaluation licence has expired."""


# ==================================================================================================
# 2. JSON helpers and decoding of untyped values
# ==================================================================================================

def jsonable(obj: object) -> JsonValue:
    """Convert numpy / dataclass / mapping content into strict JSON (non-finite floats -> null)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return jsonable(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.ravel().tolist()]
    if obj is None or isinstance(obj, str):
        return obj
    item = getattr(obj, "item", None)
    if callable(item):
        return jsonable(item())
    return str(obj)


def jsonable_object(obj: object) -> JsonObject:
    value = jsonable(obj)
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object, got {type(obj).__name__}")
    return value


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(jsonable(payload), fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def dumps_line(payload: object) -> str:
    """One strict-JSON line for JSONL checkpoints."""
    return json.dumps(jsonable(payload), allow_nan=False)


def peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = raw if sys.platform == "darwin" else raw * 1024
    return round(rss_bytes / (1024.0 * 1024.0), 2)


def as_float(value: object) -> float | None:
    """Decode a JSON/flat number; ``None`` for null, bool, or non-numeric input."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return None


def as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return None


def as_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def as_mapping(value: object) -> Mapping[str, object]:
    """Decode a mapping, or an empty one for anything else (including ``None``)."""
    if isinstance(value, Mapping):
        return {str(k): v for k, v in value.items()}
    return {}


def _require_float(res: Mapping[str, object], key: str, *, where: str) -> float:
    v = as_float(res.get(key))
    if v is None:
        raise ScroTransportError(f"{where}: field {key!r} missing or non-numeric: {res.get(key)!r}")
    return v


def _require_str(res: Mapping[str, object], key: str, *, where: str) -> str:
    v = as_str(res.get(key))
    if v is None:
        raise ScroTransportError(f"{where}: field {key!r} missing or not a string: {res.get(key)!r}")
    return v


# ==================================================================================================
# 3. Streaming statistics
# ==================================================================================================

class StatSummary(TypedDict):
    count: int
    total: NotRequired[float]
    mean: NotRequired[float]
    std: NotRequired[float]
    min: NotRequired[float]
    median: NotRequired[float]
    p95: NotRequired[float]
    max: NotRequired[float]
    percentiles_exact: NotRequired[bool]


class TimingSummary(TypedDict):
    count: int
    total_s: float
    mean_ms: float
    median_ms: float
    p95_ms: float
    max_ms: float
    percentiles_exact: bool


class StreamingStat:
    """O(1)-memory Welford running stats + bounded reservoir for percentiles."""

    def __init__(self, reservoir_size: int = 4096, seed: int = 2026) -> None:
        self.count: int = 0
        self.total: float = 0.0
        self.mean: float = 0.0
        self.m2: float = 0.0
        self.min_val: float = math.inf
        self.max_val: float = -math.inf
        self._cap: int = reservoir_size
        self._res: list[float] = []
        self._rng = np.random.default_rng(seed)

    def add(self, value: float) -> None:
        v = float(value)
        if not math.isfinite(v):
            return
        self.count += 1
        self.total += v
        if v < self.min_val:
            self.min_val = v
        if v > self.max_val:
            self.max_val = v
        delta = v - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (v - self.mean)

        if len(self._res) < self._cap:
            self._res.append(v)
        else:
            j = int(self._rng.integers(0, self.count))
            if j < self._cap:
                self._res[j] = v

    def to_dict(self, scale: float = 1.0) -> StatSummary:
        if self.count == 0:
            return {"count": 0}
        arr = np.asarray(self._res, dtype=np.float64) * scale
        std = math.sqrt(self.m2 / (self.count - 1)) if self.count > 1 else 0.0
        return {
            "count": self.count,
            "total": self.total * scale,
            "mean": self.mean * scale,
            "std": std * scale,
            "min": self.min_val * scale,
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": self.max_val * scale,
            "percentiles_exact": self.count <= self._cap,
        }


class TimingAccumulator:
    def __init__(self, reservoir_size: int = 4096) -> None:
        self._cap: int = reservoir_size
        self._stats: dict[str, StreamingStat] = {}

    def record(self, key: str, elapsed_s: float) -> None:
        st = self._stats.get(key)
        if st is None:
            st = StreamingStat(reservoir_size=self._cap)
            self._stats[key] = st
        st.add(elapsed_s)

    def summary(self) -> dict[str, TimingSummary]:
        out: dict[str, TimingSummary] = {}
        for k, st in sorted(self._stats.items()):
            d = st.to_dict(scale=1000.0)
            if d["count"] == 0:
                continue
            out[k] = {
                "count": d["count"],
                "total_s": round(d.get("total", 0.0) / 1000.0, 6),
                "mean_ms": round(d.get("mean", 0.0), 4),
                "median_ms": round(d.get("median", 0.0), 4),
                "p95_ms": round(d.get("p95", 0.0), 4),
                "max_ms": round(d.get("max", 0.0), 4),
                "percentiles_exact": bool(d.get("percentiles_exact", False)),
            }
        return out


# ==================================================================================================
# 4. OP_11 gate classification (shared by both analyzers)
# ==================================================================================================

@dataclass(frozen=True)
class GateEvaluation:
    verdict: Verdict
    gates: JsonObject
    failed: JsonObject
    missing: list[str]

    @property
    def ok(self) -> bool:
        return self.verdict == "PASS"


def evaluate_gates(
    metadata: Mapping[str, object], expected: frozenset[str] = frozenset()
) -> GateEvaluation:
    """Fail-closed classification of the ``gates`` entry of an OP_11 record.

    Only the literal ``True`` passes a gate.  Any gate in ``expected`` that is absent is
    a failure, so a silently dropped gate cannot turn a FAIL into a PASS.
    """
    gates = as_mapping(metadata.get("gates"))
    missing = sorted(expected - set(gates))
    failed = {name: val for name, val in gates.items() if val is not True}
    verdict: Verdict
    if not gates:
        verdict = "NOT_EVALUATED"
    elif missing or failed:
        verdict = "FAIL"
    else:
        verdict = "PASS"
    return GateEvaluation(
        verdict=verdict,
        gates=jsonable_object(gates),
        failed=jsonable_object(failed),
        missing=missing,
    )


# ==================================================================================================
# 5. Decoded response records
# ==================================================================================================

_ENVELOPE_KEYS: frozenset[str] = frozenset({"ok", "op", "scheme", "engine_id"})


@dataclass(frozen=True)
class EngineHandle:
    """Opaque reference to a pooled engine (the interface's ``engine_id``)."""

    engine_id: str
    scheme: Scheme
    dx: float
    target_dim: int


@dataclass(frozen=True)
class ResidualRecord:
    """Decoded ``SCROResidualRecord`` (the fields the analyzers consume)."""

    operator_id: str
    sector: str
    status: str
    mean_abs_residual: float
    rms_residual: float
    max_abs_residual: float
    latent_operator_token: str
    metadata: Mapping[str, object]

    @classmethod
    def from_flat(cls, res: Mapping[str, object]) -> ResidualRecord:
        where = f"record {res.get('op')!r}"
        return cls(
            operator_id=_require_str(res, "operator_id", where=where),
            sector=as_str(res.get("sector")) or "",
            status=_require_str(res, "status", where=where),
            mean_abs_residual=_require_float(res, "mean_abs_residual", where=where),
            rms_residual=_require_float(res, "rms_residual", where=where),
            max_abs_residual=_require_float(res, "max_abs_residual", where=where),
            latent_operator_token=as_str(res.get("latent_operator_token")) or "",
            metadata=as_mapping(res.get("metadata")),
        )

    def residuals(self) -> dict[str, float]:
        return {
            "mean_abs_residual": self.mean_abs_residual,
            "rms_residual": self.rms_residual,
            "max_abs_residual": self.max_abs_residual,
        }


@dataclass(frozen=True)
class Op19Record:
    """Decoded OP_19 sector summary."""

    operator_id: str
    sector: str
    status: str
    max_abs_residual: float
    residuals: Mapping[str, float]
    metadata: Mapping[str, object]

    @classmethod
    def from_flat(cls, res: Mapping[str, object]) -> Op19Record:
        where = "OP_19 record"
        residuals: dict[str, float] = {}
        for k, v in as_mapping(res.get("residuals")).items():
            fv = as_float(v)
            if fv is None:
                raise ScroTransportError(f"{where}: residuals[{k!r}] is not numeric: {v!r}")
            residuals[k] = fv
        return cls(
            operator_id=_require_str(res, "operator_id", where=where),
            sector=_require_str(res, "sector", where=where),
            status=_require_str(res, "status", where=where),
            max_abs_residual=_require_float(res, "max_abs_residual", where=where),
            residuals=residuals,
            metadata=as_mapping(res.get("metadata")),
        )


@dataclass(frozen=True)
class SelfCheckReport:
    warnings_count: int
    max_trace_error: float
    raw: JsonObject

    @classmethod
    def from_flat(cls, res: Mapping[str, object]) -> SelfCheckReport:
        raw = jsonable_object({k: v for k, v in res.items() if k not in _ENVELOPE_KEYS})
        # Defaults are fail-closed: a report without these fields cannot pass the pre-flight.
        warnings = as_int(res.get("warnings_count"))
        trace = as_float(res.get("max_trace_error"))
        return cls(
            warnings_count=0 if warnings is None else warnings,
            max_trace_error=1.0 if trace is None else trace,
            raw=raw,
        )


@dataclass(frozen=True)
class LatentComparison:
    bures_distance: float
    uhlmann_fidelity: float


# ==================================================================================================
# 6. Protocols describing the untyped transport
# ==================================================================================================

class FlatModule(Protocol):
    def scro_flat_call(
        self, payload: Mapping[str, object] | None = None, **kwargs: object
    ) -> Mapping[str, object]: ...


class LedgerLike(Protocol):
    def record(self, req: object, /) -> None: ...
    def summary(self) -> Mapping[str, object]: ...
    def to_json(self, path: str) -> str: ...


class HarnessLike(Protocol):
    @property
    def flat(self) -> FlatModule: ...
    @property
    def ledger(self) -> LedgerLike: ...
    def call(self, op: str, /, **kwargs: object) -> Mapping[str, object]: ...
    def close(self) -> None: ...


class RequirementFactory(Protocol):
    def __call__(
        self,
        *,
        op_id: str,
        raw_op_id: str,
        scheme: str,
        boundary: str,
        grid_shape: tuple[int, ...],
        hso_dim: int | None,
        status: str,
        finite_ok: bool,
        transport: str,
    ) -> object: ...


# ==================================================================================================
# 7. The typed client
# ==================================================================================================

_OP05 = "swi_op_05_adm_kinematic_evolution"
_OP07 = "swi_op_07_stress_energy_conservation"
_OP09 = "swi_op_09_matter_euler_lagrange"
_OP11 = "swi_op_11_curvature_4d_residual"
_OP19 = "swi_op_19_unified_system"

_pool_counter = itertools.count()


class ScroClient:
    """Typed facade over ``scro_flat_call``; owns its engines and the requirement ledger."""

    def __init__(
        self,
        harness: HarnessLike,
        *,
        harness_path: str,
        requirement: RequirementFactory,
        scheme_labels: Mapping[str, str],
    ) -> None:
        self._harness = harness
        self._harness_path = harness_path
        self._requirement = requirement
        # class name -> ledger label (e.g. "StandardGridSCRO" -> "FD4")
        self._label_of: dict[str, str] = {cls: label for label, cls in scheme_labels.items()}
        self._engines: dict[tuple[Scheme, float, int], EngineHandle] = {}
        self._tag = f"{os.getpid()}-{next(_pool_counter)}"
        self._closed = False

    # -- construction / lifecycle -------------------------------------------------------------

    @classmethod
    def open(cls, repo_root: Path, *, default_dx: float, target_dim: int = 9) -> ScroClient:
        """Import ``scro_harness`` from ``repo_root`` and bind a flat-transport client to it."""
        root = str(repo_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        mod: ModuleType = importlib.import_module("scro_harness")
        harness: HarnessLike = mod.SCROHarness(
            default_scheme="StandardGridSCRO", dx=default_dx, target_dim=target_dim, transport="flat"
        )
        return cls(
            harness,
            harness_path=str(mod.__file__),
            requirement=mod.Requirement,
            scheme_labels=dict(mod.SCHEME_LABEL),
        )

    def __enter__(self) -> ScroClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for handle in self._engines.values():
            try:
                self._flat({"op": "destroy_engine", "engine_id": handle.engine_id})
            except Exception:  # noqa: BLE001 - best-effort release, mirrors SCROHarness.close
                pass
        self._engines.clear()
        self._harness.close()

    # -- raw transport ------------------------------------------------------------------------

    def _flat(self, payload: Mapping[str, object]) -> Mapping[str, object]:
        req: dict[str, object] = {"harness_path": self._harness_path}
        req.update(payload)
        res = self._harness.flat.scro_flat_call(req)
        if res.get("ok") is not True:
            raise ScroTransportError(f"flat call {payload.get('op')!r} returned ok={res.get('ok')!r}")
        return res

    def _call(self, op: str, **kwargs: object) -> Mapping[str, object]:
        """Ledgered operator evaluation through the harness's flat transport."""
        return self._harness.call(op, **kwargs)

    def _label(self, class_name: str) -> str:
        return self._label_of.get(class_name, class_name)

    # -- licence ------------------------------------------------------------------------------

    def licence_message_if_expired(self) -> str | None:
        res = self._flat({"op": "licence_is_expired"})
        if res.get("expired") is True:
            return as_str(res.get("expired_message")) or "SCRO licence expired"
        return None

    def ensure_licence_valid(self) -> None:
        message = self.licence_message_if_expired()
        if message is not None:
            raise ScroLicenceError(message)

    # -- engines ------------------------------------------------------------------------------

    def engine(self, scheme: Scheme, dx: float, target_dim: int = 9) -> EngineHandle:
        """Create (or reuse) a pooled engine; identical arguments return the same handle."""
        key = (scheme, float(dx), int(target_dim))
        cached = self._engines.get(key)
        if cached is not None:
            return cached
        engine_id = f"analyzer-{self._tag}-{len(self._engines)}-{scheme}"
        res = self._flat({
            "op": "create_engine",
            "engine_id": engine_id,
            "scheme": scheme,
            "engine_dx": float(dx),
            "target_dim": int(target_dim),
        })
        got = as_str(res.get("scheme"))
        if got != scheme:
            raise ScroTransportError(f"create_engine built {got!r}, requested {scheme!r}")
        handle = EngineHandle(engine_id=engine_id, scheme=scheme, dx=float(dx), target_dim=int(target_dim))
        self._engines[key] = handle
        return handle

    def self_check(self, engine: EngineHandle, *, verbose: bool = False) -> SelfCheckReport:
        res = self._flat({"op": "run_self_check", "engine_id": engine.engine_id, "verbose": verbose})
        return SelfCheckReport.from_flat(res)

    def compare_latent(
        self, engine: EngineHandle, token_a: str, token_b: str
    ) -> LatentComparison | None:
        """Bures distance / Uhlmann fidelity, or ``None`` when the library omits either."""
        res = self._flat({
            "op": "compare_latent_states",
            "engine_id": engine.engine_id,
            "token_a": token_a,
            "token_b": token_b,
        })
        bures = as_float(res.get("bures_distance"))
        fid = as_float(res.get("uhlmann_fidelity"))
        if bures is None or fid is None:
            return None
        return LatentComparison(bures_distance=bures, uhlmann_fidelity=fid)

    # -- differential tools -------------------------------------------------------------------

    def _derivative(
        self, op: str, engine: EngineHandle, f: F64Array, axis: int, dx: float
    ) -> F64Array:
        res = self._flat({
            "op": op,
            "engine_id": engine.engine_id,
            "f": f,
            "axis": int(axis),
            "dx": float(dx),
        })
        out = np.asarray(res.get("array"), dtype=np.float64)
        if out.ndim == 0:
            raise ScroTransportError(f"{op}: response carries no array")
        self._harness.ledger.record(self._requirement(
            op_id=op,
            raw_op_id=op,
            scheme=self._label(engine.scheme),
            boundary="-",
            grid_shape=tuple(int(n) for n in f.shape),
            hso_dim=None,
            status="DERIVED",
            finite_ok=bool(np.all(np.isfinite(out))),
            transport="flat",
        ))
        return out

    def d1(self, engine: EngineHandle, f: F64Array, *, axis: int, dx: float) -> F64Array:
        return self._derivative("compute_spatial_derivative", engine, f, axis, dx)

    def d2(self, engine: EngineHandle, f: F64Array, *, axis: int, dx: float) -> F64Array:
        return self._derivative("compute_second_derivative", engine, f, axis, dx)

    # -- operators ----------------------------------------------------------------------------

    def op05(
        self,
        engine: EngineHandle,
        *,
        dt_gamma_ij: F64Array,
        lie_beta_gamma_ij: F64Array,
        alpha: F64Array,
        K_ij: F64Array,
    ) -> ResidualRecord:
        res = self._call(
            _OP05, engine_id=engine.engine_id, dt_gamma_ij=dt_gamma_ij,
            lie_beta_gamma_ij=lie_beta_gamma_ij, alpha=alpha, K_ij=K_ij,
        )
        return ResidualRecord.from_flat(res)

    def op07(self, engine: EngineHandle, *, cov_div_T_nu: F64Array) -> ResidualRecord:
        return ResidualRecord.from_flat(
            self._call(_OP07, engine_id=engine.engine_id, cov_div_T_nu=cov_div_T_nu)
        )

    def op09(
        self, engine: EngineHandle, *, box_phi: F64Array, V_prime_phi: F64Array
    ) -> ResidualRecord:
        return ResidualRecord.from_flat(
            self._call(_OP09, engine_id=engine.engine_id, box_phi=box_phi, V_prime_phi=V_prime_phi)
        )

    def op11(
        self,
        engine: EngineHandle,
        *,
        g_munu: F64Array,
        dx: Spacing,
        boundary: Boundary,
        method: Method = "direct",
        T_munu: F64Array | None = None,
        dt_g: F64Array | None = None,
        dtt_g: F64Array | None = None,
    ) -> ResidualRecord:
        res = self._call(
            _OP11, engine_id=engine.engine_id, g_munu=g_munu, T_munu=T_munu,
            dt_g=dt_g, dtt_g=dtt_g, dx=dx, boundary=boundary, method=method,
        )
        return ResidualRecord.from_flat(res)

    def op19(
        self,
        engine: EngineHandle,
        *,
        sector: Op19Sector,
        gamma_ij: F64Array,
        K_ij: F64Array,
        coord_mode: CoordMode,
        boundary: Boundary,
        dx: float,
    ) -> Op19Record:
        res = self._call(
            _OP19, engine_id=engine.engine_id, sectors=sector, gamma_ij=gamma_ij, K_ij=K_ij,
            scheme=engine.scheme, coord_mode=coord_mode, boundary=boundary, dx=float(dx),
        )
        sectors = res.get("sectors")
        if isinstance(sectors, list) and sectors:  # list-shaped reply for multi-sector requests
            first = sectors[0]
            if not isinstance(first, Mapping):
                raise ScroTransportError(f"OP_19: malformed sector list entry {first!r}")
            return Op19Record.from_flat(as_mapping(first))
        return Op19Record.from_flat(res)

    # -- ledger -------------------------------------------------------------------------------

    def requirements_summary(self) -> JsonObject:
        return jsonable_object(self._harness.ledger.summary())

    def write_requirements(self, path: Path) -> None:
        self._harness.ledger.to_json(str(path))


# ==================================================================================================
# 8. Lazy adapters for optional third-party packages
# ==================================================================================================

class HubApi(Protocol):
    def list_repo_tree(
        self, *, repo_id: str, repo_type: str, recursive: bool
    ) -> Iterable[object]: ...

    def get_paths_info(
        self, *, repo_id: str, repo_type: str, paths: list[str]
    ) -> Iterable[object]: ...


class Closable(Protocol):
    def close(self) -> None: ...


def hub_api() -> HubApi:
    api: HubApi = importlib.import_module("huggingface_hub").HfApi()
    return api


def hub_download(repo_id: str, filename: str, *, local_files_only: bool = False) -> str:
    """Download (or resolve from cache) one dataset file; returns the local path."""
    mod = importlib.import_module("huggingface_hub")
    return str(mod.hf_hub_download(
        repo_id=repo_id, repo_type="dataset", filename=filename, local_files_only=local_files_only,
    ))


def repo_item_path_size(item: object) -> tuple[str, int | None]:
    """``(path, size)`` of a Hub tree entry; ``size`` is ``None`` when the Hub omits it."""
    path = getattr(item, "path", "")
    size = getattr(item, "size", None)
    return (path if isinstance(path, str) else ""), (size if isinstance(size, int) else None)


def now_utc_iso() -> str:
    import datetime as dt

    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
