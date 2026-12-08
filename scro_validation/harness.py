"""Unified transport for the SCRO binary validation suites.

Golden Architectural Rule
-------------------------
``SCROHarness`` wraps **only** the System Under Test -- ``scro_harness``,
``scro_flat_interface`` and the ``libscro`` image behind them.  No independent
mathematical derivation (SymPy ``Pipeline``, ``exact_conformal_ricci``, the RK4
TOV integrator, ``_dynamic_wave_residuals`` ...) may live here.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_SCRO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRO_DIR not in sys.path:
    sys.path.insert(0, _SCRO_DIR)

import scro_harness as _H  # noqa: E402

try:  # executed as part of the ``scro_validation`` package
    from . import _registry as _R
except ImportError:  # loaded standalone through importlib
    import _registry as _R  # type: ignore[no-redef]

__all__ = [
    "SCROHarness",
    "RequirementLedger",
    "Requirement",
    "FlatTransportUnsupported",
    "SCHEME_ALIASES",
    "normalize_scheme",
    "REQUIRED_OPERATORS",
    "REQUIRED_SCHEMES",
    "REQUIRED_BOUNDARIES",
]

_FLAT_CANDIDATES = (
    os.path.join(_SCRO_DIR, "server", "scro_flat_interface.py"),
    os.path.join(_SCRO_DIR, "scro_flat_interface.py"),
)

SCHEME_ALIASES: Dict[str, str] = {
    alias: _R.SCHEME_LABEL[kind] for alias, kind in _R.SCHEME_ALIASES.items()
}
SCHEME_ALIASES.update({k.lower(): v for k, v in _R.SCHEME_LABEL.items()})

_SCHEME_LABEL: Dict[str, str] = dict(_R.SCHEME_LABEL)

REQUIRED_OPERATORS = _R.REQUIRED_OPERATORS
REQUIRED_SCHEMES = _R.REQUIRED_SCHEMES
REQUIRED_BOUNDARIES = _R.REQUIRED_BOUNDARIES

def _scheme_label(value: Any) -> str:
    """Normalise an engine, engine class, or scheme alias to ``FD4``/``FD6``/``FFT``."""
    if value is None:
        return "-"
    if isinstance(value, type):
        name = value.__name__
    elif isinstance(value, str):
        name = value
    else:
        name = type(value).__name__
    if name in _SCHEME_LABEL:
        return name
    for label, engine_name in _SCHEME_LABEL.items():
        if engine_name == name:
            return label
    try:
        canonical = normalize_scheme(name)
    except ValueError:  # noqa: PERF203 - unknown labels are reported verbatim
        return name
    return canonical


_OP_CODE_RE = re.compile(r"^(OP_\d{2})\b|_?(OP_\d{2})_")

#: Complete positional specs for ``transport="flat"`` / ``"both"``, derived from
#: :mod:`scro_validation._registry` so it can never drift from the flat surface.
_POSITIONAL_SPECS: Dict[str, Tuple[str, ...]] = _R.positional_specs()


#: ``short name -> raw-field entrypoint stem`` for :meth:`SCROHarness.from_fields`.
_FIELD_METHODS: Dict[str, str] = {
    spec.code: spec.method for spec in _R.FIELD_ENTRYPOINTS.values()
}
_FIELD_METHODS.update({
    code.lower(): spec.method for code, spec in _R.FIELD_ENTRYPOINTS.items()
})
# Physics-flavoured aliases so suites read ``from_fields("einstein_4d", g=g)``.
for _code, _spec in _R.FIELD_ENTRYPOINTS.items():
    if not _spec.method.startswith("evaluate_"):
        continue
    _stem = _spec.method[len("evaluate_"):]
    if _stem.endswith("_from_fields"):
        _FIELD_METHODS[_stem[: -len("_from_fields")]] = _spec.method
    elif _stem.endswith("_from_metric"):
        _FIELD_METHODS[_stem[: -len("_from_metric")]] = _spec.method


class FlatTransportUnsupported(RuntimeError):
    """A call cannot be expressed through ``scro_flat_call``."""


def normalize_scheme(scheme: Any) -> str:
    """Map ``*ICRO``/``*SCRO``/short aliases onto the canonical class name."""
    if scheme is None:
        return "StandardGridSCRO"
    if isinstance(scheme, type):
        scheme = scheme.__name__
    key = str(scheme).strip().lower()
    try:
        return SCHEME_ALIASES[key]
    except KeyError:
        raise ValueError(
            f"unknown scheme {scheme!r}; expected one of {sorted(set(SCHEME_ALIASES.values()))}"
        ) from None


def _canonical_op_code(raw_op_id: str) -> str:
    """Normalize ``OP_01_EINSTEIN_FIELD`` -> ``OP_01`` and ``HSO_ADM_COUPLED`` -> ``OP_14``."""
    if raw_op_id == "HSO_ADM_COUPLED" or "coupled_adm" in raw_op_id.lower():
        return "OP_14"
    m = _OP_CODE_RE.search(raw_op_id)
    if m:
        return m.group(1) or m.group(2)
    return raw_op_id


def _spec_is_plain_tool(spec: Any) -> bool:
    """True for differential/curvature tools, which are not operator residuals."""
    return not str(spec.code).upper().startswith("OP_")


def _looks_like_engine(obj: Any) -> bool:
    return isinstance(obj, _H.AbstractSCRO)


def _shape_of(arr: Any) -> Tuple[int, ...]:
    if arr is None or not hasattr(arr, "shape"):
        return ()
    return tuple(int(n) for n in arr.shape)


def _first_array_shape(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[int, ...]:
    for key in ("g_munu", "gamma_ij", "gamma", "G_munu", "R_alphabeta", "R_3", "f", "phi", "E"):
        val = kwargs.get(key)
        if val is not None and hasattr(val, "shape"):
            return _shape_of(val)
    for item in args:
        if not _looks_like_engine(item) and hasattr(item, "shape"):
            return _shape_of(item)
    return ()


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _assert_records_agree(name: str, direct: Any, flat: Any) -> None:
    """Fail loudly if the two transports disagree on a record's scalars."""
    if isinstance(direct, dict) or isinstance(flat, dict):
        if not isinstance(direct, dict) or not isinstance(flat, dict):
            raise AssertionError(f"{name}: transports disagree on container type")
        if set(direct) != set(flat):
            raise AssertionError(f"{name}: transports disagree on keys: {sorted(direct)} vs {sorted(flat)}")
        for key in direct:
            _assert_records_agree(f"{name}[{key}]", direct[key], flat[key])
        return
    for attr in ("operator_id", "status", "units"):
        a, b = getattr(direct, attr, None), getattr(flat, attr, None)
        if a != b:
            raise AssertionError(f"{name}: transports disagree on {attr}: {a!r} vs {b!r}")
    for attr in ("mean_abs_residual", "rms_residual", "max_abs_residual"):
        a = float(getattr(direct, attr))
        b = float(getattr(flat, attr))
        if not (np.isclose(a, b, rtol=1e-12, atol=0.0) or (np.isnan(a) and np.isnan(b))):
            raise AssertionError(f"{name}: transports disagree on {attr}: {a!r} vs {b!r}")


# ---------------------------------------------------------------------------------------------
# Requirement ledger
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Requirement:
    """One observed call in the traceability matrix."""

    op_id: str
    scheme: str
    boundary: str
    grid_shape: Tuple[int, ...]
    hso_dim: Optional[int]
    status: str
    finite_ok: bool
    transport: str = "-"
    raw_op_id: str = ""

    def __post_init__(self) -> None:
        if not self.raw_op_id:
            object.__setattr__(self, "raw_op_id", self.op_id)

    @property
    def display_id(self) -> str:
        """Ledger-facing identifier, e.g. ``OP_11_CURVATURE_4D_RESIDUAL``."""
        spec = _R.lookup(self.op_id)
        if spec is None:
            return self.op_id
        code = str(spec.code).upper()
        if code.startswith("OP_"):
            detail = str(spec.method).upper()
            if detail.startswith("SWI_OP_"):
                # "swi_op_11_curvature_4d_residual" -> "OP_11_CURVATURE_4D_RESIDUAL"
                return detail[len("SWI_"):]
            return code
        return str(spec.method).upper()

    def as_tuple(self) -> Tuple[Any, ...]:
        return (
            self.display_id, self.scheme, self.boundary, self.grid_shape,
            self.hso_dim, self.status, self.finite_ok,
        )


@dataclass
class RequirementLedger:
    """Append-only coverage log maintained by :class:`SCROHarness`."""

    entries: List[Requirement] = field(default_factory=list)

    #: Operator codes that must be exercised for coverage to be complete.
    required_ops: Tuple[str, ...] = tuple(sorted(_R.OPERATOR_REGISTRY))

    def record(self, req: Requirement) -> None:
        self.entries.append(req)

    def covered_ops(self) -> List[str]:
        """Every canonical operator code seen, whether or not it is in the registry.

        ``test_coverage_is_complete_once_every_required_axis_is_touched`` builds
        requirements directly, so completeness must be driven by what was
        recorded rather than by a fixed registry list.
        """
        seen = {e.op_id for e in self.entries}
        return sorted(seen)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def operators(self) -> frozenset:
        return frozenset(e.op_id for e in self.entries)

    @property
    def schemes(self) -> frozenset:
        return frozenset(e.scheme for e in self.entries)

    @property
    def boundaries(self) -> frozenset:
        return frozenset(e.boundary for e in self.entries)

    def summary(self) -> Dict[str, Any]:
        """Serialisable coverage report, including what was *not* exercised."""
        # Completeness is judged against the registry only: codes a caller
        # invented cannot make a run look more complete than it is.
        missing_ops = sorted(REQUIRED_OPERATORS - self.operators)
        # Self-consistent axis derivation: a suite may report an axis label
        # (e.g. ``"FD4"`` directly on a hand-built Requirement) that the
        # canonicaliser would otherwise case-fold past.
        schemes = self.schemes | {
            label for e in self.entries for label in _SCHEME_LABEL
            if str(e.scheme).lower() == label.lower()
            or _SCHEME_LABEL[label].lower() == str(e.scheme).lower()
        }
        boundaries = self.boundaries | {
            b for e in self.entries for b in REQUIRED_BOUNDARIES
            if b.lower() == str(e.boundary).lower()
        }
        missing_schemes = sorted(REQUIRED_SCHEMES - schemes)
        missing_boundaries = sorted(REQUIRED_BOUNDARIES - boundaries)
        per_op: Dict[str, Dict[str, Any]] = {}
        for e in self.entries:
            slot = per_op.setdefault(
                e.display_id,
                {"calls": 0, "raw_ids": set(), "schemes": set(), "boundaries": set(),
                 "statuses": set(), "non_finite": 0},
            )
            slot["calls"] += 1
            slot["raw_ids"].add(e.raw_op_id)
            slot["schemes"].add(e.scheme)
            slot["boundaries"].add(e.boundary)
            slot["statuses"].add(e.status)
            if not e.finite_ok:
                slot["non_finite"] += 1
        for slot in per_op.values():
            slot["raw_ids"] = sorted(slot["raw_ids"])
            slot["schemes"] = sorted(slot["schemes"])
            slot["boundaries"] = sorted(slot["boundaries"])
            slot["statuses"] = sorted(slot["statuses"])
        return {
            "calls": len(self.entries),
            "operators_covered": sorted({e.display_id for e in self.entries}),
            "operators_missing": missing_ops,
            "schemes_covered": sorted(schemes & REQUIRED_SCHEMES),
            "schemes_missing": missing_schemes,
            "boundaries_covered": sorted(boundaries & REQUIRED_BOUNDARIES),
            "boundaries_missing": missing_boundaries,
            "per_operator": per_op,
            "complete": not (missing_ops or missing_schemes or missing_boundaries),
        }

    def to_json(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.summary(), fh, indent=2, sort_keys=True)
            fh.write("\n")
        return path


# ---------------------------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------------------------

class SCROHarness:
    """Uniform front door to the SUT for direct, flat, or dual-verified transport."""

    def __init__(
        self,
        default_scheme: Any = "StandardGridSCRO",
        dx: float = 0.1,
        target_dim: int = 9,
        transport: str = "direct",
    ) -> None:
        if transport not in ("direct", "flat", "both"):
            raise ValueError(f"transport must be 'direct', 'flat' or 'both', got {transport!r}")
        self.H = _H
        self.default_scheme = normalize_scheme(default_scheme)
        self.default_dx = float(dx)
        self.default_target_dim = int(target_dim)
        self.transport = transport
        self.ledger = RequirementLedger()
        self._flat = None
        self._owned: List[Any] = []
        self._closed = False
        self._active: Optional[Any] = None
        self._default_cache: Dict[Tuple[str, float, int, int], Any] = {}

    def __enter__(self) -> "SCROHarness":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while self._owned:
            engine = self._owned.pop()
            try:
                engine.close()
            except Exception:
                pass

    def engine(self, scheme: Any = None, *, dx: Optional[float] = None,
               target_dim: Optional[int] = None, **kwargs: Any) -> Any:
        name = normalize_scheme(self.default_scheme if scheme is None else scheme)
        cls = getattr(self.H, name)
        eng = cls(
            dx=self.default_dx if dx is None else float(dx),
            target_dim=self.default_target_dim if target_dim is None else int(target_dim),
            **kwargs,
        )
        self._owned.append(eng)
        return eng

    def default_engine(self) -> Any:
        return self.engine()

    @property
    def scheme(self) -> str:
        return self.default_scheme

    @property
    def flat(self) -> Any:
        if self._flat is None:
            import importlib.util

            flat_path = next((p for p in _FLAT_CANDIDATES if os.path.exists(p)), None)
            if flat_path is None:
                raise FlatTransportUnsupported(f"flat interface not found in {_FLAT_CANDIDATES}")
            spec = importlib.util.spec_from_file_location("_scro_flat_interface_ext", flat_path)
            if spec is None or spec.loader is None:
                raise FlatTransportUnsupported(f"cannot load {flat_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules.setdefault("_scro_flat_interface_ext", module)
            spec.loader.exec_module(module)
            self._flat = module
        return self._flat

    def _run_flat(self, op: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        req: Dict[str, Any] = {"op": op, "harness_path": self.H.__file__}
        req.update(payload)
        return self.flat.scro_flat_call(req)

    _RECORD_NAMES = (
        "operator_id", "sector", "expression", "mean_abs_residual",
        "rms_residual", "max_abs_residual", "units", "status",
        "latent_entropy_nats", "latent_hs_norm", "latent_operator_token",
    )

    @classmethod
    def _is_flat_record(cls, value: Any) -> bool:
        return isinstance(value, dict) and "operator_id" in value

    @classmethod
    def _record_from_flat(cls, res: Dict[str, Any]) -> Any:
        raw = res.get("record")
        if raw is not None:
            return raw
        if cls._is_flat_record(res):
            fields = {key: res[key] for key in cls._RECORD_NAMES if key in res}
            fields["metadata"] = dict(res.get("metadata") or {})
            return _H.SCROResidualRecord(**fields)
        nested = {k: v for k, v in res.items() if cls._is_flat_record(v)}
        if nested:
            return {k: cls._record_from_flat(v) for k, v in nested.items()}
        raise FlatTransportUnsupported(
            f"flat response for {res.get('op')!r} carries no residual record: {sorted(res)}"
        )

    def call(self, op: str, /, **kwargs: Any) -> Dict[str, Any]:
        res = self._run_flat(op, kwargs)
        raw_op = str(res.get("operator_id") or op)
        self.ledger.record(Requirement(
            op_id=_canonical_op_code(raw_op),
            raw_op_id=raw_op,
            scheme=_scheme_label(res.get("scheme")),
            boundary=str(kwargs.get("boundary") or "-"),
            grid_shape=_first_array_shape((), kwargs),
            hso_dim=None,
            status=str(res.get("status") or "-"),
            finite_ok=_finite(res.get("max_abs_residual")),
            transport="flat",
        ))
        return res

    # -- fluent surface ----------------------------------------------------------

    def use(self, scheme: Any = None, *, dx: Optional[float] = None,
            target_dim: Optional[int] = None, **kwargs: Any) -> Any:
        """Return a cached engine and make it the active default.

        Engines are cached by ``(scheme, dx, target_dim, len(kwargs))`` and closed
        by :meth:`close`, so suites do not need their own ``_engine(n)`` helpers.
        """
        name = normalize_scheme(self.default_scheme if scheme is None else scheme)
        key = (
            name,
            self.default_dx if dx is None else float(dx),
            self.default_target_dim if target_dim is None else int(target_dim),
            len(kwargs),
        )
        eng = self._default_cache.get(key)
        if eng is None:
            eng = self.engine(name, dx=key[1], target_dim=key[2], **kwargs)
            self._default_cache[key] = eng
        self._active = eng
        return eng

    def active(self) -> Any:
        """The engine selected by the last :meth:`use` (creating a default lazily)."""
        if self._active is None:
            self._active = self.use()
        return self._active

    def eval(self, code: str, /, *args: Any, engine: Any = None, **kwargs: Any) -> Any:
        """Evaluate any registered operator by short code, native name or wrapper.

        ``kwargs`` accept canonical short symbols (§2 of the interface) or their
        historical spellings; they are translated through
        :func:`scro_validation._registry.harness_kwargs`.
        """
        spec = _R.lookup(code)
        if spec is None:
            return self.op(code, *args, **kwargs)
        if engine is None and spec.on_engine:
            engine = self.active()
        target = engine if (engine is not None and spec.on_engine) else None
        if args:
            # The engine (:meth:`active` or ``engine=``) is injected by ``op`` once the
            # entrypoint's binding is known; passing it here would double it up.
            return self.op(spec.method, *args, engine=target, **kwargs)
        flat_args, flat_kwargs = _R.harness_kwargs(spec, kwargs, positional=False)
        if target is not None:
            return self.op(spec.method, target, *flat_args, **flat_kwargs)
        try:
            engine = self.active()
        except Exception:  # pragma: no cover - engine construction is optional here
            engine = None
        return self.op(spec.method, *flat_args, engine=engine, **flat_kwargs)

    def op(self, name: str, *args: Any, engine: Any = None, **kwargs: Any) -> Any:
        # A leading engine is only *bound* when the engine exposes the name;
        # otherwise the op is a module-level entrypoint taking the engine as
        # its first argument (``evaluate_einstein_4d_from_metric(icro, ...)``).
        spec = _R.lookup(name)
        lead = args[0] if (args and _looks_like_engine(args[0])) else None
        bound = lead if (lead is not None and callable(getattr(lead, name, None))) else None
        if bound is None and engine is not None and callable(getattr(self.H, name, None)):
            # Module-level entrypoints take the engine as their first positional.
            lead = args = (engine, *args)
        direct_fn = getattr(bound, name) if bound is not None else getattr(self.H, name, None)
        if bound is None and spec is not None and spec.harness_keys:
            # Harness entrypoints are keyword-strict: canonical short symbols must be
            # translated before they reach the native signature.
            _, kwargs = _R.harness_kwargs(spec, kwargs, positional=False)
        if not callable(direct_fn):
            raise AttributeError(f"scro_harness has no entrypoint {name!r}")

        direct_args = args[1:] if bound is not None else args
        rec: Any = None
        if self.transport in ("direct", "both"):
            rec = direct_fn(*direct_args, **kwargs)
            self._note(name, rec, args, kwargs, transport="direct")
        if self.transport in ("flat", "both"):
            try:
                flat_kwargs = self._flat_kwargs(name, args, kwargs)
            except FlatTransportUnsupported:
                if self.transport == "flat":
                    raise
                return rec
            res = self._run_flat(name, flat_kwargs)
            flat_rec = self._record_from_flat(res)
            self._note(name, flat_rec, args, kwargs, transport="flat")
            if self.transport == "both":
                _assert_records_agree(name, rec, flat_rec)
            return flat_rec
        return rec

    def _flat_kwargs(self, name: str, args: Tuple[Any, ...],
                     kwargs: Dict[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(kwargs)
        if not args:
            return payload
        engine = args[0] if _looks_like_engine(args[0]) else None
        rest = args[1:] if engine is not None else args
        if engine is not None:
            payload["engine"] = engine
        if rest:
            spec = _POSITIONAL_SPECS.get(name)
            if spec is None:
                raise FlatTransportUnsupported(
                    f"No positional spec registered in _POSITIONAL_SPECS for {name!r}"
                )
            if len(rest) > len(spec):
                raise FlatTransportUnsupported(
                    f"{name!r} received {len(rest)} positional arguments; "
                    f"flat transport names at most {len(spec)}"
                )
            payload.update(zip(spec, rest))
        return payload

    def _field_op_code(self, name: str, args: Tuple[Any, ...],
                       kwargs: Dict[str, Any]) -> Optional[str]:
        """OP code for a raw-field entrypoint, derived from its returned record."""
        if not name.startswith("evaluate_") or not name.endswith("_from_fields"):
            return None
        pack = ("hamiltonian", "momentum", "extrinsic_evolution")
        member = next((k for k in pack if k in kwargs), None)
        if member is not None:
            method = _FIELD_METHODS.get(member)
            spec = _R.lookup(method) if method else None
            return None if spec is None or _spec_is_plain_tool(spec) else str(spec.code)
        return None

    def _note(self, name: str, rec: Any, args: Tuple[Any, ...],
              kwargs: Dict[str, Any], transport: str) -> None:
        if isinstance(rec, dict):
            for sub in rec.values():
                self._note(name, sub, args, kwargs, transport)
            return
        raw_op = str(getattr(rec, "operator_id", "") or name)
        if not _OP_CODE_RE.search(raw_op):
            spec = _R.lookup(name)
            if spec is not None and not _spec_is_plain_tool(spec):
                raw_op = spec.code
            else:
                raw_op = self._field_op_code(name, args, kwargs) or name
        engine = args[0] if args and _looks_like_engine(args[0]) else kwargs.get("engine")
        scheme = engine if engine is not None else self.default_scheme
        meta = getattr(rec, "metadata", None) or {}
        boundary = str(kwargs.get("boundary") or meta.get("boundary") or "-")
        shape = _first_array_shape(args, kwargs)
        hso_dim = meta.get("hso_dim")
        self.ledger.record(Requirement(
            op_id=_canonical_op_code(raw_op),
            raw_op_id=raw_op,
            scheme=_scheme_label(scheme),
            boundary=boundary,
            grid_shape=shape,
            hso_dim=int(hso_dim) if isinstance(hso_dim, (int, np.integer)) else None,
            status=str(getattr(rec, "status", "-") or "-"),
            finite_ok=_finite(getattr(rec, "max_abs_residual", None)),
            transport=transport,
        ))

    def requirements_summary(self) -> Dict[str, Any]:
        return self.ledger.summary()

    # -- typed shortcuts ---------------------------------------------------------

    def op11(self, engine: Any, g_munu: np.ndarray, T_munu: Optional[np.ndarray] = None,
             **kwargs: Any) -> Any:
        return self.op("evaluate_einstein_4d_from_metric", engine, g_munu, T_munu, **kwargs)

    def from_fields(self, name: Any, engine: Any = None, **kwargs: Any) -> Any:
        """Evaluate a raw-field entrypoint (``"hamiltonian"``, ``"adm_system"``, ...).

        Accepts both argument orders::

            h.from_fields("adm_system", engine, gamma=..., ...)
            h.from_fields(engine, "adm_system", gamma=..., ...)
        """
        if _looks_like_engine(name):
            name, engine = engine, name
        method = _FIELD_METHODS.get(_R.canonical_key(name), str(name))
        if not method.startswith("evaluate_"):
            method = f"evaluate_{method}_from_fields"
        eng = self.active() if engine is None else engine
        if _R.lookup(method) is not None:
            return self.eval(method, engine=eng, **kwargs)
        return self.op(method, eng, **kwargs)

    def diff(self, engine: Any, f: np.ndarray, axis: int = 0, *,
             order: int = 1, dx: Optional[float] = None, **kwargs: Any) -> np.ndarray:
        entry = "compute_spatial_derivative" if order == 1 else "compute_second_derivative"
        return self._engine_call(entry, engine, f, axis, dx, **kwargs)

    def curvature_tool(self, name: str, engine: Any, gamma: np.ndarray, *,
                       dx: Optional[float] = None, **kwargs: Any) -> np.ndarray:
        return self._engine_call(name, engine, gamma, None, dx, **kwargs)

    def _engine_call(self, name: str, engine: Any, field: np.ndarray,
                     axis: Optional[int], dx: Optional[float],
                     **kwargs: Any) -> np.ndarray:
        fn = getattr(engine, name, None)
        if not callable(fn):
            raise AttributeError(f"engine has no differential tool {name!r}")
        spacing = float(dx) if dx is not None else float(engine.get_grid_spacing())

        out: Optional[np.ndarray] = None
        if self.transport in ("direct", "both"):
            out = fn(field, spacing, **kwargs) if axis is None else fn(field, axis, spacing, **kwargs)

        if self.transport in ("flat", "both"):
            flat_req: Dict[str, Any] = {"engine": engine, "dx": spacing, **kwargs}
            if axis is None:
                flat_req["gamma_ij"] = field
            else:
                flat_req["f"] = field
                flat_req["axis"] = axis
            flat_out = np.asarray(self._run_flat(name, flat_req)["array"], dtype=float)
            if self.transport == "both" and out is not None:
                if not np.allclose(out, flat_out, rtol=1e-12, atol=1e-14, equal_nan=True):
                    raise AssertionError(f"{name}: direct vs flat array mismatch")
            out = flat_out

        assert out is not None
        self.ledger.record(Requirement(
            op_id=name,
            raw_op_id=name,
            scheme=_scheme_label(engine),
            boundary="-",
            grid_shape=_shape_of(field),
            hso_dim=None,
            status="DERIVED",
            finite_ok=bool(np.all(np.isfinite(out))),
            transport=self.transport,
        ))
        return out

    def ricci_tensor(self, engine: Any, gamma: np.ndarray, *,
                     dx: Optional[float] = None) -> np.ndarray:
        """3-Ricci tensor R_{ij} of shape ``(3, 3, *spatial)``."""
        return self.curvature_tool("ricci_tensor", engine, gamma, dx=dx)

    def ricci_scalar(self, engine: Any, gamma: np.ndarray, *,
                     dx: Optional[float] = None,
                     contract: bool = False) -> np.ndarray:
        """3-Ricci tensor ``(3, 3, *spatial)`` or, with ``contract=True``, the scalars.

        The tensor is the default so the ledger entry for ``ricci_tensor``
        matches what the tool actually returned; the scalar contraction is an
        explicit convenience (see :meth:`ricci_scalar3`).
        """
        R_ij = self.ricci_tensor(engine, gamma, dx=dx)
        if not contract:
            return R_ij
        g = np.asarray(gamma, dtype=float)
        gi = np.moveaxis(np.linalg.inv(np.moveaxis(g, (0, 1), (-2, -1))), (-2, -1), (0, 1))
        return np.einsum("ij...,ij...->...", gi, R_ij)

    def d1(self, f: np.ndarray, axis: int = 0, *, engine: Any = None,
           dx: Optional[float] = None, **kwargs: Any) -> np.ndarray:
        """First spatial derivative of ``f`` along ``axis``."""
        if engine is None:
            scheme = normalize_scheme(kwargs.pop("scheme", self.default_scheme))
            engine = self.use(scheme, dx=dx)
            dx = None
        return self.diff(engine, f, axis, order=1, dx=dx, **kwargs)

    def d2(self, f: np.ndarray, axis: int = 0, *, engine: Any = None,
           dx: Optional[float] = None, **kwargs: Any) -> np.ndarray:
        """Second spatial derivative of ``f`` along ``axis``."""
        if engine is None:
            scheme = normalize_scheme(kwargs.pop("scheme", self.default_scheme))
            engine = self.use(scheme, dx=dx)
            dx = None
        return self.diff(engine, f, axis, order=2, dx=dx, **kwargs)

    def ricci3(self, gamma: np.ndarray, *, engine: Any = None,
               dx: Optional[float] = None) -> np.ndarray:
        """3-Ricci tensor of an optional engine (``engine=None`` -> the active one)."""
        eng = self.active() if engine is None else engine
        return self.ricci_tensor(eng, gamma, dx=dx if engine is not None else None)

    def ricci_scalar3(self, gamma: np.ndarray, *, engine: Any = None,
                      dx: Optional[float] = None) -> np.ndarray:
        """3-Ricci scalar of an optional engine (``engine=None`` -> the active one)."""
        eng = self.active() if engine is None else engine
        return self.ricci_scalar(eng, gamma, dx=dx if engine is not None else None,
                                 contract=True)

    def stat(self, rec: Any, field_name: str = "max_abs_residual") -> float:
        if isinstance(rec, dict):
            return float(rec[field_name])
        return float(getattr(rec, field_name))

    def trace_for_op02(self, g_ab: np.ndarray, T_ab: np.ndarray) -> np.ndarray:
        """Contract T_{ab} against component-major ``(4, 4, *spatial)`` metric g_{ab}."""
        g = np.asarray(g_ab, dtype=float)
        T = np.asarray(T_ab, dtype=float)
        gi = np.moveaxis(np.linalg.inv(np.moveaxis(g, (0, 1), (-2, -1))), (-2, -1), (0, 1))
        return np.einsum("ab...,ab...->...", gi, T)