#!/usr/bin/env python3
"""
Single flat key/value external interface for ``scro_harness.py`` & ``scro_curvature_4d.py``.

Usage:
    from scro_interface import FLAT_REQUEST_TEMPLATE, OPERATION_SPECS, scro_flat_call

    req = dict(FLAT_REQUEST_TEMPLATE)
    req.update({
        "op": "swi_op_01_einstein_field",
        "scheme": "StandardGridSCRO",
        "dx": 0.1,
        "G_munu": G,
        "T_munu": T,
    })
    out = scro_flat_call(req)
    print(out["status"], out["max_abs_residual"], out["latent_operator_token"])
"""
from __future__ import annotations

import copy
import datetime as _dt
import importlib.util
import inspect
import os
import re
import sys
import threading
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

#: The canonical slot is keyed by the *file*, not by whichever name imported it, so a
#: plain ``import scro_interface`` and a path-based load of the same file resolve to
#: one module object -- and therefore one ``_ENGINE_POOL``.
_CANONICAL_NAME = "_scro_file_" + re.sub(r"\W", "_", os.path.abspath(__file__))
if __name__ != _CANONICAL_NAME:
    _canonical = sys.modules.get(_CANONICAL_NAME)
    if _canonical is not None and getattr(_canonical, "__file__", None) == os.path.abspath(__file__):
        # A path loader already executed this file; hand its objects to this name so
        # both spellings share state instead of minting a second pool.
        sys.modules[__name__] = _canonical
        globals().update(_canonical.__dict__)
    else:
        sys.modules[_CANONICAL_NAME] = sys.modules[__name__]


# ==================================================================================================
# 1. Harness & 4D Curvature Loaders
# ==================================================================================================

#: ``scro_harness.py`` and ``scro_curvature_4d.py`` are siblings of this file.
_DEFAULT_DIR = os.path.dirname(os.path.abspath(__file__))
_HARNESS_CACHE: Dict[str, Any] = {}
_CURV4D_CACHE: Dict[str, Any] = {}
_ENGINE_POOL: Dict[str, Any] = {}
_POOL_LOCK = threading.Lock()

#: Registry name -> module registry entry, so repeated path loads share one module
#: object instead of minting a fresh copy (and a fresh engine pool) each time.
_MODULE_REGISTRY: Dict[str, Any] = {}


def canonical_module_name(path: str) -> str:
    """Deterministic ``sys.modules`` key for a module loaded by file path.

    Every loader (the flat interface, ``SCROHarness.flat`` and the GraphQL server)
    derives the same name, so the first one to run wins and the rest adopt it --
    which is what keeps them sharing a single ``_ENGINE_POOL``.
    """
    return "_scro_file_" + re.sub(r"\W", "_", os.path.abspath(path))


def adopt_loaded_module(path: str, attribute: str = "scro_flat_call") -> Any:
    """Return an already-imported module for ``path``, or ``None``."""
    target = os.path.abspath(path)
    mod = sys.modules.get(canonical_module_name(path))
    if mod is not None and getattr(mod, "__file__", None) == target:
        return mod
    for mod in list(sys.modules.values()):
        if getattr(mod, "__file__", None) == target and hasattr(mod, attribute):
            return mod
    return None


def _load_module(registry_name: str, path: str) -> Any:
    """Load ``path`` once, reusing any already-imported copy of the file."""
    existing = _MODULE_REGISTRY.get(registry_name)
    if existing is not None and getattr(existing, "__file__", None) == path:
        return existing
    # Another loader (e.g. SCROHarness.flat) may have registered a module for this
    # path under a different name; adopt it rather than executing the file twice.
    mod = adopt_loaded_module(path)
    if mod is None:
        # A plain ``import`` of the same file may have landed under a package name
        # that has not touched ``sys.modules`` yet in this process; check by file.
        spec = importlib.util.spec_from_file_location(canonical_module_name(path), path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {path!r}")
        mod = sys.modules.get(spec.name)
        if mod is None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
    _MODULE_REGISTRY[registry_name] = mod
    return mod


def _load_harness(harness_path: Optional[str] = None) -> Any:
    path = os.path.abspath(
        harness_path
        or os.environ.get("SCRO_HARNESS_PATH")
        or os.path.join(_DEFAULT_DIR, "scro_harness.py")
    )
    if path in _HARNESS_CACHE:
        return _HARNESS_CACHE[path]
    parent = os.path.dirname(path)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    # Prefer the plain package import so callers and the validation suites share one
    # ``scro_harness`` instance; fall back to a path load for relocated harnesses.
    mod: Any = None
    if path == os.path.abspath(os.path.join(_DEFAULT_DIR, "scro_harness.py")):
        try:
            import scro_harness  # noqa: PLC0415 - resolved after sys.path bootstrap
        except ImportError:
            mod = None
        else:
            mod = scro_harness
            if os.path.abspath(scro_harness.__file__) != path:
                mod = None
    if mod is None:
        mod = _load_module("_scro_harness_ext", path)
    _HARNESS_CACHE[path] = mod
    return mod


def _load_curvature_4d(harness_path: Optional[str] = None) -> Optional[Any]:
    """Loads sibling scro_curvature_4d.py if available."""
    base_dir = os.path.dirname(os.path.abspath(harness_path)) if harness_path else _DEFAULT_DIR
    path = os.path.abspath(os.path.join(base_dir, "scro_curvature_4d.py"))
    if not os.path.exists(path):
        return None
    if path in _CURV4D_CACHE:
        return _CURV4D_CACHE[path]
    mod = _load_module("_scro_curvature_4d_ext", path)
    _CURV4D_CACHE[path] = mod
    return mod


# ==================================================================================================
# 2. Single Flat Key/Value Template
# ==================================================================================================

FLAT_REQUEST_TEMPLATE: Dict[str, Any] = {
    # --- Routing & harness location ---------------------------------------------------------------
    "op": None,                         # str: any key in OPERATION_SPECS (required)
    "harness_path": None,               # Optional[str]: override path to scro_harness.py

    # --- Engine lifecycle & configuration ---------------------------------------------------------
    "engine": None,                     # Optional[AbstractSCRO]: existing live engine instance
    "engine_id": None,                  # Optional[str]: pool key to persist/reuse an engine
    "scheme": "StandardGridSCRO",       # "StandardGridSCRO"|"fd4"|"HighOrderFD6SCRO"|"fd6"|"FourierSpectralSCRO"|"fourier"
    "engine_dx": None,                  # Optional[float]: explicit engine constructor dx (else scalar dx or 0.1)
    "target_dim": 9,                    # int > 0: latent Hilbert-Schmidt target dimension
    "emit_self_check_warnings": False,  # bool: emit SCROSelfCheckWarning during ops
    "registry_max": 512,                # int > 0: max bounded HSO registry capacity
    "capture_warnings": False,          # bool: capture SCROSelfCheckWarning into output["captured_warnings"]
    "include_raw_record": False,        # bool: also attach original SCROResidualRecord under output["record"]

    # --- Grid spacing / differential tool parameters ----------------------------------------------
    "dx": None,                         # Optional[float | Sequence[float]]: grid spacing (op/diff/engine fallback)
    "op_dx": None,                      # Optional[float | Sequence[float]]: override dx for op/diff call only
    "spacings": None,                   # Optional[Sequence[float]]: per-axis spacings (dr, dth, dph) or (dt, dx, dy, dz)
    "f": None,                          # np.ndarray: scalar/field array for 1st/2nd spatial derivative
    "axis": 0,                          # int: differentiation axis for compute_*_derivative
    "T": None,                          # np.ndarray: mixed (3,3,...) tensor for covariant_divergence_mixed

    # --- OP_01: Einstein field (G_munu - 8 pi T_munu) ---------------------------------------------
    "G_munu": None,                     # np.ndarray: (4,4,...) Einstein tensor
    "T_munu": None,                     # Optional[np.ndarray]: (4,4,...) stress-energy tensor

    # --- OP_02 / FLRW: Trace-reversed Ricci (R_ab - 8 pi (T_ab - 1/2 g_ab T)) ---------------------
    "R_alphabeta": None,                # np.ndarray (alias: R_ab)
    "T_alphabeta": None,                # np.ndarray (alias: T_ab)
    "g_alphabeta": None,                # np.ndarray (alias: g_ab)
    "T_trace": None,                    # np.ndarray

    # --- OP_03 / Schwarzschild: ADM Hamiltonian constraint ----------------------------------------
    "R_3": None,                        # np.ndarray (alias: R_3_static)
    "K_trace": None,                    # np.ndarray
    "K_contract": None,                 # np.ndarray
    "rho_adm": None,                    # Optional[np.ndarray]
    "M_source": 1.0,                    # float: mass arg for evaluate_schwarzschild_static_slice

    # --- OP_04: ADM momentum constraint -----------------------------------------------------------
    "div_K_i": None,                    # np.ndarray (alias: div_K)
    "grad_K_i": None,                   # np.ndarray (alias: grad_K)
    "j_adm_i": None,                    # Optional[np.ndarray] (alias: j_adm)

    # --- OP_05: ADM kinematic evolution -----------------------------------------------------------
    "dt_gamma_ij": None,                # np.ndarray (alias: dt_gamma)
    "lie_beta_gamma_ij": None,          # np.ndarray (alias: lie_beta_gamma)
    "alpha": None,                      # np.ndarray: lapse field
    "K_ij": None,                       # np.ndarray (alias: K)

    # --- OP_06: ADM extrinsic evolution -----------------------------------------------------------
    "dt_K_ij": None,                    # np.ndarray (alias: dt_K)
    "lie_beta_K_ij": None,              # np.ndarray (alias: lie_beta_K)
    "D_cov_ij_alpha": None,             # np.ndarray (alias: D_cov_alpha)
    "R_ij": None,                       # np.ndarray
    "K_sq_ij": None,                    # np.ndarray (alias: K_sq)
    "S_ij": None,                       # np.ndarray
    "gamma_ij": None,                   # Optional[np.ndarray] (alias: gamma)
    "S_trace": None,                    # np.ndarray

    # --- OP_07 / Maxwell stress divergence: Stress-energy conservation ----------------------------
    "cov_div_T_nu": None,               # np.ndarray (aliases: cov_div_T, lorentz_force_div)

    # --- OP_08: Z4 auxiliary constraint -----------------------------------------------------------
    "Z4_vector": None,                  # np.ndarray (alias: Z4_vec)

    # --- OP_09 / Klein-Gordon / Teukolsky: Matter Euler-Lagrange ----------------------------------
    "box_phi": None,                    # np.ndarray (alias: box_h_plus)
    "V_prime_phi": None,                # Optional[np.ndarray] (alias: T_wave_source)

    # --- OP_10 / Plasma sheath: Boundary-localized residual ---------------------------------------
    "compact_gate": None,               # Optional[np.ndarray | float] (alias: radial_gate)
    "inner_residual": None,             # np.ndarray | float (alias: plasma_dispersion_residual)

    # --- OP_11 / 4D Curvature-from-metric ---------------------------------------------------------
    "g_munu": None,                     # np.ndarray: (4,4,*grid) 4D metric (alias: g)
    "dt_g": None,                       # Optional[np.ndarray]: first time derivative of metric
    "dtt_g": None,                      # Optional[np.ndarray]: second time derivative of metric
    "boundary": "periodic",             # "periodic" | "one_sided"
    "method": "direct",                 # "direct" | "chain_rule"

    # --- OP_14: Coupled ADM block union -----------------------------------------------------------
    "res_kinematic_sym": None,          # np.ndarray (alias: res_gamma_sym)
    "res_extrinsic_sym": None,          # np.ndarray (alias: res_K_sym)

    # --- Raw-field entrypoint extras (Klein-Gordon & Maxwell-plasma) ------------------------------
    "gamma": None,                      # Optional[np.ndarray]: (3,3,...) spatial 3-metric
    "K": None,                          # Optional[np.ndarray]: (3,3,...) extrinsic curvature
    "phi": None,                        # np.ndarray: scalar field for evaluate_klein_gordon_from_fields
    "dt2_phi": None,                    # Optional[np.ndarray]: second time derivative of phi
    "E": None,                          # np.ndarray: (3,...) electric field
    "B": None,                          # np.ndarray: (3,...) magnetic field
    "J": None,                          # np.ndarray: (3,...) current density

    # --- OP_19: Unified multi-sector system (ADM_31, MAXWELL, SPIN2, Z4) --------------------------
    # The OP_19 entry point is a module-level function on ``scro_harness``, not an engine method,
    # so it needs its own template keys and an explicit dispatch branch (see ``_call_op19``).
    "sector": None,                     # str: single sector short-code, e.g. "ADM_31"
    "sectors": None,                    # Sequence[str]: several sectors; returns one record per sector
    "coord_mode": "cylindrical_rz",     # "cylindrical_rz" | "cartesian"
    "fields": None,                     # Optional[Mapping[str, Any]]: bundled gamma_ij/K_ij/rho/j_i
    "sources": None,                    # Optional sync/matter sources, if the caller has them
    "primary": None,                    # Optional[np.ndarray]: primary element of a sector pair
    "secondary": None,                  # Optional[np.ndarray]: secondary element of a sector pair
    "order": 2,                         # int: accuracy order hint for the unified system

    # --- External Solver / Run 43 Cross-Validation Snapshot ---------------------------------------
    "solver_max_residual": None,        # Optional[float]: solver-reported max residual for Section 8 audit
    "solver_id": "external_solver",     # str: identifier of external solver (e.g., "run_43_baseline")
    "interior_slice": None,             # Optional[Tuple[slice, ...]]: explicit interior subdomain slice

    # --- Latent state geometry / self-check / licence ---------------------------------------------
    "token_a": None,                    # str: opaque HSO token A for compare_latent_states
    "token_b": None,                    # str: opaque HSO token B for compare_latent_states
    "verbose": True,                    # bool: verbose flag for run_self_check
    "today": None,                      # Optional[datetime.date | str]: ISO YYYY-MM-DD for licence_is_expired

    # --- Validation / certificate / audit / CLI ---------------------------------------------------
    "out_path": None,                   # Optional[str]: output path for cert.json in run_self_test
    "cert_path": None,                  # Optional[str]: cert.json path for verify_validation_certificate
    "timeout": 900.0,                   # float: per-suite pytest timeout in seconds
    "verify_only": False,               # bool: verify existing cert instead of running suites
}



_SCHEME_ALIASES: Dict[str, str] = {
    "fd4": "StandardGridSCRO",
    "standard": "StandardGridSCRO",
    "standardgridscro": "StandardGridSCRO",
    "standardgridicro": "StandardGridSCRO",
    "fd6": "HighOrderFD6SCRO",
    "highorderfd6scro": "HighOrderFD6SCRO",
    "highorderfd6icro": "HighOrderFD6SCRO",
    "fourier": "FourierSpectralSCRO",
    "spectral": "FourierSpectralSCRO",
    "fourierspectralscro": "FourierSpectralSCRO",
    "fourierspectralicro": "FourierSpectralSCRO",
}


# ==================================================================================================
# 3. Internal Helpers
# ==================================================================================================

def _accepted_names(canonical: str) -> Tuple[str, ...]:
    """Every request spelling that satisfies ``canonical`` (registry first, then itself)."""
    from scro_harness import KEY_ALIASES

    names = tuple(KEY_ALIASES.get(canonical, ()))
    return names if canonical in names else (canonical, *names)


def _pick(req: Mapping[str, Any], canonical: str, *, required: bool = True, default: Any = None) -> Any:
    names = _accepted_names(canonical)
    for name in names:
        if name in req and req[name] is not None:
            return req[name]
    if required:
        raise ValueError(
            f"op={req.get('op')!r} requires non-None value for {canonical!r} "
            f"(accepted keys: {names})"
        )
    return default


def _resolve_op_dx(req: Mapping[str, Any]) -> Any:
    if req.get("op_dx") is not None:
        return req["op_dx"]
    if req.get("spacings") is not None:
        return req["spacings"]
    return req.get("dx")


def _resolve_engine_dx(req: Mapping[str, Any]) -> float:
    if req.get("engine_dx") is not None:
        return float(req["engine_dx"])
    dx = req.get("dx")
    if dx is not None and np.isscalar(dx) and not isinstance(dx, (bool, str, bytes)):
        return float(np.asarray(dx, dtype=float))
    sp = req.get("spacings")
    if sp is not None and len(sp) > 0:
        return float(sp[0])
    return 0.1


def _resolve_scheme_cls(H: Any, scheme: Any) -> type:
    key = str("StandardGridSCRO" if scheme is None else scheme).strip().lower()
    cls_name = _SCHEME_ALIASES.get(key)
    if cls_name is None:
        raise ValueError(
            f"Unknown scheme {scheme!r}; expected one of {sorted(set(_SCHEME_ALIASES.values()))}"
        )
    cls: type = getattr(H, cls_name)
    return cls


def _acquire_engine(H: Any, req: Mapping[str, Any]) -> Tuple[Any, bool, Optional[str]]:
    """Return ``(engine, should_destroy_after, engine_id)``."""
    if req.get("engine") is not None:
        return req["engine"], False, req.get("engine_id")

    eng_id = req.get("engine_id")
    if eng_id is not None:
        with _POOL_LOCK:
            if eng_id in _ENGINE_POOL:
                return _ENGINE_POOL[eng_id], False, eng_id

    cls = _resolve_scheme_cls(H, req.get("scheme", "StandardGridSCRO"))
    eng = cls(
        dx=_resolve_engine_dx(req),
        target_dim=int(req.get("target_dim", 9) if req.get("target_dim") is not None else 9),
        emit_self_check_warnings=bool(req.get("emit_self_check_warnings", False)),
        registry_max=int(req.get("registry_max", 512) if req.get("registry_max") is not None else 512),
    )
    if eng_id is not None:
        with _POOL_LOCK:
            _ENGINE_POOL[eng_id] = eng
        return eng, False, eng_id
    return eng, True, None


def _safe_destroy_engine(eng: Any) -> None:
    """Safely releases C resources without double-__del__ hazards."""
    if eng is None:
        return
    if callable(getattr(eng, "close", None)):
        eng.close()
        return
    if getattr(eng, "_flat_freed", False):
        return
    try:
        eng._flat_freed = True
    except Exception:
        pass
    if hasattr(eng, "__del__"):
        eng.__del__()


def _filter_kwargs(fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filters kwargs against callable signature to avoid unexpected-kwarg TypeErrors."""
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _call_curvature_fn(H: Any, eng: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    """Resolves a 4D curvature entrypoint across engine, harness, or scro_curvature_4d."""
    fn = getattr(eng, name, None)
    if callable(fn):
        return fn(*args, **_filter_kwargs(fn, kwargs))

    fn = getattr(H, name, None)
    if callable(fn):
        try:
            sig = inspect.signature(fn)
            first_param = next(iter(sig.parameters.values()), None)
            takes_eng = first_param is not None and first_param.name in ("engine", "icro", "scro", "eng")
        except (ValueError, TypeError):
            takes_eng = True
        if takes_eng:
            return fn(eng, *args, **_filter_kwargs(fn, kwargs))
        return fn(*args, **_filter_kwargs(fn, kwargs))

    c4d = _load_curvature_4d(getattr(H, "__file__", None))
    if c4d is not None and callable(getattr(c4d, name, None)):
        fn = getattr(c4d, name)
        return fn(eng, *args, **_filter_kwargs(fn, kwargs))

    raise NotImplementedError(
        f"4D curvature entrypoint {name!r} is unavailable on {type(eng).__name__}, "
        f"scro_harness, and sibling scro_curvature_4d.py."
    )


def _flatten_record(rec: Any, include_raw: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "operator_id": rec.operator_id,
        "sector": rec.sector,
        "expression": rec.expression,
        "mean_abs_residual": float(rec.mean_abs_residual),
        "rms_residual": float(rec.rms_residual),
        "max_abs_residual": float(rec.max_abs_residual),
        "units": rec.units,
        "status": rec.status,
        "latent_entropy_nats": float(rec.latent_entropy_nats),
        "latent_hs_norm": float(rec.latent_hs_norm),
        "latent_operator_token": rec.latent_operator_token,
        "metadata": dict(rec.metadata),
    }
    if include_raw:
        out["record"] = rec
    return out


def _flatten_array(arr: np.ndarray) -> Dict[str, Any]:
    return {"array": arr, "shape": tuple(arr.shape), "dtype": str(arr.dtype)}


def _call_op19(H: Any, eng: Any, req: Mapping[str, Any], op_dx: Any) -> Dict[str, Any]:
    """Dispatch the module-level OP_19 entry point from a flat request.

    ``swi_op_19_unified_system`` lives on ``scro_harness`` rather than on the engine, and it is
    keyword-only after the engine argument, so it cannot go through the generic
    ``engine.<method>(*positional)`` path.  ``sectors`` is a sequence, which the positional
    generic path would also mishandle.
    """
    sectors = _pick(req, "sectors", required=False)
    if sectors is None:
        sector = _pick(req, "sector", required=False)
        sectors = ("ADM_31",) if sector is None else sector
    kwargs: Dict[str, Any] = {
        "gamma_ij": _pick(req, "gamma_ij"),
        "dx": op_dx,
        "scheme": str(req.get("scheme") or "StandardGridSCRO"),
        "coord_mode": str(req.get("coord_mode") or "cylindrical_rz"),
        "boundary": str(req.get("boundary") or "one_sided"),
    }
    for name in ("K_ij", "rho", "j_i", "fields"):
        value = _pick(req, name, required=False)
        if value is not None:
            kwargs[name] = value
    from scro_harness import swi_op_19_unified_system

    res = swi_op_19_unified_system(eng, sectors=sectors, **kwargs)
    if isinstance(res, list):
        return {"sectors": [r.as_dict() for r in res]}
    return res.as_dict()


def _parse_today(val: Any) -> Optional[_dt.date]:
    if val is None or isinstance(val, _dt.date):
        return val
    if isinstance(val, str):
        return _dt.date.fromisoformat(val)
    raise TypeError(f"today must be None, datetime.date, or ISO YYYY-MM-DD string, got {type(val).__name__}")


# ==================================================================================================
# 4. Operation Specs & Dispatch Table
# ==================================================================================================

from scro_harness import (
    CLASSICAL_WRAPPERS,
    FIELD_ENTRYPOINTS,
    OPERATION_SPECS,
    OPERATOR_REGISTRY,
)

#: Native operator codes (``OP_01`` … ``OP_14``) reachable straight off the engine.
_SWI_SPECS: Dict[str, Any] = {
    spec.method: spec for spec in OPERATOR_REGISTRY.values() if spec.on_engine
}
#: Plain harness functions that take the engine as their first ``eng`` argument.
_FIELD_SPECS: Dict[str, Any] = {
    spec.method: spec for spec in FIELD_ENTRYPOINTS.values()
    if not spec.on_engine and spec.method in OPERATION_SPECS
}


def validate_flat_request(payload: Mapping[str, Any]) -> List[str]:
    """Pre-flight validator returning a list of missing/invalid parameter errors."""
    errors: List[str] = []
    op = payload.get("op")
    if not op or not isinstance(op, str):
        return ["Missing or non-string 'op' key."]
    if op not in OPERATION_SPECS:
        return [f"Unknown op {op!r}."]
    for req_key in OPERATION_SPECS[op]["required"]:
        names = _accepted_names(req_key)
        if not any(payload.get(n) is not None for n in names):
            errors.append(f"Missing required argument {req_key!r} (accepted: {names}).")
    return errors


# ==================================================================================================
# 5. Single Flat Entrypoint
# ==================================================================================================

def scro_flat_call(payload: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
    """Single flat key/value dispatcher for every entrypoint in ``scro_harness.py``."""
    req: Dict[str, Any] = dict(payload or {})
    req.update(kwargs)

    op = req.get("op")
    if not op or not isinstance(op, str):
        raise ValueError(f"Missing or non-string 'op' key; expected one of {sorted(OPERATION_SPECS)}")
    if op not in OPERATION_SPECS:
        raise KeyError(f"Unknown op {op!r}; expected one of {sorted(OPERATION_SPECS)}")

    if op == "list_operations":
        return {"ok": True, "op": op, "operations": sorted(OPERATION_SPECS), "specs": OPERATION_SPECS}

    H = _load_harness(req.get("harness_path"))
    include_raw = bool(req.get("include_raw_record", False))
    capture_warnings = bool(req.get("capture_warnings", False))

    # --- Operations that do NOT need an engine ---
    if op == "abi_version":
        lib = H._lib()
        return {"ok": True, "op": op, "abi_version": int(lib.scro_abi_version()), "expected": int(H._ABI_VERSION)}
    if op == "find_library":
        return {"ok": True, "op": op, "library_path": H._find_library()}
    if op == "published_symbols":
        return {"ok": True, "op": op, "symbols": H._published_symbols(H._lib())}
    if op == "licence_is_expired":
        today = _parse_today(req.get("today"))
        return {
            "ok": True,
            "op": op,
            "expired": H.AbstractSCRO.licence_is_expired(today),
            "expires_utc": H.AbstractSCRO.LICENCE_EXPIRY.isoformat(),
            "expired_message": H.AbstractSCRO.LICENCE_EXPIRED_MESSAGE,
        }
    if op == "destroy_engine":
        eng_id = _pick(req, "engine_id")
        with _POOL_LOCK:
            eng = _ENGINE_POOL.pop(eng_id, None)
        _safe_destroy_engine(eng)
        return {"ok": True, "op": op, "engine_id": eng_id, "destroyed": eng is not None}
    if op == "main":
        H.main()
        return {"ok": True, "op": op}
    if op == "discover_validation_suites":
        return {"ok": True, "op": op, "suites": H.discover_validation_suites()}
    if op == "build_validation_certificate":
        timeout = float(req.get("timeout", 900.0) if req.get("timeout") is not None else 900.0)
        return {"ok": True, "op": op, "certificate": H.build_validation_certificate(timeout=timeout)}
    if op == "verify_validation_certificate":
        cert_path = _pick(req, "cert_path")
        ok, problems = H.verify_validation_certificate(cert_path)
        return {"ok": ok, "op": op, "verified": ok, "problems": problems, "cert_path": cert_path}
    if op == "run_self_test":
        timeout = float(req.get("timeout", 900.0) if req.get("timeout") is not None else 900.0)
        code = H.run_self_test(
            out_path=req.get("out_path"),
            timeout=timeout,
            verify_only=bool(req.get("verify_only", False)),
        )
        return {"ok": code == 0, "op": op, "exit_code": code, "out_path": req.get("out_path")}
    if op == "run_blackbox_audit":
        code = H.run_blackbox_audit()
        return {"ok": code == 0, "op": op, "exit_code": code}

    # --- Operations that DO use an engine ---
    eng, destroy_after, eng_id = _acquire_engine(H, req)
    caught_messages: List[str] = []

    def _run() -> Dict[str, Any]:
        op_dx = _resolve_op_dx(req)
        spacings = req.get("spacings")
        boundary = str(req.get("boundary") or "periodic")
        method = str(req.get("method") or "direct")

        if op == "create_engine":
            out: Dict[str, Any] = {
                "engine_id": eng_id,
                "scheme": type(eng).__name__,
                "dx": float(eng.get_grid_spacing()),
            }
            if eng_id is None:
                out["engine"] = eng
            return out

        if op == "clone_engine":
            clone = copy.deepcopy(eng)
            clone_id = f"{eng_id}_clone" if eng_id else None
            if clone_id:
                with _POOL_LOCK:
                    _ENGINE_POOL[clone_id] = clone
            out = {"engine_id": clone_id, "scheme": type(clone).__name__, "dx": float(clone.get_grid_spacing())}
            if clone_id is None:
                out["engine"] = clone
            return out

        if op == "get_grid_spacing":
            return {"dx": float(eng.get_grid_spacing())}

        if op == "compare_latent_states":
            res = eng.compare_latent_states(_pick(req, "token_a"), _pick(req, "token_b"))
            return dict(res)

        if op == "run_self_check":
            verbose = bool(req.get("verbose", True) if req.get("verbose") is not None else True)
            return dict(eng.run_self_check(verbose=verbose))

        # --- Differential tools ---
        if op == "compute_spatial_derivative":
            dx_val = float(eng.get_grid_spacing() if op_dx is None else op_dx)
            axis = int(req.get("axis", 0) if req.get("axis") is not None else 0)
            return _flatten_array(eng.compute_spatial_derivative(_pick(req, "f"), axis, dx_val))
        if op == "compute_second_derivative":
            dx_val = float(eng.get_grid_spacing() if op_dx is None else op_dx)
            axis = int(req.get("axis", 0) if req.get("axis") is not None else 0)
            return _flatten_array(eng.compute_second_derivative(_pick(req, "f"), axis, dx_val))
        if op == "christoffel_symbols":
            dx_val = float(eng.get_grid_spacing() if op_dx is None else op_dx)
            return _flatten_array(eng.christoffel_symbols(_pick(req, "gamma_ij"), dx_val))
        if op == "ricci_tensor":
            dx_val = float(eng.get_grid_spacing() if op_dx is None else op_dx)
            return _flatten_array(eng.ricci_tensor(_pick(req, "gamma_ij"), dx_val))
        if op == "covariant_divergence_mixed":
            dx_val = float(eng.get_grid_spacing() if op_dx is None else op_dx)
            return _flatten_array(eng.covariant_divergence_mixed(_pick(req, "T"), _pick(req, "gamma_ij"), dx_val))
        if op == "lapse_hessian":
            dx_val = float(eng.get_grid_spacing() if op_dx is None else op_dx)
            return _flatten_array(eng.lapse_hessian(_pick(req, "alpha"), _pick(req, "gamma_ij"), dx_val))

        # --- 4D Curvature-from-metric tensor extractors ---
        if op in ("christoffel_4d", "riemann_4d", "ricci_tensor_4d", "einstein_tensor"):
            arr = _call_curvature_fn(
                H, eng, op, _pick(req, "g_munu"),
                dx=op_dx, spacings=spacings, dt_g=req.get("dt_g"), dtt_g=req.get("dtt_g"), boundary=boundary,
            )
            return _flatten_array(arr)
        if op == "curvature_4d":
            curv_map = _call_curvature_fn(
                H, eng, "curvature_4d", _pick(req, "g_munu"),
                dx=op_dx, spacings=spacings, dt_g=req.get("dt_g"), dtt_g=req.get("dtt_g"), boundary=boundary,
            )
            return {"tensors": {k: _flatten_array(v) for k, v in curv_map.items()}}

        # --- Native SWI operators: one generic dispatch driven by the registry ---
        if op in _SWI_SPECS:
            spec = _SWI_SPECS[op]
            if op == "swi_op_11_curvature_4d_residual" and callable(getattr(eng, op, None)):
                rec = eng.swi_op_11_curvature_4d_residual(
                    _pick(req, "g_munu"), T_munu=req.get("T_munu"), dx=op_dx,
                    dt_g=req.get("dt_g"), dtt_g=req.get("dtt_g"),
                    boundary=boundary, method=method,
                )
            elif op == "swi_op_11_curvature_4d_residual":
                rec = _call_curvature_fn(
                    H, eng, "evaluate_einstein_from_metric", _pick(req, "g_munu"),
                    T_munu=req.get("T_munu"), dx=op_dx, spacings=spacings,
                    dt_g=req.get("dt_g"), dtt_g=req.get("dtt_g"), boundary=boundary,
                )
            elif op == "swi_op_19_unified_system":
                return _call_op19(H, eng, req, op_dx)
            else:
                rec = getattr(eng, spec.method)(*[_pick(req, key) for key in spec.harness_keys])
        elif op in _FIELD_SPECS:
            spec = _FIELD_SPECS[op]
            positional = [_pick(req, key) for key in spec.mandatory]
            kwargs: Dict[str, Any] = {}
            for key in spec.optional:
                name = spec.harness_key(key)
                value = _pick(req, key, required=False)
                if value is not None:
                    kwargs.setdefault(name, value)
            if "dx" in kwargs:
                kwargs["dx"] = op_dx
            rec = getattr(H, spec.method)(eng, *positional, **kwargs)
            if op == "evaluate_adm_system_from_fields":
                return {k: _flatten_record(v, include_raw=include_raw) for k, v in rec.items()}

        # --- Section 8 External Solver / Run 43 Cross-Validation Snapshot ---
        elif op == "audit_external_snapshot":
            audit_out: Dict[str, Any] = {
                "solver_id": str(req.get("solver_id") or "external_solver"),
                "solver_max_residual": req.get("solver_max_residual"),
                "channels": {},
            }
            if _pick(req, "g_munu", required=False) is not None:
                fn_4d = (
                    "evaluate_einstein_4d_from_metric"
                    if hasattr(eng, "swi_op_11_curvature_4d_residual")
                    or callable(getattr(H, "evaluate_einstein_4d_from_metric", None))
                    else "evaluate_einstein_from_metric"
                )
                rec_4d = _call_curvature_fn(
                    H, eng, fn_4d, _pick(req, "g_munu"),
                    T_munu=req.get("T_munu"), dx=op_dx, spacings=spacings,
                    dt_g=req.get("dt_g"), dtt_g=req.get("dtt_g"), boundary=boundary,
                )
                audit_out["channels"]["einstein_4d"] = _flatten_record(rec_4d, include_raw=include_raw)
            if _pick(req, "gamma_ij", required=False) is not None and _pick(req, "K_ij", required=False) is not None:
                gamma_in = _pick(req, "gamma_ij")
                K_in = _pick(req, "K_ij")
                if req.get("alpha") is not None:
                    adm_map = H.evaluate_adm_system_from_fields(
                        eng, gamma_in, K_in, req["alpha"], rho_adm=req.get("rho_adm"), dx=op_dx,
                    )
                    for k, v in adm_map.items():
                        audit_out["channels"][f"adm_{k}"] = _flatten_record(v, include_raw=include_raw)
                else:
                    rec_h = H.evaluate_hamiltonian_from_fields(
                        eng, gamma_in, K_in, rho_adm=req.get("rho_adm"), dx=op_dx,
                    )
                    rec_m = H.evaluate_momentum_from_fields(
                        eng, gamma_in, K_in, j_adm=_pick(req, "j_adm_i", required=False), dx=op_dx,
                    )
                    audit_out["channels"]["adm_hamiltonian"] = _flatten_record(rec_h, include_raw=include_raw)
                    audit_out["channels"]["adm_momentum"] = _flatten_record(rec_m, include_raw=include_raw)
            if not audit_out["channels"]:
                raise ValueError("audit_external_snapshot requires either 'g_munu' or ('gamma_ij', 'K_ij').")
            return audit_out

        # --- Classical field equation wrappers & 4D metric evaluators ---
        elif op in ("evaluate_einstein_4d_from_metric", "evaluate_einstein_from_metric", "einstein_from_metric"):
            fn_name = "evaluate_einstein_4d_from_metric" if hasattr(H, "evaluate_einstein_4d_from_metric") else "evaluate_einstein_from_metric"
            rec = _call_curvature_fn(
                H, eng, fn_name, _pick(req, "g_munu"),
                T_munu=req.get("T_munu"), dx=op_dx, spacings=spacings,
                dt_g=req.get("dt_g"), dtt_g=req.get("dtt_g"), boundary=boundary, method=method,
            )
        elif op == "evaluate_trace_reversed_from_metric":
            rec = _call_curvature_fn(
                H, eng, "evaluate_trace_reversed_from_metric", _pick(req, "g_munu"),
                T_munu=req.get("T_munu"), dx=op_dx, spacings=spacings,
                dt_g=req.get("dt_g"), dtt_g=req.get("dtt_g"), boundary=boundary,
            )
        elif op == "evaluate_einstein_vacuum_field":
            rec = H.evaluate_einstein_vacuum_field(eng, _pick(req, "G_munu"))
        elif op == "evaluate_einstein_matter_coupling":
            rec = H.evaluate_einstein_matter_coupling(eng, _pick(req, "G_munu"), _pick(req, "T_munu"))
        elif op == "evaluate_flrw_trace_reversed_evolution":
            rec = H.evaluate_flrw_trace_reversed_evolution(
                eng, _pick(req, "R_alphabeta"), _pick(req, "T_alphabeta"),
                _pick(req, "g_alphabeta"), _pick(req, "T_trace"),
            )
        elif op == "evaluate_adm_vacuum_hamiltonian":
            rec = H.evaluate_adm_vacuum_hamiltonian(
                eng, _pick(req, "R_3"), _pick(req, "K_trace"), _pick(req, "K_contract"),
            )
        elif op == "evaluate_adm_matter_hamiltonian":
            rec = H.evaluate_adm_matter_hamiltonian(
                eng, _pick(req, "R_3"), _pick(req, "K_trace"),
                _pick(req, "K_contract"), _pick(req, "rho_adm"),
            )
        elif op == "evaluate_adm_shift_momentum_constraint":
            rec = H.evaluate_adm_shift_momentum_constraint(
                eng, _pick(req, "div_K_i"), _pick(req, "grad_K_i"), _pick(req, "j_adm_i"),
            )
        elif op == "evaluate_spatial_metric_kinematics":
            rec = H.evaluate_spatial_metric_kinematics(
                eng, _pick(req, "dt_gamma_ij"), _pick(req, "lie_beta_gamma_ij"),
                _pick(req, "alpha"), _pick(req, "K_ij"),
            )
        elif op == "evaluate_extrinsic_curvature_hyperbolic_step":
            rec = H.evaluate_extrinsic_curvature_hyperbolic_step(
                eng, _pick(req, "dt_K_ij"), _pick(req, "lie_beta_K_ij"),
                _pick(req, "D_cov_ij_alpha"), _pick(req, "alpha"), _pick(req, "R_ij"),
                _pick(req, "K_sq_ij"), _pick(req, "K_trace"), _pick(req, "K_ij"),
                _pick(req, "S_ij"), _pick(req, "gamma_ij"), _pick(req, "S_trace"),
                _pick(req, "rho_adm"),
            )
        elif op == "evaluate_relativistic_fluid_stress_conservation":
            rec = H.evaluate_relativistic_fluid_stress_conservation(eng, _pick(req, "cov_div_T_nu"))
        elif op == "evaluate_z4_hyperbolic_constraint_damping":
            rec = H.evaluate_z4_hyperbolic_constraint_damping(eng, _pick(req, "Z4_vector"))
        elif op == "evaluate_scalar_inflaton_field":
            rec = H.evaluate_scalar_inflaton_field(eng, _pick(req, "box_phi"), _pick(req, "V_prime_phi"))
        elif op == "evaluate_plasma_boundary_sheath_consistency":
            rec = H.evaluate_plasma_boundary_sheath_consistency(
                eng, _pick(req, "compact_gate"), _pick(req, "inner_residual"),
            )
        elif op == "evaluate_schwarzschild_static_slice":
            m_src = float(req.get("M_source", 1.0) if req.get("M_source") is not None else 1.0)
            rec = H.evaluate_schwarzschild_static_slice(eng, _pick(req, "R_3"), m_src)
        elif op == "evaluate_coupled_adm_evolution_system":
            rec = H.evaluate_coupled_adm_evolution_system(
                eng, _pick(req, "res_kinematic_sym"), _pick(req, "res_extrinsic_sym"),
            )
        elif op == "evaluate_teukolsky_linearized_gravitational_wave":
            rec = H.evaluate_teukolsky_linearized_gravitational_wave(
                eng, _pick(req, "box_phi"), _pick(req, "V_prime_phi"),
            )
        elif op == "evaluate_maxwell_plasma_stress_divergence":
            rec = H.evaluate_maxwell_plasma_stress_divergence(eng, _pick(req, "cov_div_T_nu"))
        else:  # pragma: no cover
            raise KeyError(op)

        return _flatten_record(rec, include_raw=include_raw)

    try:
        if capture_warnings:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", H.SCROSelfCheckWarning)
                result = _run()
            caught_messages = [str(w.message) for w in caught]
        else:
            result = _run()
    finally:
        if destroy_after and op not in ("create_engine", "clone_engine"):
            _safe_destroy_engine(eng)

    response: Dict[str, Any] = {
        "ok": True,
        "op": op,
        "scheme": type(eng).__name__,
    }
    if eng_id is not None:
        response["engine_id"] = eng_id
    if capture_warnings:
        response["captured_warnings"] = caught_messages
    response.update(result)
    return response