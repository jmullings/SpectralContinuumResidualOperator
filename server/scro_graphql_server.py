#!/usr/bin/env python3
"""
Authenticated GraphQL server exposing ``scro_flat_interface`` & ``scro_harness``.

Features
--------
* 1-hour (3600s) HMAC-SHA256 Bearer tokens issued via ``POST /auth/token`` or
  the unauthenticated ``issueToken`` GraphQL mutation.
* Every other GraphQL query and mutation enforces a valid, unexpired Bearer token.
* Supports both nested JSON arrays and fast base64-encoded float64 buffers
  (``{"shape": [...], "data_b64": "..."}``) for 3D/4D tensors.

Run
---
    export SCRO_API_KEY="change-me-in-prod"
    export SCRO_TOKEN_SECRET="replace-with-32-byte-random-hex"
    uvicorn server.scro_graphql_server:app --host 127.0.0.1 --port 8000

Quick local dev mode (generates ephemeral dev credentials and prints them):
    SCRO_DEV_AUTH=1 python server/scro_graphql_server.py
"""
from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import importlib.util
import json
import os
import re
import secrets
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import strawberry
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from strawberry.asgi import GraphQL
from strawberry.permission import BasePermission
from strawberry.scalars import JSON
from strawberry.types import Info


# ==================================================================================================
# 1. Load sibling scro_flat_interface.py (and put package root on sys.path)
# ==================================================================================================

_SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SERVER_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)


def _load_flat_interface() -> Any:
    candidates = (
        os.path.join(_SERVER_DIR, "scro_flat_interface.py"),
        os.path.join(_ROOT_DIR, "scro_flat_interface.py"),
    )
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        raise FileNotFoundError(f"Cannot locate scro_flat_interface.py in {candidates}")
    # Reuse an already-loaded copy if the unified harness (or a test fixture) got
    # there first, so every caller shares one module and one ``_ENGINE_POOL``.
    module = _adopt_loaded(path, "scro_flat_call")
    if module is not None:
        return module
    name = "_scro_file_" + re.sub(r"\W", "_", os.path.abspath(path))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = sys.modules.get(name)
    if mod is None:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


def _adopt_loaded(path: str, attribute: str) -> Any:
    """Return an already-imported module for ``path``, or ``None``."""
    target = os.path.abspath(path)
    for mod in list(sys.modules.values()):
        if getattr(mod, "__file__", None) == target and hasattr(mod, attribute):
            return mod
    return None


FLAT = _load_flat_interface()


# ==================================================================================================
# 2. 1-Hour (3600s) HMAC-SHA256 Token Authority
# ==================================================================================================

TOKEN_TTL_SECONDS = 3600  # strictly 1 hour
_DEV_AUTH = os.environ.get("SCRO_DEV_AUTH", "0") == "1"

_TOKEN_SECRET_ENV = os.environ.get("SCRO_TOKEN_SECRET")
if _TOKEN_SECRET_ENV:
    _TOKEN_SECRET = _TOKEN_SECRET_ENV.encode("utf-8")
else:
    _TOKEN_SECRET = secrets.token_bytes(32)

_DEV_API_KEY: Optional[str] = None


def _load_configured_credentials() -> Tuple[Optional[str], Dict[str, str]]:
    global _DEV_API_KEY
    api_key = os.environ.get("SCRO_API_KEY")
    clients: Dict[str, str] = {}
    cid = os.environ.get("SCRO_CLIENT_ID")
    csec = os.environ.get("SCRO_CLIENT_SECRET")
    if cid and csec:
        clients[cid] = csec
    raw_json = os.environ.get("SCRO_CLIENT_CREDENTIALS")
    if raw_json:
        loaded = json.loads(raw_json)
        if isinstance(loaded, dict):
            clients.update({str(k): str(v) for k, v in loaded.items()})
    if not api_key and not clients and _DEV_AUTH:
        if _DEV_API_KEY is None:
            _DEV_API_KEY = f"dev_{secrets.token_urlsafe(24)}"
            print(f"[scro-auth] SCRO_DEV_AUTH=1 active; ephemeral API key: {_DEV_API_KEY}", flush=True)
        api_key = _DEV_API_KEY
    return api_key, clients


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _authenticate_client(
    api_key: Optional[str] = None,
    client_id: Optional[str] = None,
    client_secret: Optional[str] = None,
) -> Optional[str]:
    """Verify client credentials in constant time; return subject string or None."""
    configured_key, clients = _load_configured_credentials()
    if not configured_key and not clients:
        raise RuntimeError(
            "No auth credentials configured. Set SCRO_API_KEY (or SCRO_CLIENT_ID/SCRO_CLIENT_SECRET) "
            "or run with SCRO_DEV_AUTH=1 for local testing."
        )
    if api_key and configured_key and hmac.compare_digest(api_key, configured_key):
        return "api_key_client"
    if client_id and client_secret and client_id in clients:
        if hmac.compare_digest(client_secret, clients[client_id]):
            return client_id
    return None


def issue_1h_token(subject: str) -> Dict[str, Any]:
    """Mint a self-contained HS256 token expiring in exactly 3600 seconds (1 hour)."""
    now = int(time.time())
    exp = now + TOKEN_TTL_SECONDS
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": subject,
        "iss": "scro-graphql",
        "iat": now,
        "exp": exp,
        "jti": secrets.token_hex(16),
        "scope": ["scro:read", "scro:exec"],
    }
    h_b64 = _b64u_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    p_b64 = _b64u_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = _b64u_encode(hmac.new(_TOKEN_SECRET, signing_input, hashlib.sha256).digest())
    expires_utc = _dt.datetime.fromtimestamp(exp, tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "access_token": f"{h_b64}.{p_b64}.{sig}",
        "token_type": "Bearer",
        "expires_in": TOKEN_TTL_SECONDS,
        "expires_at_utc": expires_utc,
        "subject": subject,
    }


def verify_1h_token(token: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Verify signature and 1-hour expiry. Returns ``(claims, error_message)``."""
    parts = token.split(".")
    if len(parts) != 3:
        return None, "Malformed Bearer token"
    h_b64, p_b64, sig_b64 = parts
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    expected_sig = _b64u_encode(hmac.new(_TOKEN_SECRET, signing_input, hashlib.sha256).digest())
    if not hmac.compare_digest(sig_b64, expected_sig):
        return None, "Invalid token signature"
    try:
        payload = json.loads(_b64u_decode(p_b64).decode("utf-8"))
    except Exception:
        return None, "Corrupt token payload"
    exp = payload.get("exp")
    if not isinstance(exp, int):
        return None, "Token missing integer exp claim"
    if int(time.time()) >= exp:
        return None, "Token expired (1h TTL exceeded); pull a new token"
    return payload, None


# ==================================================================================================
# 3. Array Marshaling (JSON nested lists OR base64 float64 buffers)
# ==================================================================================================

_ARRAY_KEYS = {
    "f", "T", "G_munu", "T_munu", "R_alphabeta", "R_ab", "T_alphabeta", "T_ab",
    "g_alphabeta", "g_ab", "T_trace", "R_3", "R_3_static", "K_trace", "K_contract",
    "rho_adm", "div_K_i", "div_K", "grad_K_i", "grad_K", "j_adm_i", "j_adm",
    "dt_gamma_ij", "dt_gamma", "lie_beta_gamma_ij", "lie_beta_gamma", "alpha",
    "K_ij", "K", "dt_K_ij", "dt_K", "lie_beta_K_ij", "lie_beta_K",
    "D_cov_ij_alpha", "D_cov_alpha", "R_ij", "K_sq_ij", "K_sq", "S_ij",
    "gamma_ij", "gamma", "S_trace", "cov_div_T_nu", "cov_div_T", "lorentz_force_div",
    "Z4_vector", "Z4_vec", "box_phi", "box_h_plus", "V_prime_phi", "T_wave_source",
    "compact_gate", "radial_gate", "inner_residual", "plasma_dispersion_residual",
    "g_munu", "g", "dt_g", "dtt_g", "res_kinematic_sym", "res_gamma_sym",
    "res_extrinsic_sym", "res_K_sym", "phi", "dt2_phi", "E", "B", "J",
    # Canonical short keys from scro_harness_core.py
    "G", "Ric", "T_tr", "R3", "Ric3", "K_tr", "S", "S_tr", "j", "Z4",
    "div_T", "dV_phi", "gate", "inner", "kin", "ext",
}


def _decode_array(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, Mapping):
        if "data_b64" in value and "shape" in value:
            dtype = np.dtype(value.get("dtype", "float64"))
            buf = base64.b64decode(value["data_b64"])
            shape = tuple(int(s) for s in value["shape"])
            return np.frombuffer(buf, dtype=dtype).reshape(shape).copy()
        if "data" in value and "shape" in value:
            dtype = np.dtype(value.get("dtype", "float64"))
            shape = tuple(int(s) for s in value["shape"])
            return np.asarray(value["data"], dtype=dtype).reshape(shape)
    if isinstance(value, (list, tuple, int, float)) and not isinstance(value, bool):
        return np.asarray(value, dtype=np.float64)
    return value


def _encode_array(arr: np.ndarray, encoding: str = "list") -> Any:
    arr64 = np.ascontiguousarray(arr, dtype=np.float64)
    if encoding == "b64":
        return {
            "shape": list(arr64.shape),
            "dtype": "float64",
            "data_b64": base64.b64encode(arr64.tobytes()).decode("ascii"),
        }
    return arr64.tolist()


def _json_safe(obj: Any, array_encoding: str = "list") -> Any:
    if isinstance(obj, np.ndarray):
        return _encode_array(obj, encoding=array_encoding)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, array_encoding) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, array_encoding) for v in obj]
    return obj


def _prepare_flat_payload(params: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in params.items():
        if k in _ARRAY_KEYS and v is not None:
            out[k] = _decode_array(v)
        else:
            out[k] = v
    return out


# ==================================================================================================
# 4. GraphQL Context & 1h Token Permission Guard
# ==================================================================================================

@dataclass
class ScroContext:
    request: Request
    claims: Optional[Dict[str, Any]] = None
    auth_error: Optional[str] = None


class IsAuthenticated1hToken(BasePermission):
    message = "Unauthorized: valid 1h Bearer token required"

    def has_permission(self, source: Any, info: Info, **kwargs: Any) -> bool:
        ctx: ScroContext = info.context
        if ctx.claims is not None:
            return True
        if ctx.auth_error:
            self.message = f"Unauthorized: {ctx.auth_error}"
        return False


class AuthenticatedGraphQL(GraphQL):
    async def get_context(self, request: Request, response: Response) -> ScroContext:
        auth_header = request.headers.get("authorization", "")
        if not auth_header:
            return ScroContext(request=request, auth_error="missing Authorization: Bearer <token> header")
        parts = auth_header.split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return ScroContext(request=request, auth_error="Authorization header must use Bearer scheme")
        claims, err = verify_1h_token(parts[1].strip())
        return ScroContext(request=request, claims=claims, auth_error=err)


# ==================================================================================================
# 5. GraphQL Schema Types
# ==================================================================================================

@strawberry.type
class TokenPayload:
    access_token: str
    token_type: str
    expires_in: int
    expires_at_utc: str
    subject: str


@strawberry.type
class ResidualRecordType:
    operator_id: str
    sector: str
    expression: str
    mean_abs_residual: float
    rms_residual: float
    max_abs_residual: float
    units: str
    status: str
    latent_entropy_nats: float
    latent_hs_norm: float
    latent_operator_token: str
    metadata: JSON


@strawberry.type
class EngineInfo:
    engine_id: Optional[str]
    scheme: str
    dx: float


@strawberry.type
class LatentComparison:
    bures_distance: float
    uhlmann_fidelity: float
    raw: JSON


@strawberry.type
class DiffArrayResult:
    op: str
    scheme: str
    shape: List[int]
    dtype: str
    array: JSON


@strawberry.type
class AbiInfo:
    abi_version: int
    expected: int
    library_path: str
    symbols: List[str]


@strawberry.type
class LicenceStatus:
    expired: bool
    expires_utc: str
    expired_message: str


@strawberry.type
class OperationSpecType:
    name: str
    required: List[str]
    optional: List[str]


@strawberry.type
class FlatCallResult:
    ok: bool
    op: str
    scheme: Optional[str]
    engine_id: Optional[str]
    record: Optional[ResidualRecordType]
    data: JSON


def _to_record_type(res: Mapping[str, Any]) -> ResidualRecordType:
    return ResidualRecordType(
        operator_id=str(res["operator_id"]),
        sector=str(res["sector"]),
        expression=str(res["expression"]),
        mean_abs_residual=float(res["mean_abs_residual"]),
        rms_residual=float(res["rms_residual"]),
        max_abs_residual=float(res["max_abs_residual"]),
        units=str(res["units"]),
        status=str(res["status"]),
        latent_entropy_nats=float(res["latent_entropy_nats"]),
        latent_hs_norm=float(res["latent_hs_norm"]),
        latent_operator_token=str(res["latent_operator_token"]),
        metadata=_json_safe(res.get("metadata", {})),
    )


def _call_record(op: str, payload: Mapping[str, Any]) -> ResidualRecordType:
    res = FLAT.scro_flat_call(_prepare_flat_payload({"op": op, **payload}))
    return _to_record_type(res)


# ==================================================================================================
# 6. Queries & Mutations
# ==================================================================================================

@strawberry.type
class Query:
    @strawberry.field(permission_classes=[IsAuthenticated1hToken])
    def abi_info(self) -> AbiInfo:
        abi = FLAT.scro_flat_call(op="abi_version")
        lib = FLAT.scro_flat_call(op="find_library")
        syms = FLAT.scro_flat_call(op="published_symbols")
        return AbiInfo(
            abi_version=int(abi["abi_version"]),
            expected=int(abi["expected"]),
            library_path=str(lib["library_path"]),
            symbols=list(syms["symbols"]),
        )

    @strawberry.field(permission_classes=[IsAuthenticated1hToken])
    def licence_status(self, today: Optional[str] = None) -> LicenceStatus:
        res = FLAT.scro_flat_call(op="licence_is_expired", today=today)
        return LicenceStatus(
            expired=bool(res["expired"]),
            expires_utc=str(res["expires_utc"]),
            expired_message=str(res["expired_message"]),
        )

    @strawberry.field(permission_classes=[IsAuthenticated1hToken])
    def operations(self) -> List[OperationSpecType]:
        return [
            OperationSpecType(
                name=name,
                required=list(spec["required"]),
                optional=list(spec["optional"]),
            )
            for name, spec in sorted(FLAT.OPERATION_SPECS.items())
        ]

    @strawberry.field(permission_classes=[IsAuthenticated1hToken])
    def flat_template(self) -> JSON:
        return {k: _json_safe(v) for k, v in FLAT.FLAT_REQUEST_TEMPLATE.items()}

    @strawberry.field(permission_classes=[IsAuthenticated1hToken])
    def engine_grid_spacing(
        self,
        engine_id: Optional[str] = None,
        scheme: str = "StandardGridSCRO",
        dx: float = 0.1,
    ) -> float:
        res = FLAT.scro_flat_call(op="get_grid_spacing", engine_id=engine_id, scheme=scheme, dx=dx)
        return float(res["dx"])

    @strawberry.field(permission_classes=[IsAuthenticated1hToken])
    def compare_latent_states(
        self, token_a: str, token_b: str, engine_id: str
    ) -> LatentComparison:
        res = FLAT.scro_flat_call(
            op="compare_latent_states",
            engine_id=engine_id,
            token_a=token_a,
            token_b=token_b,
        )
        return LatentComparison(
            bures_distance=float(res["bures_distance"]),
            uhlmann_fidelity=float(res.get("uhlmann_fidelity", 0.0)),
            raw=_json_safe(res),
        )

    @strawberry.field(permission_classes=[IsAuthenticated1hToken])
    def run_self_check(
        self,
        engine_id: Optional[str] = None,
        scheme: str = "StandardGridSCRO",
        dx: float = 0.1,
        verbose: bool = True,
    ) -> JSON:
        res = FLAT.scro_flat_call(
            op="run_self_check", engine_id=engine_id, scheme=scheme, dx=dx, verbose=verbose
        )
        return _json_safe(res)


@strawberry.type
class Mutation:
    # Unauthenticated: clients call this (or POST /auth/token) first to pull a 1h token.
    @strawberry.mutation
    def issue_token(
        self,
        api_key: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
    ) -> TokenPayload:
        subject = _authenticate_client(api_key=api_key, client_id=client_id, client_secret=client_secret)
        if subject is None:
            raise PermissionError("Invalid client credentials")
        tok = issue_1h_token(subject)
        return TokenPayload(**tok)

    # --- Engine lifecycle ---
    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def create_engine(
        self,
        engine_id: Optional[str] = None,
        scheme: str = "StandardGridSCRO",
        dx: float = 0.1,
        target_dim: int = 9,
        emit_self_check_warnings: bool = False,
        registry_max: int = 512,
    ) -> EngineInfo:
        eid = engine_id or f"eng_{secrets.token_hex(8)}"
        res = FLAT.scro_flat_call(
            op="create_engine",
            engine_id=eid,
            scheme=scheme,
            dx=dx,
            target_dim=target_dim,
            emit_self_check_warnings=emit_self_check_warnings,
            registry_max=registry_max,
        )
        return EngineInfo(engine_id=res.get("engine_id"), scheme=str(res["scheme"]), dx=float(res["dx"]))

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def clone_engine(self, engine_id: str) -> EngineInfo:
        res = FLAT.scro_flat_call(op="clone_engine", engine_id=engine_id)
        return EngineInfo(engine_id=res.get("engine_id"), scheme=str(res["scheme"]), dx=float(res["dx"]))

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def destroy_engine(self, engine_id: str) -> bool:
        res = FLAT.scro_flat_call(op="destroy_engine", engine_id=engine_id)
        return bool(res["destroyed"])

    # --- Universal flat dispatcher (all 60+ scro_flat_interface operations) ---
    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def call_flat(
        self,
        op: str,
        params: Optional[JSON] = None,
        engine_id: Optional[str] = None,
        scheme: Optional[str] = None,
        dx: Optional[JSON] = None,
        array_encoding: str = "list",
    ) -> FlatCallResult:
        req: Dict[str, Any] = dict(params or {})
        req["op"] = op
        if engine_id is not None:
            req["engine_id"] = engine_id
        if scheme is not None:
            req["scheme"] = scheme
        if dx is not None:
            req["dx"] = dx
        res = FLAT.scro_flat_call(_prepare_flat_payload(req))
        rec = _to_record_type(res) if "operator_id" in res else None
        return FlatCallResult(
            ok=bool(res.get("ok", True)),
            op=str(res.get("op", op)),
            scheme=res.get("scheme"),
            engine_id=res.get("engine_id"),
            record=rec,
            data=_json_safe(res, array_encoding=array_encoding),
        )

    # --- Typed SWI operator mutations (OP_01 .. OP_11, OP_14) ---
    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op01_einstein_field(
        self, G_munu: JSON, T_munu: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_01_einstein_field", {
            "G_munu": G_munu, "T_munu": T_munu, "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op02_trace_reversed_ricci(
        self, R_alphabeta: JSON, T_alphabeta: JSON, g_alphabeta: JSON, T_trace: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_02_trace_reversed_ricci", {
            "R_alphabeta": R_alphabeta, "T_alphabeta": T_alphabeta,
            "g_alphabeta": g_alphabeta, "T_trace": T_trace,
            "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op03_adm_hamiltonian_constraint(
        self, R_3: JSON, K_trace: JSON, K_contract: JSON, rho_adm: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_03_adm_hamiltonian_constraint", {
            "R_3": R_3, "K_trace": K_trace, "K_contract": K_contract, "rho_adm": rho_adm,
            "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op04_adm_momentum_constraint(
        self, div_K_i: JSON, grad_K_i: JSON, j_adm_i: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_04_adm_momentum_constraint", {
            "div_K_i": div_K_i, "grad_K_i": grad_K_i, "j_adm_i": j_adm_i,
            "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op05_adm_kinematic_evolution(
        self, dt_gamma_ij: JSON, lie_beta_gamma_ij: JSON, alpha: JSON, K_ij: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_05_adm_kinematic_evolution", {
            "dt_gamma_ij": dt_gamma_ij, "lie_beta_gamma_ij": lie_beta_gamma_ij,
            "alpha": alpha, "K_ij": K_ij, "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op06_adm_extrinsic_evolution(
        self, dt_K_ij: JSON, lie_beta_K_ij: JSON, D_cov_ij_alpha: JSON, alpha: JSON,
        R_ij: JSON, K_sq_ij: JSON, K_trace: JSON, K_ij: JSON, S_ij: JSON,
        gamma_ij: JSON, S_trace: JSON, rho_adm: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_06_adm_extrinsic_evolution", {
            "dt_K_ij": dt_K_ij, "lie_beta_K_ij": lie_beta_K_ij, "D_cov_ij_alpha": D_cov_ij_alpha,
            "alpha": alpha, "R_ij": R_ij, "K_sq_ij": K_sq_ij, "K_trace": K_trace,
            "K_ij": K_ij, "S_ij": S_ij, "gamma_ij": gamma_ij, "S_trace": S_trace,
            "rho_adm": rho_adm, "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op07_stress_energy_conservation(
        self, cov_div_T_nu: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_07_stress_energy_conservation", {
            "cov_div_T_nu": cov_div_T_nu, "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op08_z4_auxiliary_constraint(
        self, Z4_vector: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_08_z4_auxiliary_constraint", {
            "Z4_vector": Z4_vector, "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op09_matter_euler_lagrange(
        self, box_phi: JSON, V_prime_phi: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_09_matter_euler_lagrange", {
            "box_phi": box_phi, "V_prime_phi": V_prime_phi,
            "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op10_boundary_localized_residual(
        self, compact_gate: JSON, inner_residual: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_10_boundary_localized_residual", {
            "compact_gate": compact_gate, "inner_residual": inner_residual,
            "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op11_curvature_4d_residual(
        self,
        g_munu: JSON,
        T_munu: Optional[JSON] = None,
        dx: Optional[JSON] = None,
        dt_g: Optional[JSON] = None,
        dtt_g: Optional[JSON] = None,
        boundary: str = "periodic",
        method: str = "direct",
        engine_id: Optional[str] = None,
        scheme: str = "StandardGridSCRO",
    ) -> ResidualRecordType:
        return _call_record("swi_op_11_curvature_4d_residual", {
            "g_munu": g_munu, "T_munu": T_munu, "dx": dx,
            "dt_g": dt_g, "dtt_g": dtt_g, "boundary": boundary, "method": method,
            "engine_id": engine_id, "scheme": scheme,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def op14_coupled_adm_block_union(
        self, res_kinematic_sym: JSON, res_extrinsic_sym: JSON,
        engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO", dx: float = 0.1,
    ) -> ResidualRecordType:
        return _call_record("swi_op_coupled_adm_block_union", {
            "res_kinematic_sym": res_kinematic_sym, "res_extrinsic_sym": res_extrinsic_sym,
            "engine_id": engine_id, "scheme": scheme, "dx": dx,
        })

    # --- Raw-field & differential tool mutations ---
    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def evaluate_hamiltonian_from_fields(
        self, gamma: JSON, K: JSON, rho_adm: Optional[JSON] = None,
        dx: Optional[float] = None, engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO",
    ) -> ResidualRecordType:
        return _call_record("evaluate_hamiltonian_from_fields", {
            "gamma": gamma, "K": K, "rho_adm": rho_adm,
            "dx": dx, "engine_id": engine_id, "scheme": scheme,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def evaluate_momentum_from_fields(
        self, gamma: JSON, K: JSON, j_adm: Optional[JSON] = None,
        dx: Optional[float] = None, engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO",
    ) -> ResidualRecordType:
        return _call_record("evaluate_momentum_from_fields", {
            "gamma": gamma, "K": K, "j_adm_i": j_adm,
            "dx": dx, "engine_id": engine_id, "scheme": scheme,
        })

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def evaluate_adm_system_from_fields(
        self, gamma: JSON, K: JSON, alpha: JSON, rho_adm: Optional[JSON] = None,
        dx: Optional[float] = None, engine_id: Optional[str] = None, scheme: str = "StandardGridSCRO",
    ) -> JSON:
        res = FLAT.scro_flat_call(_prepare_flat_payload({
            "op": "evaluate_adm_system_from_fields",
            "gamma": gamma, "K": K, "alpha": alpha, "rho_adm": rho_adm,
            "dx": dx, "engine_id": engine_id, "scheme": scheme,
        }))
        return _json_safe(res)

    @strawberry.mutation(permission_classes=[IsAuthenticated1hToken])
    def diff_tool(
        self,
        op: str,
        f: Optional[JSON] = None,
        axis: int = 0,
        gamma: Optional[JSON] = None,
        T: Optional[JSON] = None,
        alpha: Optional[JSON] = None,
        dx: Optional[float] = None,
        engine_id: Optional[str] = None,
        scheme: str = "StandardGridSCRO",
        array_encoding: str = "list",
    ) -> DiffArrayResult:
        res = FLAT.scro_flat_call(_prepare_flat_payload({
            "op": op, "f": f, "axis": axis, "gamma": gamma, "T": T, "alpha": alpha,
            "dx": dx, "engine_id": engine_id, "scheme": scheme,
        }))
        return DiffArrayResult(
            op=str(res["op"]),
            scheme=str(res["scheme"]),
            shape=list(res["shape"]),
            dtype=str(res["dtype"]),
            array=_encode_array(res["array"], encoding=array_encoding),
        )


schema = strawberry.Schema(query=Query, mutation=Mutation)


# ==================================================================================================
# 7. HTTP Token Endpoint (/auth/token) + ASGI App
# ==================================================================================================

async def auth_token_endpoint(request: Request) -> JSONResponse:
    """Issue a 1-hour Bearer token from JSON or OAuth2 client_credentials form input."""
    ctype = request.headers.get("content-type", "")
    api_key: Optional[str] = None
    client_id: Optional[str] = None
    client_secret: Optional[str] = None
    if "application/x-www-form-urlencoded" in ctype:
        form = await request.form()
        api_key = form.get("api_key")  # type: ignore[assignment]
        client_id = form.get("client_id")  # type: ignore[assignment]
        client_secret = form.get("client_secret")  # type: ignore[assignment]
    else:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid_request", "detail": "JSON body required"}, status_code=400)
        api_key = body.get("api_key")
        client_id = body.get("client_id")
        client_secret = body.get("client_secret")

    try:
        subject = _authenticate_client(api_key=api_key, client_id=client_id, client_secret=client_secret)
    except RuntimeError as exc:
        return JSONResponse({"error": "server_misconfigured", "detail": str(exc)}, status_code=503)
    if subject is None:
        return JSONResponse({"error": "invalid_client", "detail": "Invalid credentials"}, status_code=401)
    return JSONResponse(issue_1h_token(subject), status_code=200)


async def health_endpoint(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "auth_ttl_seconds": TOKEN_TTL_SECONDS})


graphql_app = AuthenticatedGraphQL(
    schema,
    graphql_ide="graphiql" if os.environ.get("SCRO_GRAPHIQL", "1") == "1" else None,
)

app = Starlette(
    routes=[
        Route("/health", health_endpoint, methods=["GET"]),
        Route("/auth/token", auth_token_endpoint, methods=["POST"]),
        Route("/graphql", graphql_app, methods=["GET", "POST"]),
    ]
)


if __name__ == "__main__":
    import uvicorn

    _load_configured_credentials()
    uvicorn.run(
        app,
        host=os.environ.get("SCRO_HOST", "127.0.0.1"),
        port=int(os.environ.get("SCRO_PORT", "8000")),
    )