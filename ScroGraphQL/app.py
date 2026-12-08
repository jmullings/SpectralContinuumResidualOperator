#!/usr/bin/env python3
"""
Flask + Strawberry GraphQL WSGI entrypoint for AWS Lambda (serverless-wsgi).

Domain: https://scro.betaprecision.com
Auth:   1-hour (3600s) HS256 Bearer token via POST /auth/token or mutation issueToken
Limit:  Max 100 items per 30-second sliding window (enforced per subject/IP)
"""
from __future__ import annotations

import os
import sys
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

from flask import Flask, Response, jsonify, make_response, request
from graphql import OperationDefinitionNode, parse

_HERE = os.path.dirname(os.path.abspath(__file__))
# In the Lambda bundle ``server/`` sits beside this file; in the repo it sits one
# level up (beside ``scro_harness.py``). Put whichever root owns ``server/`` on
# sys.path so a single checkout works for both ``serverless wsgi serve`` and AWS.
_REPO_ROOT = os.path.dirname(_HERE)
for _root in (_HERE, _REPO_ROOT):
    if os.path.isdir(os.path.join(_root, "server")) and _root not in sys.path:
        sys.path.insert(0, _root)

from server.scro_graphql_server import (  # noqa: E402
    TOKEN_TTL_SECONDS,
    ScroContext,
    _authenticate_client,
    _load_configured_credentials,
    issue_1h_token,
    schema,
    verify_1h_token,
)

# ==================================================================================================
# 1. Domain, CORS & 30s / 100-item Burst Rate Limiter
# ==================================================================================================

SCRO_DOMAIN = os.environ.get("SCRO_DOMAIN", "https://scro.betaprecision.com").rstrip("/")
ALLOWED_ORIGINS = {
    o.strip().rstrip("/")
    for o in os.environ.get("SCRO_ALLOWED_ORIGINS", SCRO_DOMAIN).split(",")
    if o.strip()
}
RATE_LIMIT_MAX_ITEMS = int(os.environ.get("SCRO_RATE_LIMIT_MAX_ITEMS", "100"))
RATE_LIMIT_WINDOW_SEC = float(os.environ.get("SCRO_RATE_LIMIT_WINDOW_SEC", "30"))


class SlidingWindowItemLimiter:
    """Thread-safe 30s / 100-item burst limiter (counts batched/aliased GraphQL items)."""

    def __init__(self, max_items: int = 100, window_seconds: float = 30.0) -> None:
        self.max_items = max_items
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[Tuple[float, int]]] = {}

    def consume(self, key: str, items: int) -> Tuple[bool, int, float]:
        """Attempt to consume ``items`` from ``key``'s window.

        Returns ``(allowed, remaining_items, retry_after_seconds)``.
        """
        if items <= 0:
            items = 1
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._buckets.setdefault(key, deque())
            while q and q[0][0] <= cutoff:
                q.popleft()
            used = sum(cnt for _, cnt in q)
            if used + items > self.max_items:
                retry_after = max(
                    0.1,
                    (q[0][0] + self.window_seconds - now) if q else self.window_seconds,
                )
                return False, max(0, self.max_items - used), retry_after
            q.append((now, items))
            # Prune expired/empty buckets so distinct keys cannot grow without bound.
            if len(self._buckets) > 1:
                stale = [
                    k for k, dq in self._buckets.items()
                    if k != key and (not dq or dq[-1][0] <= cutoff)
                ]
                for k in stale[:64]:
                    del self._buckets[k]
            return True, self.max_items - (used + items), 0.0


_LIMITER = SlidingWindowItemLimiter(
    max_items=RATE_LIMIT_MAX_ITEMS,
    window_seconds=RATE_LIMIT_WINDOW_SEC,
)


def _client_ip() -> str:
    fwd = request.headers.get("X-Forwarded-For", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.remote_addr or "unknown"


def _build_context() -> ScroContext:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header:
        return ScroContext(request=request, auth_error="missing Authorization: Bearer <token> header")
    parts = auth_header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return ScroContext(request=request, auth_error="Authorization header must use Bearer scheme")
    claims, err = verify_1h_token(parts[1].strip())
    return ScroContext(request=request, claims=claims, auth_error=err)


def _count_graphql_items(payload: Any) -> int:
    """Count root operations/aliases (plus batched calls) so 100-item limit cannot be bypassed."""
    if isinstance(payload, list):
        return sum(_count_graphql_items(item) for item in payload)
    if not isinstance(payload, dict):
        return 1
    query = payload.get("query")
    if not isinstance(query, str) or not query.strip():
        return 1
    op_name = payload.get("operationName")
    try:
        doc = parse(query)
        total = 0
        for defn in doc.definitions:
            if isinstance(defn, OperationDefinitionNode):
                if op_name and defn.name and defn.name.value != op_name:
                    continue
                total += max(1, len(defn.selection_set.selections))
        return max(1, total)
    except Exception:
        return 1


def _rate_limit_key(ctx: Optional[ScroContext]) -> str:
    if ctx is not None and ctx.claims and ctx.claims.get("sub"):
        return f"sub:{ctx.claims['sub']}:{_client_ip()}"
    return f"ip:{_client_ip()}"


def _rate_limited_response(remaining: int, retry_after: float) -> Tuple[Response, int]:
    resp = make_response(
        jsonify({
            "error": "rate_limit_exceeded",
            "detail": (
                f"Exceeded max {RATE_LIMIT_MAX_ITEMS} items per "
                f"{int(RATE_LIMIT_WINDOW_SEC)}s burst."
            ),
            "retry_after_seconds": round(retry_after, 2),
        }),
        429,
    )
    resp.headers["Retry-After"] = str(int(retry_after) + 1)
    resp.headers["X-RateLimit-Limit"] = str(RATE_LIMIT_MAX_ITEMS)
    resp.headers["X-RateLimit-Window"] = str(int(RATE_LIMIT_WINDOW_SEC))
    resp.headers["X-RateLimit-Remaining"] = str(remaining)
    return resp, 429


# ==================================================================================================
# 2. Flask App & CORS
# ==================================================================================================

app = Flask(__name__)
# Keep bodies under API Gateway's 10 MB integration limit.
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024


@app.errorhandler(413)
def payload_too_large(_e: Any) -> Tuple[Response, int]:
    return make_response(
        jsonify(error="payload_too_large", detail="Max request size is 8 MB"), 413
    )


@app.after_request
def _apply_cors(resp: Response) -> Response:
    origin = request.headers.get("Origin", "").rstrip("/")
    if origin and origin in ALLOWED_ORIGINS:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


@app.route("/health", methods=["GET"])
def health() -> Response:
    return jsonify({
        "status": "ok",
        "domain": SCRO_DOMAIN,
        "auth_ttl_seconds": TOKEN_TTL_SECONDS,
        "rate_limit": {
            "max_items": RATE_LIMIT_MAX_ITEMS,
            "window_seconds": int(RATE_LIMIT_WINDOW_SEC),
        },
    })


@app.route("/auth/token", methods=["POST", "OPTIONS"])
def auth_token() -> Tuple[Response, int]:
    if request.method == "OPTIONS":
        return make_response("", 204), 204

    allowed, remaining, retry_after = _LIMITER.consume(f"auth:{_client_ip()}", 1)
    if not allowed:
        return _rate_limited_response(remaining, retry_after)

    body: Dict[str, Any] = request.get_json(silent=True) or request.form.to_dict() or {}
    try:
        subject = _authenticate_client(
            api_key=body.get("api_key"),
            client_id=body.get("client_id"),
            client_secret=body.get("client_secret"),
        )
    except RuntimeError as exc:
        return jsonify({"error": "server_misconfigured", "detail": str(exc)}), 503
    if subject is None:
        return jsonify({"error": "invalid_client", "detail": "Invalid credentials"}), 401

    tok = issue_1h_token(subject)
    resp = make_response(jsonify(tok), 200)
    resp.headers["X-RateLimit-Limit"] = str(RATE_LIMIT_MAX_ITEMS)
    resp.headers["X-RateLimit-Remaining"] = str(remaining)
    return resp, 200


@app.route("/graphql", methods=["POST", "OPTIONS"])
def graphql_endpoint() -> Tuple[Response, int]:
    if request.method == "OPTIONS":
        return make_response("", 204), 204

    # A caller that supplies credentials must present valid ones: never silently
    # downgrade a bad token to an anonymous 200 response.
    raw_auth = request.headers.get("Authorization")
    ctx = _build_context()
    if raw_auth and ctx.claims is None:
        resp = make_response(
            jsonify({"errors": [{"message": f"Unauthorized: {ctx.auth_error}"}]}), 401
        )
        resp.headers["WWW-Authenticate"] = 'Bearer error="invalid_token"'
        return resp, 401

    payload = request.get_json(silent=True)
    is_valid_single = (
        isinstance(payload, dict)
        and isinstance(payload.get("query"), str)
        and bool(payload["query"].strip())
    )
    is_valid_batch = (
        isinstance(payload, list)
        and 1 <= len(payload) <= RATE_LIMIT_MAX_ITEMS
        and all(isinstance(i, dict) and isinstance(i.get("query"), str) for i in payload)
    )
    if not (is_valid_single or is_valid_batch):
        return jsonify({
            "errors": [{"message": (
                "JSON object with non-empty 'query' string, or a non-empty list "
                f"of at most {RATE_LIMIT_MAX_ITEMS} such objects, is required"
            )}]
        }), 400

    item_count = _count_graphql_items(payload)
    # Reject oversized single bursts outright rather than waiting for the window to fill.
    if item_count > RATE_LIMIT_MAX_ITEMS:
        return _rate_limited_response(0, RATE_LIMIT_WINDOW_SEC)

    allowed, remaining, retry_after = _LIMITER.consume(_rate_limit_key(ctx), item_count)
    if not allowed:
        return _rate_limited_response(remaining, retry_after)

    def _exec_one(item: Any) -> Dict[str, Any]:
        if not isinstance(item, dict) or not item.get("query"):
            return {"errors": [{"message": "Each GraphQL request requires a 'query' string"}]}
        res = schema.execute_sync(
            item["query"],
            variable_values=item.get("variables"),
            operation_name=item.get("operationName"),
            context_value=ctx,
        )
        out: Dict[str, Any] = {"data": res.data}
        if res.errors:
            out["errors"] = [err.formatted for err in res.errors]
        return out

    body: Any = [_exec_one(item) for item in payload] if isinstance(payload, list) else _exec_one(payload)

    resp = make_response(jsonify(body), 200)
    resp.headers["X-RateLimit-Limit"] = str(RATE_LIMIT_MAX_ITEMS)
    resp.headers["X-RateLimit-Remaining"] = str(remaining)
    return resp, 200


@app.route("/", methods=["GET"])
def root() -> Response:
    return jsonify({
        "service": "ScroGraphQL",
        "domain": SCRO_DOMAIN,
        "endpoints": {
            "health": "/health",
            "token": "/auth/token",
            "graphql": "/graphql",
        },
    })


@app.errorhandler(404)
def resource_not_found(e: Any) -> Response:
    return make_response(jsonify(error="Not found!"), 404)


if __name__ == "__main__":
    _load_configured_credentials()
    app.run(
        host=os.environ.get("SCRO_HOST", "127.0.0.1"),
        port=int(os.environ.get("SCRO_PORT", "8000")),
    )
