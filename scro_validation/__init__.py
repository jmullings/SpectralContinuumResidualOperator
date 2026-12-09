"""Shared fixtures for the SCRO binary validation suite.

``scro.rs`` has been removed: the folder now ships only the compiled image
(the host SCRO artefact) plus the thin FFI harness.  Every assertion here therefore
validates the *binary through its published C ABI*, never the (now absent)
source.  The harness is used only as a transport -- the proprietary HSO/SWI
operator maths stays inside the dylib.

The four suites divide as:

``historical_validation``   the frozen Python SDK contract the Rust port was
                            required to reproduce, plus binary integrity
``present_validation``      the current OpenAI-paper operator set
``independent_validation``  everything not covered by the above
``dahlberg_plasma_validation``
                            external-reference benchmark: a protocol published
                            independently of this repository (Dahlberg, 2026)
``literature_crossvalidation``
                            bidirectional ported literature benchmarks (Babiuc,
                            Teukolsky, Bona, TOV, Dahlberg, Pretorius): each case
                            asserts both that the engine reproduces the published
                            result and that it rejects a deliberately wrong one
``symbolic_equations``      exact SymPy algebra of the equations typeset in
                            ``docs/main.tex`` (stencils, safe RMS, ADM
                            kinematic/extrinsic blocks and their cross-Jacobian)
``engine_agreement``        the three schemes against a closed-form Ricci tensor
                            written out in the test file itself: no engine, no
                            harness helper and no FFT contributes to the
                            reference, so an error shared by all three cannot
                            hide in it
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import sys
from collections.abc import Sequence
from typing import Any, Dict, Tuple, cast

import numpy as np

SCRO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCRO_DIR not in sys.path:
    sys.path.insert(0, SCRO_DIR)

import scro_harness as SCRO  # noqa: E402

__all__ = [
    "SCRO", "SCRO_DIR", "EXPECTED_ABI_VERSION", "EXPECTED_SYMBOLS", "library",
    "symmetric3", "symmetric4", "flat_metric", "record_dict",
    "AbiError", "GATE_KEYS", "GATE_STATUSES", "assert_gate_schema", "jsonable",
]


#: Re-exported, not redefined: ``scro_harness`` raises this class, so a caller that
#: imports it from here and a caller that imports it from the harness must catch the
#: *same* exception type.
AbiError = SCRO.AbiError


#: The exact key set of a gate record (``additionalProperties: false``).
GATE_KEYS = frozenset({"status", "detail", "metrics", "thresholds", "evidence"})

#: Every ``status`` a gate record may carry.
GATE_STATUSES = frozenset({"PASS", "FAIL", "NOT_ASSESSED", "PROVISIONAL", "KNOWN GAP"})


def assert_gate_schema(gate: Any, name: str = "<gate>") -> None:
    """Assert ``gate`` is a well-formed 5-key gate record.

    Every emitted gate record passes through here before it reaches a certificate, so a
    malformed record fails at its origin rather than after it has been written to disk.
    """
    if not isinstance(gate, dict):
        raise AssertionError(f"{name}: gate record must be a dict, got {type(gate).__name__}")
    if set(gate) != GATE_KEYS:
        raise AssertionError(
            f"{name}: gate record keys drifted; "
            f"missing={sorted(GATE_KEYS - set(gate))}, unexpected={sorted(set(gate) - GATE_KEYS)}"
        )
    if gate["status"] not in GATE_STATUSES:
        raise AssertionError(
            f"{name}: status {gate['status']!r} not in {sorted(GATE_STATUSES)}"
        )
    if not isinstance(gate["detail"], str):
        raise AssertionError(f"{name}: detail must be a string")
    for key in ("metrics", "thresholds", "evidence"):
        if not isinstance(gate[key], dict):
            raise AssertionError(f"{name}: {key} must be a dict, got {type(gate[key]).__name__}")


def jsonable(obj: Any) -> Any:
    """Deep-copy ``obj`` into RFC-8259 JSON data, mapping every non-finite float to ``None``.

    ``json.dumps(..., allow_nan=False)`` refuses NaN/Infinity, but a residual of ``nan`` is a
    real measurement outcome.  Scrubbing to ``None`` (JSON ``null``) keeps the document valid
    while preserving the distinction between "measured as non-finite" and "absent".
    """
    if isinstance(obj, dict):
        return {(str(k)): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.ravel().tolist()]
    if isinstance(obj, str) or obj is None:
        return obj
    if hasattr(obj, "item"):  # remaining numpy scalars
        return jsonable(obj.item())
    raise TypeError(f"jsonable: {type(obj).__name__} is not JSON-serialisable")

# ---- the published ABI, frozen at version 1 ------------------------------------------
EXPECTED_ABI_VERSION = 1

# Every symbol the image is permitted to export.  Anything else risks leaking the
# proprietary latent workspace.
EXPECTED_SYMBOLS = {
    "scro_abi_version", "scro_array_copy", "scro_array_free", "scro_array_ndim",
    "scro_array_shape", "scro_compare_latent_states", "scro_diff_tool",
    "scro_engine_clone", "scro_engine_free", "scro_engine_grid_spacing",
    "scro_engine_new", "scro_free_string", "scro_last_error_code",
    "scro_last_error_message", "scro_licence_is_expired", "scro_run_self_check",
    "scro_swi_op", "scro_swi_op_11",
}


def library() -> ctypes.CDLL:
    try:
        return SCRO._lib()
    except OSError:  # pragma: no cover - only on a checkout without the image
        SCRO._build_library(SCRO_DIR)
        return SCRO._lib()


# ---- array builders shared by several suites -----------------------------------------

def symmetric4(shape: Sequence[int], seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """A symmetric 4x4 spacetime tensor field and its trace."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(4, 4) + tuple(shape))
    T = 0.5 * (raw + np.swapaxes(raw, 0, 1))
    tr = np.trace(np.moveaxis(T, (0, 1), (-2, -1)), axis1=-2, axis2=-1)
    return T, tr


def symmetric3(shape: Sequence[int], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(3, 3) + tuple(shape))
    return 0.5 * (raw + np.swapaxes(raw, 0, 1))


def flat_metric(shape: Sequence[int]) -> np.ndarray:
    g = np.zeros((3, 3) + tuple(shape))
    for i in range(3):
        g[i, i] = 1.0
    return g


def record_dict(rec: Any) -> Dict[str, Any]:
    """The wire form a caller would actually persist."""
    return cast(Dict[str, Any], json.loads(json.dumps({k: v for k, v in vars(rec).items()})))
