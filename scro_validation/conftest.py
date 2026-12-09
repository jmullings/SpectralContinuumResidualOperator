"""Session-scoped fixtures for the SCRO binary validation suites.

``session_harness`` / ``harness`` are the preferred front door:
``scro_harness.SCROHarness`` wraps the SUT (``scro_harness`` ->
the host SCRO artefact) and records every call into a ``RequirementLedger``.

``lib`` and ``engine`` are retained as thin derived fixtures so the suites that
have not migrated yet keep working unchanged while migration proceeds.
"""
from __future__ import annotations

from typing import Any, Generator, Optional

import ctypes
import json
import os

import pytest

from . import SCRO, library

from scro_harness import (
    SCROHarness,
)

def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--scro-transport",
        action="store",
        default=os.environ.get("SCRO_TRANSPORT", "direct"),
        choices=("direct", "flat", "both"),
        help="Transport used by SCROHarness: direct API, flat dict, or both (asserts parity).",
    )

@pytest.fixture(scope="session")
def lib() -> ctypes.CDLL:
    return library()

@pytest.fixture(scope="session")
def session_harness(pytestconfig: pytest.Config) -> Generator[SCROHarness]:
    """One harness for the whole run, so the ledger spans every suite."""
    harness = _session_harness_for(pytestconfig)
    try:
        yield harness
    finally:
        _emit_requirements(harness)
        harness.close()
        pytestconfig._scro_ledger_harness = None  # type: ignore[attr-defined]


def _session_harness_for(pytestconfig: pytest.Config) -> SCROHarness:
    """Return the run-wide harness, creating it if no fixture has asked for it yet.

    Fixtures are lazy: a suite that owns its own harness (``test_ADM_validation``) would never
    instantiate ``session_harness``, so its ledger would have nowhere to fold into and its
    operators would be reported as unexercised.  Folding must therefore be able to create the
    session harness on demand.
    """
    harness: Optional[SCROHarness] = getattr(pytestconfig, "_scro_ledger_harness", None)
    if harness is None:
        harness = SCROHarness(transport=pytestconfig.getoption("--scro-transport"))
        pytestconfig._scro_ledger_harness = harness  # type: ignore[attr-defined]
    return harness


def _emit_requirements(harness: SCROHarness) -> None:
    """Dump the ledger when ``SCRO_REQUIREMENTS_OUT`` asks for machine-readable output."""
    req_out = os.environ.get("SCRO_REQUIREMENTS_OUT")
    if not req_out or not len(harness.ledger):
        return
    payload = {
        "summary": harness.requirements_summary(),
        "entries": [
            {
                "op_id": e.op_id,
                "raw_op_id": e.raw_op_id,
                "scheme": e.scheme,
                "boundary": e.boundary,
                "grid_shape": list(e.grid_shape),
                "hso_dim": e.hso_dim,
                "status": e.status,
                "finite_ok": e.finite_ok,
                "transport": e.transport,
            }
            for e in harness.ledger.entries
        ],
    }
    parent = os.path.dirname(os.path.abspath(req_out))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(req_out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

@pytest.fixture()
def harness(
    pytestconfig: pytest.Config, session_harness: SCROHarness
) -> Generator[SCROHarness]:
    """Function-scoped harness with an isolated ledger, folded back into the session."""
    session = _session_harness_for(pytestconfig)
    h = SCROHarness(transport=pytestconfig.getoption("--scro-transport"))
    try:
        yield h
    finally:
        for entry in h.ledger.entries:
            session.ledger.record(entry)
        h.close()

@pytest.fixture()
def engine() -> SCRO.AbstractSCRO:
    return SCRO.StandardGridSCRO(dx=0.1, target_dim=9)

def pytest_terminal_summary(terminalreporter: Any, exitstatus: Any, config: Any) -> None:
    """Echo requirement coverage once, so a gap cannot pass unnoticed."""
    harness = getattr(config, "_scro_ledger_harness", None)
    if harness is None:
        return
    summary = harness.requirements_summary()
    if not summary["calls"]:
        return
    reporter = terminalreporter
    reporter.write_sep("-", "scro requirement coverage")
    reporter.write_line(
        f"calls={summary['calls']} "
        f"operators={len(summary['operators_covered'])}/{len(summary['operators_covered']) + len(summary['operators_missing'])} "
        f"schemes={summary['schemes_covered']} "
        f"boundaries={summary['boundaries_covered']}"
    )
    if summary["operators_missing"]:
        reporter.write_line(f"operators not exercised: {', '.join(summary['operators_missing'])}")
