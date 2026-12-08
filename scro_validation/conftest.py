"""Session-scoped fixtures for the SCRO binary validation suites.

``session_harness`` / ``harness`` are the preferred front door:
``scro_validation.harness.SCROHarness`` wraps the SUT (``scro_harness`` ->
``libscro.dylib``) and records every call into a ``RequirementLedger``.

``lib`` and ``engine`` are retained as thin derived fixtures so the suites that
have not migrated yet keep working unchanged while migration proceeds.
"""
from __future__ import annotations

import ctypes
import os

import pytest

from . import SCRO, library
from .harness import SCROHarness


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
def session_harness(pytestconfig: pytest.Config) -> SCROHarness:
    """One harness for the whole run, so the ledger spans every suite."""
    harness = SCROHarness(transport=pytestconfig.getoption("--scro-transport"))
    pytestconfig._scro_ledger_harness = harness  # type: ignore[attr-defined]
    try:
        yield harness
    finally:
        harness.close()


@pytest.fixture()
def harness(pytestconfig: pytest.Config, session_harness: SCROHarness) -> SCROHarness:
    """Function-scoped harness with an isolated ledger, folded back into the session."""
    h = SCROHarness(transport=pytestconfig.getoption("--scro-transport"))
    try:
        yield h
    finally:
        for entry in h.ledger.entries:
            session_harness.ledger.record(entry)
        h.close()


@pytest.fixture()
def engine() -> SCRO.AbstractSCRO:
    return SCRO.StandardGridSCRO(dx=0.1, target_dim=9)


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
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
