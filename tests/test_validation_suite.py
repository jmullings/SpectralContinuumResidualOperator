"""Meta-tests for the ``scro_validation`` package.

The validation suites assert physics.  These tests assert that the suites are
present, correctly partitioned into the three required groups, and wired to the
same frozen binary the harness tests use -- so a silently skipped or detached
suite cannot be mistaken for a passing one.
"""
from __future__ import annotations

import ast
import importlib
import os
import re
import subprocess
import sys

import pytest

from tests.conftest import SCRO_DIR

SUITES = {
    "historical": "test_historical_validation",
    "present": "test_present_validation",
    "independent": "test_independent_validation",
}
VALIDATION_DIR = os.path.join(str(SCRO_DIR), "scro_validation")
# Relative to ``cwd=SCRO_DIR`` above.  Naming the directory rather than a bare ``scro_validation``
# positional stops pytest's own ``rootdir``/``testpaths`` discovery from also re-collecting it.
SUITES_DIR = "scro_validation/"
FORBIDDEN_ATTRIBUTES = {"_hso_registry", "_hso", "_latent", "_states", "_density"}


@pytest.fixture(scope="module")
def validation():
    if str(SCRO_DIR) not in sys.path:
        sys.path.insert(0, str(SCRO_DIR))
    return importlib.import_module("scro_validation")


@pytest.mark.parametrize("module_name", SUITES.values(), ids=list(SUITES))
def test_each_validation_module_imports(module_name):
    assert importlib.import_module(f"scro_validation.{module_name}") is not None


def test_the_validation_package_lives_beside_the_frozen_binary(validation, harness):
    assert os.path.dirname(os.path.abspath(validation.__file__)) == VALIDATION_DIR
    assert os.path.isfile(os.path.join(str(SCRO_DIR), os.path.basename(harness._find_library())))


def test_the_validation_package_transports_through_the_same_harness(validation, harness):
    # Both must resolve to one harness file, even when loaded under another name.
    assert validation.SCRO.__file__ == harness.__file__
    assert validation.SCRO._ABI_VERSION == harness._ABI_VERSION


def test_the_validation_package_freezes_the_published_symbol_set(validation, library):
    exported = set(dir(library))
    assert validation.EXPECTED_SYMBOLS <= exported
    assert len(validation.EXPECTED_SYMBOLS) == 18


def test_the_validation_package_freezes_the_abi_version(validation, library):
    assert validation.EXPECTED_ABI_VERSION == library.scro_abi_version()


def test_the_validation_package_exports_no_private_state_helper(validation):
    exported = [name for name in vars(validation) if not name.startswith("__")]
    assert [n for n in exported if n in FORBIDDEN_ATTRIBUTES] == []


@pytest.mark.parametrize("module_name", SUITES.values(), ids=list(SUITES))
def test_no_validation_module_accesses_engine_private_state_on_live_objects(module_name):
    """``_hso_registry`` may only appear as a forbidden-name *string*, not as an access."""
    path = os.path.join(VALIDATION_DIR, f"{module_name}.py")
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    accessed = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES
    }
    assert accessed == set()


def test_the_three_suites_are_collected_together():
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "scro_validation"],
        cwd=str(SCRO_DIR),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr
    for short in SUITES:
        assert f"{short}_validation.py" in done.stdout


def test_the_validation_package_passes_in_isolation():
    """The package is a standalone deliverable; it must not depend on tests/.

    The certificate build already runs the package from a different working directory, without
    ``tests/`` on the path -- exactly this check, and it measured every test individually.  Those
    measurements are reused when the suite list, every suite source, the binary, and the harness
    all still hash to what was certified; otherwise the subprocess below runs for real.
    """
    if str(SCRO_DIR) not in sys.path:
        sys.path.insert(0, str(SCRO_DIR))
    import scro_harness

    suites = scro_harness.discover_validation_suites()
    certified = scro_harness._reusable_suite_results(suites, timeout=900)
    if certified is not None:
        authored = {name for name in suites if name != scro_harness._UNIT_SUITE}
        seen = {r["suite"] for r in certified["suites"]} - {scro_harness._UNIT_SUITE}
        assert seen == authored, sorted(authored - seen)
        for record in certified["suites"]:
            if record["suite"] == scro_harness._UNIT_SUITE:
                continue
            assert not record.get("failed") and not record.get("errors"), record["suite"]
            assert record.get("outcomes"), f"{record['suite']} recorded no per-test outcomes"
            executed = set(record["outcomes"].values())
            assert executed <= {"PASSED", "SKIPPED", "XFAIL", "XPASS"}, (record["suite"], executed)
        return

    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", SUITES_DIR, "-p", "no:cacheprovider"],
        cwd=str(SCRO_DIR),
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0, done.stdout[-4000:]
    # Substring matching is wrong here: "xfailed" contains "failed".
    assert not re.search(r"\b\d+ failed\b", done.stdout), done.stdout[-4000:]
    assert not re.search(r"\b\d+ errors?\b", done.stdout), done.stdout[-4000:]
