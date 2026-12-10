"""Tests for the ``--self-test`` validation certificate (``scro_harness.run_self_test``).

The certificate is the gate for the published binary, so these tests pin the properties that make it
trustworthy: it must name every shipped suite, hash every file that can change a verdict, be
recomputable from its own body, and refuse to certify a failing run.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import date

import pytest

from tests.conftest import SCRO_DIR, _load_harness

VALIDATION_DIR = os.path.join(str(SCRO_DIR), "scro_validation")

# Keep in step with ``scro_harness._SELFTEST_ENV``; asserted by a test below.
_SELFTEST_ENV = "SCRO_SELFTEST_CHILD"


@pytest.fixture(scope="module")
def harness():
    return _load_harness()


def _memo_path() -> str:
    """Where a certificate built by another pytest process is handed over.

    ``test_cli_self_test_writes_a_verifiable_certificate`` has to drive the real CLI, and the CLI
    builds the certificate unless it is handed one, so a bare ``pytest tests`` would certify twice
    and take twice as long.  The outer process stashes its certificate here for the CLI to reuse.
    """
    return _load_harness()._CERTIFICATE_MEMO


@pytest.fixture(scope="session")
def built_certificate():
    """One real certificate per pytest process, however many tests want it.

    A bare ``pytest tests`` used to certify twice: once here and once through the CLI in
    ``test_cli_self_test_writes_a_verifiable_certificate``.  Both now share this build.
    """
    # ``harness_unit_tests`` includes this very module, so a child pytest process would otherwise
    # build another certificate and nest without bound.  Skip instead: the outer run builds the
    # certificate this child process was started to produce.
    if os.environ.get(_SELFTEST_ENV) == "1":
        pytest.skip("nested self-test run: the certificate comes from the outer process")
    module = _load_harness()
    # Routed through the memo, not built directly: the CLI test in this module and
    # ``test_validation_suite`` both certify too, and on a bare ``pytest scro_validation`` the child
    # process re-collects this module.  The memo replays a certificate whose census and materials
    # still match, so the runs share one certification instead of nesting.
    cached = module._memoized_certificate(timeout=600.0)
    module._SESSION_CERTIFICATE = cached
    yield cached


@pytest.fixture(scope="module")
def certificate(built_certificate):
    """A real certificate, built once for the whole module."""
    return built_certificate


def _parse_counts(summary: str) -> dict:
    """Mirror of the count extraction inside ``_run_pytest_suite``."""
    counts: dict = {}
    for word in ("passed", "failed", "error", "errors", "skipped", "xfailed", "xpassed"):
        match = re.search(rf"(\d+) {word}\b", summary)
        if match:
            key = "errors" if word == "errors" else word
            counts[key] = counts.get(key, 0) + int(match.group(1))
    counts.setdefault("passed", 0)
    return counts


# -----------------------------------------------------------------------------------------------
# Suite discovery and fingerprinting
# -----------------------------------------------------------------------------------------------


def test_every_shipped_suite_is_discovered(harness):
    suites = harness.discover_validation_suites()
    for expected in (
        "historical_validation",
        "present_validation",
        "independent_validation",
        "dahlberg_plasma_validation",
        "literature_crossvalidation",
        "symbolic_equations",
        "einstein_validation",
        "harness_discriminating",
        "harness_unit_tests",
    ):
        assert expected in suites, expected
    assert all(suites.values())


def test_discovery_covers_every_test_module_on_disk(harness):
    # A suite that lands on disk but is never discovered is silently de-certified, which is
    # exactly how OP_19 went untested by ``--self-test``.  Discovery must be directory-driven.
    on_disk = {
        name[len("test_"):-len(".py")]
        for name in os.listdir(VALIDATION_DIR)
        if name.startswith("test_") and name.endswith(".py")
    }
    assert on_disk <= set(harness.discover_validation_suites()), (
        f"undiscovered suites: {sorted(on_disk - set(harness.discover_validation_suites()))}"
    )


def test_discovery_maps_each_validation_suite_onto_one_module(harness):
    suites = harness.discover_validation_suites()
    for label in ("historical_validation", "present_validation", "independent_validation",
                  "dahlberg_plasma_validation", "literature_crossvalidation",
                  "symbolic_equations", "einstein_validation"):
        assert suites[label] == [f"scro_validation.test_{label}"]


def test_the_harness_unit_suite_covers_every_test_module_on_disk(harness):
    on_disk = {
        f"tests.{name[:-3]}"
        for name in os.listdir(os.path.join(str(SCRO_DIR), "tests"))
        if name.startswith("test_") and name.endswith(".py")
    }
    assert set(harness.discover_validation_suites()["harness_unit_tests"]) == on_disk


def test_discovery_is_empty_when_the_suite_directories_are_absent(harness, monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "_VALIDATION_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(harness, "_EXTRA_SUITE_DIR", str(tmp_path / "also-missing"))
    assert harness.discover_validation_suites() == {}


def test_fingerprint_includes_the_shared_fixtures(harness):
    sources = harness._fingerprinted_sources(harness.discover_validation_suites())
    for required in (
        "scro_validation/__init__.py",
        "scro_validation/conftest.py",
        "tests/conftest.py",
    ):
        assert required in sources, required


def test_fingerprint_values_are_sha256_hex(harness):
    sources = harness._fingerprinted_sources(harness.discover_validation_suites())
    assert len(sources) >= 13
    for name, digest in sources.items():
        assert len(digest) == 64 and int(digest, 16) >= 0, name


def test_fingerprint_of_a_known_file_matches_a_plain_read(harness):
    import hashlib

    target = os.path.join(str(SCRO_DIR), "scro_validation", "__init__.py")
    digest = harness._fingerprinted_sources(harness.discover_validation_suites())[
        "scro_validation/__init__.py"
    ]
    with open(target, "rb") as fh:
        assert digest == hashlib.sha256(fh.read()).hexdigest()


# -----------------------------------------------------------------------------------------------
# Certificate body
# -----------------------------------------------------------------------------------------------


def test_certificate_has_the_documented_top_level_keys(certificate):
    assert set(certificate) == {
        "schema",
        "generated_utc",
        "passed",
        "totals",
        "abi",
        "licence",
        "artifacts",
        "suite_sources",
        "suites",
        "reported_tests",
        "requirements_coverage",
        "library_self_check",
        "platform",
        "certificate_sha256",
    }


def test_baseline_diff_detects_dropped_operator_and_suite_regression(harness, certificate):
    diff = getattr(harness, "diff_against_baseline", None) or _load_harness().diff_against_baseline
    cur = json.loads(json.dumps(certificate))
    ok, regressions, _ = diff(cur, certificate)
    assert ok and regressions == []

    broken = json.loads(json.dumps(certificate))
    broken["suites"][0]["counts"]["passed"] -= 1
    if broken.get("requirements_coverage", {}).get("operators_covered"):
        broken["requirements_coverage"]["operators_covered"].pop()
    ok2, regressions2, _ = diff(broken, certificate)
    assert not ok2
    assert any("passed count dropped" in r for r in regressions2)
    assert any("requirement coverage dropped" in r for r in regressions2)


def test_certificate_records_the_frozen_schema_name(certificate):
    assert certificate["schema"] == "scro-validation-cert/2"


# -----------------------------------------------------------------------------------------------
# Reported tests (every test the harness ran, itemised)
# -----------------------------------------------------------------------------------------------


def test_reported_tests_name_every_test_the_suites_ran(certificate):
    entries = certificate["reported_tests"]
    assert isinstance(entries, list) and entries
    assert {e["suite"] for e in entries} == {s["suite"] for s in certificate["suites"]}
    executed = sum(sum(c.get(k, 0) for k in
                       ("passed", "failed", "errors", "skipped", "xfailed", "xpassed"))
                   for c in (s["counts"] for s in certificate["suites"]))
    assert len(entries) == executed


def test_reported_tests_record_outcome_and_reason(certificate):
    outcomes = {e["outcome"] for e in certificate["reported_tests"]}
    assert outcomes <= {"passed", "failed", "error", "errors", "skipped", "xfailed", "xpassed"}
    assert "xfailed" in outcomes
    for entry in certificate["reported_tests"]:
        assert entry["name"] and entry["suite"]
        if entry["outcome"] in {"xfailed", "xpassed", "skipped"}:
            assert entry["reason"]


def test_reported_tests_identify_each_test_uniquely(certificate):
    keys = [(e["suite"], e["name"]) for e in certificate["reported_tests"]]
    assert len(keys) == len(set(keys))


def test_reported_tests_parse_colons_and_collapsed_skip_locations(harness):
    """Parametrised ``::`` ids and skips sharing one location must each be counted once.

    Needs a real parse rather than a fixture: the terminal reports double-spaced progress
    columns, collapses skips onto a single ``file.py:line``, and repeats node ids inside
    FAILURES tracebacks, none of which a hand-built certificate exercises.  The skipped tests
    are named, not their shared ``a.py:12`` location: that location is where ``importorskip``
    bailed, and using it as a name would file the test under a module line and hide which test
    is not being evaluated.
    """
    stdout = "\n".join([
        "============================= test session starts ==============================",
        "a.py::TestC::test_p[p::q] PASSED   [ 10%]",
        "a.py::TestC::test_q PASSED [ 20%]",
        "a.py::test_skip_a SKIPPED [ 30%]",
        "a.py::test_skip_b SKIPPED [ 40%]",
        "a.py::test_bad FAILED [ 50%]",
        "==================================== FAILURES ===================================",
        "_____________________________ test_bad _____________________________",
        "E   assert 1 == 2",
        "=========================== short test summary info ============================",
        "PASSED a.py::TestC::test_p[p::q]",
        "PASSED a.py::TestC::test_q",
        "SKIPPED a.py:12: no accelerator",
        "SKIPPED a.py:12: no accelerator",
        "FAILED a.py::test_bad - AssertionError: 1 != 2",
        "=================== 2 passed, 2 skipped, 1 failed in 0.10s ===================",
    ])
    entries = harness._parse_reported_tests("demo", stdout)
    assert [(e["outcome"], e["name"]) for e in entries] == [
        ("passed", "a.py::TestC::test_p[p::q]"),
        ("passed", "a.py::TestC::test_q"),
        ("skipped", "a.py::test_skip_a"),
        ("skipped", "a.py::test_skip_b"),
        ("failed", "a.py::test_bad"),
    ]
    skipped = [e["reason"] for e in entries if e["outcome"] == "skipped"]
    assert skipped == ["no accelerator"] * 2
    assert entries[-1]["reason"] == "AssertionError: 1 != 2"


def test_the_printed_report_lists_the_validation_suites_only(certificate, capsys):
    harness_mod = _load_harness()
    harness_mod._print_reported_tests(certificate["reported_tests"])
    printed = capsys.readouterr().out
    validation = [e for e in certificate["reported_tests"]
                  if e["suite"] != harness_mod._UNIT_SUITE]
    assert validation, "the certificate should cover the validation suites"
    for name in {e["name"] for e in validation}:
        assert name in printed
    unit = {e["name"] for e in certificate["reported_tests"]
            if e["suite"] == harness_mod._UNIT_SUITE}
    assert not (unit & set(printed.split()))
    assert f"{len(validation)} validation tests executed" in printed


def test_the_printed_report_tolerates_a_certificate_without_an_enumeration(capsys):
    harness_mod = _load_harness()
    harness_mod._print_reported_tests(None)
    assert "does not enumerate" in capsys.readouterr().out


def test_certificate_timestamp_is_utc_iso8601(certificate):
    pattern = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"
    assert re.fullmatch(pattern, certificate["generated_utc"])


def test_certificate_is_a_passing_run(certificate):
    assert certificate["passed"] is True
    assert certificate["totals"]["tests_failed"] == 0
    assert certificate["totals"]["tests_passed"] > 0


def test_certificate_reports_every_passing_suite_in_order(certificate):
    harness_mod = _load_harness()
    suites = certificate["suites"]
    # Derive the expected roster from discovery rather than a frozen literal, so a newly
    # added suite is certified (and asserted here) instead of being silently skipped.
    expected = list(harness_mod.discover_validation_suites())
    assert [s["suite"] for s in suites] == expected
    assert set(expected) >= set(harness_mod._SUITE_ORDER)
    for suite in suites:
        assert suite["failed"] is False, suite
        assert suite["returncode"] == 0
        assert suite["stderr_tail"] == []
        if suite.get("empty"):
            # A suite gated behind an absent optional dependency (``importorskip`` at module
            # scope) collects nothing: pytest exits 5 and the harness records it as a skip.
            assert suite["counts"].get("passed", 0) == 0, suite
            assert suite["counts"].get("skipped", 0) > 0, suite
        else:
            assert suite["counts"]["passed"] > 0, suite


def test_certificate_totals_equal_the_sum_of_the_suites(certificate):
    passed = sum(s["counts"].get("passed", 0) for s in certificate["suites"])
    assert certificate["totals"]["tests_passed"] == passed
    assert certificate["totals"]["suites"] == len(certificate["suites"])


def test_certificate_abi_block_matches_the_live_library(certificate):
    assert certificate["abi"]["version"] == 1
    assert certificate["abi"]["harness_expected"] == 1
    assert len(certificate["abi"]["symbols"]) == 18
    assert all(name.startswith("scro_") for name in certificate["abi"]["symbols"])


def test_certificate_licence_block_matches_the_class_constant(certificate):
    assert certificate["licence"]["expires_utc"] == date(2027, 6, 1).isoformat()
    assert isinstance(certificate["licence"]["expired_today"], bool)


def test_certificate_hashes_both_the_binary_and_the_harness(certificate, harness):
    artifacts = certificate["artifacts"]
    # The artefact is named after whichever platform library actually loaded, so the
    # certificate stays valid on macOS (libscro.dylib) as well as Linux (libscro.so).
    assert set(artifacts) == {"scro_harness.py", os.path.basename(harness._find_library())}
    assert all(len(d) == 64 for d in artifacts.values())


def test_certificate_binary_hash_matches_the_file_on_disk(certificate, harness):
    expected = harness._sha256_file(harness._find_library())
    assert certificate["artifacts"][os.path.basename(harness._find_library())] == expected


def test_certificate_harness_hash_matches_the_file_on_disk(certificate, harness):
    expected = harness._sha256_file(os.path.join(str(SCRO_DIR), "scro_harness.py"))
    assert certificate["artifacts"]["scro_harness.py"] == expected


def test_certificate_library_self_check_block_is_the_seven_key_report(certificate):
    block = certificate["library_self_check"]
    assert "error" not in block, block
    assert set(block) == {
        "fd4_max_error",
        "max_self_bures_distance",
        "max_trace_error",
        "min_eigenvalue",
        "registered_states",
        "warnings",
        "warnings_count",
    }


def test_certificate_platform_block_reports_python_and_machine(certificate):
    assert certificate["platform"]["python"] == sys.version.split()[0]
    assert "machine" in certificate["platform"]


# -----------------------------------------------------------------------------------------------
# Hashing and verification
# -----------------------------------------------------------------------------------------------


def test_certificate_hash_recomputes_from_its_own_body(certificate, harness):
    assert certificate["certificate_sha256"] == harness._certificate_hash(certificate)


def test_certificate_hash_ignores_the_wall_clock_and_itself(harness):
    body = {"schema": "x", "passed": True, "generated_utc": "2000-01-01T00:00:00Z"}
    other = dict(body, generated_utc="2030-01-01T00:00:00Z", certificate_sha256="stale")
    assert harness._certificate_hash(body) == harness._certificate_hash(other)


def test_certificate_hash_changes_when_the_verdict_changes(harness):
    body = {"schema": "x", "passed": True, "suites": [{"suite": "a", "counts": {"passed": 1}}]}
    assert harness._certificate_hash(body) != harness._certificate_hash(dict(body, passed=False))


def test_canonical_json_is_order_independent_and_whitespace_free(harness):
    a = harness._canonical_json({"b": 1, "a": [1, 2]})
    b = harness._canonical_json({"a": [1, 2], "b": 1})
    assert a == b == '{"a":[1,2],"b":1}'


def test_canonical_json_refuses_non_finite_numbers(harness):
    with pytest.raises(ValueError):
        harness._canonical_json({"x": float("nan")})


def test_a_written_certificate_verifies(harness, certificate, tmp_path, capsys):
    path = tmp_path / "cert.json"
    path.write_text(json.dumps(certificate), encoding="utf-8")
    assert harness.run_self_test(out_path=str(path), verify_only=True) == 0
    assert "verified" in capsys.readouterr().out


def test_verification_rejects_a_tampered_verdict(harness, certificate, tmp_path):
    path = tmp_path / "cert.json"
    path.write_text(json.dumps(dict(certificate, passed=False)), encoding="utf-8")
    ok, problems = harness.verify_validation_certificate(str(path))
    assert not ok
    assert any("records a failing run" in p for p in problems)
    assert any("hash mismatch" in p for p in problems)


def test_verification_rejects_a_tampered_test_count(harness, certificate, tmp_path):
    forged = json.loads(json.dumps(certificate))
    forged["totals"]["tests_passed"] += 1
    path = tmp_path / "cert.json"
    path.write_text(json.dumps(forged), encoding="utf-8")
    ok, problems = harness.verify_validation_certificate(str(path))
    assert not ok
    assert any("certificate hash mismatch" in p for p in problems)


def test_verification_rejects_a_tampered_artefact_hash(harness, certificate, tmp_path):
    forged = json.loads(json.dumps(certificate))
    binary = next(name for name in forged["artifacts"] if name != "scro_harness.py")
    forged["artifacts"][binary] = "0" * 64
    forged["certificate_sha256"] = harness._certificate_hash(forged)
    path = tmp_path / "cert.json"
    path.write_text(json.dumps(forged), encoding="utf-8")
    ok, problems = harness.verify_validation_certificate(str(path))
    assert not ok
    assert any("artefact hash mismatch" in p for p in problems)


def test_verification_rejects_an_unknown_schema(harness, certificate, tmp_path):
    forged = json.loads(json.dumps(certificate))
    forged["schema"] = "other/9"
    forged["certificate_sha256"] = harness._certificate_hash(forged)
    path = tmp_path / "cert.json"
    path.write_text(json.dumps(forged), encoding="utf-8")
    ok, problems = harness.verify_validation_certificate(str(path))
    assert not ok
    assert any("unexpected schema" in p for p in problems)


def test_verification_flags_an_artefact_that_is_no_longer_present(harness, certificate, tmp_path):
    forged = json.loads(json.dumps(certificate))
    forged["artifacts"]["a_file_that_never_shipped.py"] = "0" * 64
    forged["certificate_sha256"] = harness._certificate_hash(forged)
    path = tmp_path / "cert.json"
    path.write_text(json.dumps(forged), encoding="utf-8")
    ok, problems = harness.verify_validation_certificate(str(path))
    assert not ok
    assert any("artefact missing" in p for p in problems)


def test_verification_reports_a_missing_certificate(harness, tmp_path, capsys):
    target = tmp_path / "absent.json"
    assert harness.run_self_test(out_path=str(target), verify_only=True) == 2
    assert "no certificate" in capsys.readouterr().out


# -----------------------------------------------------------------------------------------------
# Failing suites, timeouts and missing interpreters
# -----------------------------------------------------------------------------------------------


def test_a_suite_with_no_collectable_tests_is_recorded_as_failed(harness):
    result = harness._run_pytest_suite("synthetic", ["tests.test_zz_does_not_exist"], timeout=120.0)
    assert result["failed"] is True
    assert result["returncode"] != 0
    assert result["counts"]["passed"] == 0


def test_a_suite_records_its_wall_clock_duration(harness):
    result = harness._run_pytest_suite(
        "synthetic", ["scro_validation.test_historical_validation"], timeout=300.0
    )
    assert result["duration_s"] >= 0.0
    assert result["counts"]["passed"] > 0


def test_a_suite_that_times_out_is_recorded_as_failed(harness, monkeypatch):
    def _boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=0.001)

    monkeypatch.setattr(harness.subprocess, "run", _boom)
    result = harness._run_pytest_suite(
        "slow", ["scro_validation.test_historical_validation"], timeout=0.001
    )
    assert result["failed"] is True
    assert "timed out" in result["stderr_tail"][0]


def test_a_missing_pytest_interpreter_is_recorded_as_failed(harness, monkeypatch):
    def _boom(*args, **kwargs):
        raise OSError("no interpreter")

    monkeypatch.setattr(harness.subprocess, "run", _boom)
    result = harness._run_pytest_suite(
        "broken", ["scro_validation.test_historical_validation"], timeout=5.0
    )
    assert result["failed"] is True
    assert "pytest unavailable" in result["stderr_tail"][0]


def test_summary_counts_are_parsed_out_of_the_pytest_tail():
    assert _parse_counts("66 passed in 0.05s") == {"passed": 66}
    assert _parse_counts("1 failed, 5 passed in 1.20s") == {"failed": 1, "passed": 5}
    assert _parse_counts("2 errors in 0.10s") == {"errors": 2, "passed": 0}
    assert _parse_counts("3 passed, 1 skipped in 0.40s") == {"passed": 3, "skipped": 1}
    assert _parse_counts("7 passed, 2 warnings in 1.30s") == {"passed": 7}
    assert _parse_counts("nothing here") == {"passed": 0}


_FAILING_CERT = {
    "schema": "scro-validation-cert/2",
    "generated_utc": "2000-01-01T00:00:00Z",
    "passed": False,
    "totals": {"suites": 1, "tests_passed": 0, "tests_failed": 2},
    "abi": {"version": 1, "harness_expected": 1, "symbols": []},
    "licence": {"expires_utc": "2027-06-01", "expired_today": False},
    "artifacts": {},
    "suite_sources": {},
    "suites": [
        {
            "suite": "historical_validation",
            "modules": [],
            "returncode": 1,
            "summary": "2 failed",
            "counts": {"passed": 0, "failed": 2},
            "failed": True,
            "duration_s": 0.0,
            "stderr_tail": ["AssertionError: nope"],
        }
    ],
    "reported_tests": [
        {
            "suite": "historical_validation",
            "file": "scro_validation/test_historical_validation.py",
            "name": "scro_validation/test_historical_validation.py::test_nope",
            "outcome": "failed",
            "reason": "AssertionError: nope",
        }
    ],
    "library_self_check": {},
    "platform": {"python": "3", "machine": "test"},
    "certificate_sha256": "deadbeef",
}


def test_a_failing_run_still_writes_the_certificate_and_exits_nonzero(
    harness, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(harness, "build_validation_certificate", lambda timeout=900.0: _FAILING_CERT)
    path = tmp_path / "nested" / "cert.json"
    assert harness.run_self_test(out_path=str(path)) == 1
    printed = capsys.readouterr().out
    assert path.exists()
    assert "AssertionError: nope" in printed
    assert "[x]" in printed


def test_the_written_certificate_round_trips_through_json(harness, monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "build_validation_certificate", lambda timeout=900.0: dict(_FAILING_CERT))
    path = tmp_path / "cert.json"
    harness.run_self_test(out_path=str(path), timeout=600.0)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == "scro-validation-cert/2"
    assert payload["certificate_sha256"]
    assert json.loads(json.dumps(payload)) == payload


def test_the_indented_certificate_rehashes_to_the_same_digest(harness, certificate, tmp_path):
    path = tmp_path / "cert.json"
    path.write_text(json.dumps(certificate, indent=2, sort_keys=True), encoding="utf-8")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert harness._certificate_hash(payload) == payload["certificate_sha256"]


def test_the_harness_marker_matches_the_one_the_tests_use(harness):
    assert harness._SELFTEST_ENV == _SELFTEST_ENV


def test_building_a_certificate_inside_a_suite_subprocess_is_refused(harness, monkeypatch):
    monkeypatch.setenv(_SELFTEST_ENV, "1")
    with pytest.raises(RuntimeError, match=_SELFTEST_ENV):
        harness.build_validation_certificate(timeout=5.0)


# -----------------------------------------------------------------------------------------------
# Command-line surface
# -----------------------------------------------------------------------------------------------

_HARNESS_PATH = os.path.join(str(SCRO_DIR), "scro_harness.py")


def _run_cli(*args, timeout=600):
    # A real CLI invocation is a top-level build, so drop the nested-run marker the suite inherits.
    env = {k: v for k, v in os.environ.items() if k != _SELFTEST_ENV}
    return subprocess.run(
        [sys.executable, _HARNESS_PATH, *args],
        cwd=str(SCRO_DIR),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def _write_certificate_memo(cert: dict) -> str:
    path = _memo_path()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cert, fh)
    return path


def test_cli_self_test_writes_a_verifiable_certificate(tmp_path, built_certificate):
    # ``_run_cli`` drops the nested-run marker, so inside a suite subprocess this test would start
    # a fresh ``--self-test`` -> ``harness_unit_tests`` -> ``--self-test`` and recurse without
    # bound.  ``_run_pytest_suite`` deselects it, but a bare ``pytest tests`` on a child does not.
    if os.environ.get(_SELFTEST_ENV) == "1":
        pytest.skip("nested self-test run: CLI recursion disabled inside a child suite")
    # The CLI must genuinely build the certificate; hand it the one this process already built so
    # a bare ``pytest tests`` certifies once instead of twice.  ``_run_pytest_suite`` never writes
    # the memo, so ``--self-test`` always rebuilds from scratch.
    memo = _write_certificate_memo(built_certificate)
    path = tmp_path / "cli_cert.json"
    done = _run_cli("--self-test", "--out", str(path))
    assert done.returncode == 0, done.stdout + done.stderr
    assert "[✓] harness_unit_tests" in done.stdout
    assert "Certificate hash :" in done.stdout
    assert path.exists()

    verified = _run_cli("--self-test", "--verify", "--out", str(path))
    assert verified.returncode == 0, verified.stdout + verified.stderr
    assert "verified" in verified.stdout


def test_cli_verify_without_a_certificate_exits_two(tmp_path):
    done = _run_cli("--self-test", "--verify", "--out", str(tmp_path / "nope.json"))
    assert done.returncode == 2
    assert "no certificate" in done.stdout


def test_cli_out_without_a_value_is_a_usage_error():
    done = _run_cli("--self-test", "--out")
    assert done.returncode == 2
    assert "--out requires a path" in done.stderr


def test_a_previous_certificate_is_removed_before_the_suites_run(
    harness, monkeypatch, tmp_path, capsys
):
    """A stale certificate must not survive the start of a run, even if the run then fails."""
    path = tmp_path / "cert.json"
    path.write_text('{"stale": true}', encoding="utf-8")
    seen = {}

    def _boom(timeout=900.0):
        seen["existed_during_build"] = path.exists()
        raise RuntimeError("build interrupted")

    monkeypatch.setattr(harness, "build_validation_certificate", _boom)
    with pytest.raises(RuntimeError):
        harness.run_self_test(out_path=str(path))
    assert seen["existed_during_build"] is False
    assert not path.exists()
    assert "removed previous certificate" in capsys.readouterr().out


def test_each_run_replaces_rather_than_appends_to_the_certificate(
    harness, monkeypatch, tmp_path
):
    path = tmp_path / "cert.json"
    marker = "2026-12-08T10:14:17Z"

    path.write_text('{"generated_at_utc": "%s"}' % marker, encoding="utf-8")
    monkeypatch.setattr(harness, "build_validation_certificate", lambda timeout=900.0: dict(_FAILING_CERT))
    harness.run_self_test(out_path=str(path))
    first = json.loads(path.read_text(encoding="utf-8"))
    assert "stale" not in json.dumps(first)

    harness.run_self_test(out_path=str(path))
    second = json.loads(path.read_text(encoding="utf-8"))
    assert second == first
    assert [p.name for p in tmp_path.iterdir()] == ["cert.json"]


def test_verify_does_not_delete_the_certificate(harness, tmp_path):
    """--verify is read-only: it must leave the certificate in place on both outcomes."""
    path = tmp_path / "cert.json"
    assert harness.run_self_test(out_path=str(path), verify_only=True) == 2
    path.write_text("{}", encoding="utf-8")
    harness.run_self_test(out_path=str(path), verify_only=True)
    assert path.exists()


def test_suite_material_hashes_track_shared_helpers_not_just_the_test_file(harness, tmp_path):
    """A verdict can be flipped by a helper the suite imports, so the whole package must hash."""
    m = harness._source_materials("scro_validation/test_pynr_crossvalidation.py")
    assert "scro_validation/test_pynr_crossvalidation.py" in m
    assert "scro_validation/conftest.py" in m
    assert m["scro_validation/conftest.py"] == harness._sha256_file(
        os.path.join(str(SCRO_DIR), "scro_validation", "conftest.py")
    )


def test_suite_material_hashes_change_when_a_sibling_helper_changes(harness, tmp_path, monkeypatch):
    """Editing a shared helper must invalidate a recorded run for every suite in its package."""
    suite = "scro_validation/test_pynr_crossvalidation.py"
    before = harness._source_materials(suite)
    module = "scro_validation.test_pynr_crossvalidation"
    recorded = {
        "schema": harness._SUITE_RESULTS_SCHEMA,
        "suites": [{"suite": module, "modules": [module], "failed": False, "errors": 0}],
        "materials": harness._suite_materials({"tests": [{"nodeid": suite}], "materials": before}),
    }
    monkeypatch.setattr(harness, "_read_suite_results", lambda: json.loads(json.dumps(recorded)))
    suites = {module: [module]}
    assert harness._reusable_suite_results(suites, timeout=1.0) is not None

    # The helper's content changes on disk: the recorded verdict is no longer evidence.
    real = harness._sha256_file
    helper = os.path.join(str(SCRO_DIR), "scro_validation", "conftest.py")
    monkeypatch.setattr(
        harness, "_sha256_file", lambda f: "0" * 64 if os.path.abspath(f) == helper else real(f)
    )
    assert harness._reusable_suite_results(suites, timeout=1.0) is None


def test_absent_optional_dependency_is_recorded_as_absent(harness, monkeypatch):
    """Suites branch on ``importorskip``; installing or removing the package must invalidate."""
    assert harness._module_fingerprint("scro_absent_dep_xyz") == (None, "")
    key, value = harness._module_fingerprint("json")
    assert key == "module:json"
    assert value == harness._sha256_file(json.__file__)


def _wholesale_skip_record():
    """A suite that collected nothing because a module-level ``importorskip`` fired."""
    module = "scro_validation.test_pynr_crossvalidation"
    return {
        "suite": "pynr_crossvalidation",
        "modules": [module],
        "failed": False,
        "counts": {"passed": 0, "skipped": 1},
        "empty": True,
    }


def test_a_wholesale_skip_still_records_the_suite_source(harness):
    """No per-test entries means no outbox materials, so the roster must supply the source."""
    record = _wholesale_skip_record()
    materials = harness._suite_materials({"suites": [record], "tests": [], "materials": {}})
    assert "scro_validation/test_pynr_crossvalidation.py" in materials
    assert "scro_validation/conftest.py" in materials


def test_a_wholesale_skip_is_not_replayed_after_the_suite_source_changes(harness, monkeypatch):
    """Editing the module must invalidate a cached collection-time skip."""
    record = _wholesale_skip_record()
    recorded = {
        "schema": harness._SUITE_RESULTS_SCHEMA,
        "suites": [record],
        "materials": harness._suite_materials({"suites": [record], "tests": [], "materials": {}}),
    }
    monkeypatch.setattr(harness, "_read_suite_results", lambda: json.loads(json.dumps(recorded)))
    suites = {"pynr_crossvalidation": record["modules"]}
    assert harness._reusable_suite_results(suites, timeout=1.0) is not None

    real = harness._sha256_file
    target = os.path.join(str(SCRO_DIR), "scro_validation", "test_pynr_crossvalidation.py")
    monkeypatch.setattr(
        harness, "_sha256_file", lambda f: "0" * 64 if os.path.abspath(f) == target else real(f)
    )
    assert harness._reusable_suite_results(suites, timeout=1.0) is None


def test_installing_an_optional_dependency_invalidates_a_wholesale_skip(harness, monkeypatch):
    """A skip caused by an absent package must not survive that package being installed."""
    record = _wholesale_skip_record()
    real_fingerprint = harness._module_fingerprint

    def _absent(name):
        return (None, "") if name == "pynr" else real_fingerprint(name)

    monkeypatch.setattr(harness, "_module_fingerprint", _absent)
    recorded = {
        "schema": harness._SUITE_RESULTS_SCHEMA,
        "suites": [record],
        "materials": harness._suite_materials({"suites": [record], "tests": [], "materials": {}}),
    }
    assert "module:pynr" not in recorded["materials"]

    monkeypatch.setattr(harness, "_read_suite_results", lambda: json.loads(json.dumps(recorded)))
    suites = {"pynr_crossvalidation": record["modules"]}

    def _present(name):
        return ("module:pynr", "0" * 64) if name == "pynr" else real_fingerprint(name)

    monkeypatch.setattr(harness, "_module_fingerprint", _present)
    assert harness._reusable_suite_results(suites, timeout=1.0) is None
