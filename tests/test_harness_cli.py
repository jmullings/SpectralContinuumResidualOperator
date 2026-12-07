"""Tests for the harness command-line entry point."""
from __future__ import annotations

import subprocess
import sys

import pytest

from tests.conftest import SCRO_DIR

BANNER = "SPECTRAL CONTINUUM RESIDUAL OPERATOR (SCRO)"


@pytest.fixture(scope="module")
def cli_output():
    done = subprocess.run(
        [sys.executable, "scro_harness.py"],
        cwd=str(SCRO_DIR),
        capture_output=True,
        text=True,
        timeout=300,
    )
    return done


def test_cli_exits_cleanly(cli_output):
    assert cli_output.returncode == 0, cli_output.stderr


def test_cli_prints_the_banner(cli_output):
    assert BANNER in cli_output.stdout


def test_cli_evaluates_the_four_documented_field_equations(cli_output):
    for tag in ("Field Eq 04", "Field Eq 07", "Field Eq 11", "Field Eq 14"):
        assert tag in cli_output.stdout


@pytest.mark.parametrize(
    "operator_id",
    [
        "OP_03_ADM_HAMILTONIAN_CONSTRAINT",
        "OP_05_ADM_KINEMATIC_EVOLUTION",
        "OP_09_MATTER_EULER_LAGRANGE",
        "HSO_ADM_COUPLED",
    ],
)
def test_cli_reports_each_operator_id(cli_output, operator_id):
    assert operator_id in cli_output.stdout


def test_cli_confirms_the_density_matrix_is_encapsulated(cli_output):
    assert "DENIED / ENCAPSULATED (PASS)" in cli_output.stdout
    assert "EXPOSED (FAIL)" not in cli_output.stdout


def test_cli_prints_the_self_check_report(cli_output):
    for label in (
        "Registered HSO States",
        "Max |Tr(rho) - 1|",
        "Min Eigenvalue",
        "Max Self Bures Dist",
        "FD4 Max Error",
    ):
        assert label in cli_output.stdout


def test_cli_writes_nothing_to_stderr(cli_output):
    assert cli_output.stderr.strip() == ""


def test_cli_main_is_callable_in_process(harness, capsys):
    harness.main()
    out = capsys.readouterr().out
    assert BANNER in out
    assert "DENIED / ENCAPSULATED (PASS)" in out
