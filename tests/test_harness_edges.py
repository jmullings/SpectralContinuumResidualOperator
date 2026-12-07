"""Edge-path coverage: build fallbacks, ABI/lifecycle failures, warning plumbing."""
from __future__ import annotations

import ctypes
import os
import types
import subprocess
import sys
import warnings

import numpy as np
import pytest

import tests.conftest as conftest
from tests.conftest import SCRO


# ---- --build opt-in (never run: the source is withheld) -------------------------------

def test_build_refuses_when_rustc_is_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(SCRO.shutil, "which", lambda _name: None)
    with pytest.raises(OSError, match="rustc not found on PATH"):
        SCRO._build_library(str(tmp_path))


def test_build_refuses_when_the_source_is_withheld(monkeypatch, tmp_path):
    monkeypatch.setattr(SCRO.shutil, "which", lambda _name: "/usr/bin/rustc")
    with pytest.raises(OSError, match="cannot find"):
        SCRO._build_library(str(tmp_path))


def test_build_cli_flag_never_runs_without_the_source():
    """``--build`` is documented but the proprietary source is not shipped."""
    done = subprocess.run(
        [sys.executable, "scro_harness.py", "--build"],
        cwd=str(conftest.SCRO_DIR),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode != 0
    assert "cannot find" in done.stderr


# ---- ABI guard ------------------------------------------------------------------------

def test_a_foreign_abi_version_is_refused(monkeypatch):
    real_real = ctypes.CDLL

    class Stub:
        def __init__(self, path):
            self._real = real_real(path)

        def __getattr__(self, name):
            if name == "scro_abi_version":
                fn = self._real.scro_abi_version
                fn.restype = ctypes.c_uint32
                fn.argtypes = []
                return lambda: SCRO._ABI_VERSION + 1
            return getattr(self._real, name)

    monkeypatch.delenv("SCRO_LIB", raising=False)
    monkeypatch.setattr(ctypes, "CDLL", Stub)
    with pytest.raises(OSError, match="SCRO ABI mismatch"):
        SCRO._load()


# ---- constructor argument guards report through the binary licence --------------------

@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "9", None])
def test_invalid_target_dim_is_a_value_error_on_a_live_licence(bad):
    with pytest.raises(ValueError, match="target_dim must be a positive int"):
        SCRO.StandardGridSCRO(dx=0.1, target_dim=bad)


@pytest.mark.parametrize("bad", [0, -1, True, 2.0, "8", None])
def test_invalid_registry_max_is_a_value_error_on_a_live_licence(bad):
    with pytest.raises(ValueError, match="registry_max must be a positive int"):
        SCRO.StandardGridSCRO(dx=0.1, registry_max=bad)


def test_a_rejected_construction_leaves_the_library_responsive():
    engine = SCRO.StandardGridSCRO(dx=0.1)
    with pytest.raises(ValueError, match="dx must be a positive finite float"):
        SCRO.StandardGridSCRO(dx=float("nan"))
    assert engine.run_self_check()["registered_states"] >= 0


def test_clone_failure_surfaces_an_error():
    engine = SCRO.StandardGridSCRO(dx=0.1)
    broken = object.__new__(type(engine))
    broken.__dict__.update(engine.__dict__)
    broken._h = 0
    with pytest.raises(TypeError, match="engine handle is null"):
        broken.__deepcopy__({})


# ---- lifecycle ------------------------------------------------------------------------

def test_the_destructor_releases_the_handle_exactly_once():
    engine = SCRO.StandardGridSCRO(dx=0.1)
    assert engine._h
    engine.__del__()
    assert engine._h is None
    engine.__del__()  # already freed; must not double-free


def test_a_freed_engine_refuses_further_work():
    engine = SCRO.StandardGridSCRO(dx=0.1)
    engine.__del__()
    with pytest.raises(TypeError, match="engine handle is null"):
        engine.run_self_check()


# ---- warning plumbing ----------------------------------------------------------------

def test_warnings_are_suppressed_when_emit_is_disabled():
    engine = SCRO.StandardGridSCRO(dx=0.1, emit_self_check_warnings=False)
    z = np.zeros((4, 4, 4, 4, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        record = engine.swi_op_07_stress_energy_conservation(z)
    assert record.status in {"PASS", "EVALUATED_ON_BACKGROUND"}


def test_warnings_are_raised_through_the_documented_category():
    engine = SCRO.StandardGridSCRO(dx=0.1, emit_self_check_warnings=True)
    z = np.zeros((4, 4, 4, 4, 4))
    z[0, 0, 0, 0, 0] = 1.0
    z[0, 1, 1, 1, 1] = 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        engine.swi_op_07_stress_energy_conservation(z)
    assert all(issubclass(w.category, SCRO.SCROSelfCheckWarning) for w in caught)


def test_the_cli_reports_caught_self_check_warnings(capsys):
    SCRO.main()
    out = capsys.readouterr().out
    assert "Self-Check Warnings" in out


# ---- extrinsic residual matter path --------------------------------------------------

def test_adm_extrinsic_residual_accepts_a_matter_source():
    engine = SCRO.StandardGridSCRO(dx=0.1)
    n = 6
    gamma = np.zeros((3, 3, n, n, n))
    for i in range(3):
        gamma[i, i] = 1.0
    K = np.zeros((3, 3, n, n, n))
    alpha = np.ones((n, n, n))
    clean = engine.adm_extrinsic_residual(gamma, K, alpha, 0.1)
    sourced = engine.adm_extrinsic_residual(gamma, K, alpha, 0.1, matter=np.ones((3, 3, n, n, n)))
    assert np.all(clean == 0.0)
    assert not np.all(sourced == 0.0)


# ---- licence gate precedes argument validation (lines 283-295) ------------------------

@pytest.mark.parametrize(
    "kwargs",
    [{"target_dim": 0}, {"registry_max": 0}, {"target_dim": -4}, {"registry_max": -4}],
    ids=["target_dim-zero", "registry_max-zero", "target_dim-neg", "registry_max-neg"],
)
def _expiring_library(monkeypatch, expired: bool):
    real = SCRO._lib()
    members = {name: getattr(real, name) for name in dir(real) if not name.startswith("_")}
    members["scro_licence_is_expired"] = lambda *_a: expired
    stub = types.SimpleNamespace(**members)
    monkeypatch.setattr(SCRO, "_lib", lambda: stub)


@pytest.mark.parametrize(
    "kwargs",
    [{"target_dim": 0}, {"registry_max": 0}, {"target_dim": -4}, {"registry_max": -4}],
    ids=["target_dim-zero", "registry_max-zero", "target_dim-neg", "registry_max-neg"],
)
def test_an_expired_library_outranks_argument_validation(monkeypatch, kwargs):
    _expiring_library(monkeypatch, expired=True)
    with pytest.raises(SCRO.LicenseError, match="Your liscence has expired."):
        SCRO.StandardGridSCRO(dx=0.1, **kwargs)


def test_a_null_engine_handle_surfaces_the_binary_error(monkeypatch):
    real = SCRO._lib()
    lib = types.SimpleNamespace(
        scro_engine_new=lambda *a: 0,
        scro_licence_is_expired=lambda *a: False,
        scro_last_error_code=lambda: 5,
        scro_last_error_message=real.scro_last_error_message,
        scro_free_string=real.scro_free_string,
    )
    monkeypatch.setattr(SCRO, "_lib", lambda: lib)
    with pytest.raises(RuntimeError):
        SCRO.StandardGridSCRO(dx=0.1)


@pytest.mark.parametrize(
    "kwargs",
    [{"target_dim": 0}, {"registry_max": 0}, {"target_dim": -4}, {"registry_max": -4}],
    ids=["target_dim-zero", "registry_max-zero", "target_dim-neg", "registry_max-neg"],
)
def test_a_live_library_still_reports_the_argument_error(monkeypatch, kwargs):
    _expiring_library(monkeypatch, expired=False)
    with pytest.raises(ValueError):
        SCRO.StandardGridSCRO(dx=0.1, **kwargs)
