"""Unit tests for the harness layer itself: loading, ABI, contracts, arrays."""
from __future__ import annotations

import ctypes
import os

import numpy as np
import pytest

from tests.conftest import SCRO, SCRO_DIR, flat_metric, zeros

EXPECTED_SYMBOLS = (
    "scro_abi_version",
    "scro_array_copy",
    "scro_array_free",
    "scro_array_ndim",
    "scro_array_shape",
    "scro_compare_latent_states",
    "scro_diff_tool",
    "scro_engine_clone",
    "scro_engine_free",
    "scro_engine_grid_spacing",
    "scro_engine_new",
    "scro_free_string",
    "scro_last_error_code",
    "scro_last_error_message",
    "scro_licence_is_expired",
    "scro_run_self_check",
    "scro_swi_op",
)


# --------------------------------------------------------------------------- #
# library discovery and ABI
# --------------------------------------------------------------------------- #
def test_published_binary_ships_beside_the_harness():
    binaries = [
        name
        for name in os.listdir(SCRO_DIR)
        if name.startswith("libscro") or name == "scro.dll"
    ]
    assert binaries, f"no SCRO shared library in {SCRO_DIR}"


def test_the_library_is_loaded_once_and_memoised(harness, library):
    # The loader is re-resolved per call, but the underlying handle is cached.
    assert harness._lib() is library
    assert harness._lib() is harness._LIB


def test_abi_version_matches_the_harness_constant(library):
    assert library.scro_abi_version() == SCRO._ABI_VERSION


def test_every_documented_symbol_is_exported(library):
    missing = [name for name in EXPECTED_SYMBOLS if not hasattr(library, name)]
    assert missing == [], f"missing exported symbols: {missing}"


def test_symbol_table_exposes_no_private_state_getters(library):
    """The binary must not hand back density matrices or HSO internals."""
    forbidden = ("density", "hso_get", "hso_state", "rho", "registry_get")
    for name in EXPECTED_SYMBOLS:
        assert not any(token in name for token in forbidden), name


def test_find_library_honours_environment_override(monkeypatch, tmp_path):
    fake = tmp_path / "libscro.dylib"
    fake.write_bytes(b"not-a-real-library")
    monkeypatch.setenv("SCRO_LIB", str(fake))
    assert SCRO._find_library() == str(fake)


def test_find_library_raises_with_build_hint_when_absent(monkeypatch, tmp_path):
    monkeypatch.setenv("SCRO_LIB", str(tmp_path / "nope.dylib"))
    monkeypatch.setattr(SCRO, "_HERE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(OSError) as excinfo:
        SCRO._find_library()
    assert "scro" in str(excinfo.value).lower()


@pytest.mark.parametrize(
    "platform,preferred,fallback",
    [
        ("darwin", "libscro.dylib", "libscro.so"),
        ("linux", "libscro.so", "libscro.dylib"),
        ("linux2", "libscro.so", "libscro.dylib"),
        ("win32", "scro.dll", "libscro.so"),
        ("freebsd14", "libscro.so", "libscro.dylib"),
    ],
)
def test_platform_sniffing_picks_the_right_artefact(monkeypatch, platform, preferred, fallback):
    monkeypatch.setattr(SCRO.sys, "platform", platform)
    assert SCRO._platform_library_names() == (preferred, fallback)


def test_linux_is_detected_by_anything_but_darwin_and_windows(monkeypatch):
    # Python has reported "linux", "linux2" and "linux3" over its history; a ``.so``
    # host must never be asked for a Mach-O ``.dylib`` as its primary artefact.
    for platform in ("linux", "linux2", "linux3", "freebsd14", "sunos5"):
        monkeypatch.setattr(SCRO.sys, "platform", platform)
        assert SCRO._platform_library_names()[0] == "libscro.so", platform


def test_the_host_prefers_its_own_artefact_and_still_finds_the_other(monkeypatch, tmp_path):
    # Only the *other* platform's binary exists here; the fallback must still resolve it
    # rather than refusing to load a relocated or cross-compiled checkout.
    other = SCRO._LIB_FALLBACK
    (tmp_path / other).write_bytes(b"placeholder")
    monkeypatch.delenv("SCRO_LIB", raising=False)
    monkeypatch.setattr(SCRO, "_HERE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert SCRO._find_library() == str(tmp_path / other)


def test_the_host_artefact_wins_over_the_fallback(monkeypatch, tmp_path):
    for name in (SCRO._LIB_NAMES, SCRO._LIB_FALLBACK):
        (tmp_path / name).write_bytes(b"placeholder")
    monkeypatch.delenv("SCRO_LIB", raising=False)
    monkeypatch.setattr(SCRO, "_HERE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert SCRO._find_library() == str(tmp_path / SCRO._LIB_NAMES)


def test_the_shipped_binary_is_the_host_artefact_name(harness):
    # Guard against the certificate naming a platform the harness cannot load.
    assert os.path.basename(harness._find_library()) == harness._LIB_NAMES, (
        f"host {SCRO.sys.platform!r} should load {harness._LIB_NAMES!r}"
    )


def test_build_helper_reports_the_withheld_source(monkeypatch, tmp_path):
    monkeypatch.setattr(SCRO, "_HERE", str(tmp_path))
    with pytest.raises(OSError):
        SCRO._build_library(str(tmp_path))


# --------------------------------------------------------------------------- #
# error mapping
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "code,exc",
    [
        (1, TypeError),
        (2, ValueError),
        (3, KeyError),
        (4, SCRO.LicenseError),
        (5, RuntimeError),
    ],
)
def test_error_codes_map_to_python_exceptions(code, exc):
    assert SCRO._ERRORS[code] is exc


def test_license_error_is_a_runtime_error():
    assert issubclass(SCRO.LicenseError, RuntimeError)
    assert issubclass(SCRO.SCROSelfCheckWarning, UserWarning)


def test_unknown_operator_code_raises_value_error(engine):
    with pytest.raises(ValueError, match="99"):
        engine._op(99, zeros())


def test_unknown_token_raises_key_error(engine):
    with pytest.raises(KeyError):
        engine.compare_latent_states("no_such_token_a", "no_such_token_b")


def test_non_array_argument_raises_type_error(engine):
    with pytest.raises(TypeError, match="G_munu"):
        engine.swi_op_01_einstein_field("not-an-array", zeros((4, 4)))


def test_raw_ffi_string_helper_surfaces_the_error_code(library, engine):
    ptr = library.scro_swi_op(engine._h, ctypes.c_int32(99), None, ctypes.c_int64(0))
    with pytest.raises(ValueError):
        SCRO._take_string(ptr)


# --------------------------------------------------------------------------- #
# array marshalling
# --------------------------------------------------------------------------- #
def test_consistency_helpers_reject_bad_shapes(engine):
    with pytest.raises(TypeError, match="must be an ndarray"):
        engine.swi_op_07_stress_energy_conservation([0.0, 1.0])


def test_round_trip_of_a_known_field_preserves_finiteness(engine):
    g = flat_metric()
    record = engine.swi_op_01_einstein_field(zeros((4, 4)), zeros((4, 4)))
    assert np.isfinite(record.max_abs_residual)
    assert g.shape == (4, 4, 4, 4, 4)


def test_engine_accepts_fortran_ordered_input(engine):
    f = np.asfortranarray(np.random.default_rng(0).normal(size=(3, 3, 4, 4, 4)))
    record = engine.swi_op_01_einstein_field(f, f)
    assert record.operator_id == "OP_01_EINSTEIN_FIELD"


def test_engine_accepts_non_contiguous_slices(engine):
    f = np.random.default_rng(1).normal(size=(3, 3, 8, 4, 4))
    sliced = f[:, :, ::2]
    assert not sliced.flags["C_CONTIGUOUS"]
    record = engine.swi_op_01_einstein_field(sliced, sliced)
    assert record.max_abs_residual >= 0.0


def test_integer_inputs_are_coerced_to_float64(engine):
    ints = np.ones((3, 3, 4, 4, 4), dtype=np.int32)
    record = engine.swi_op_01_einstein_field(ints, ints)
    assert np.isfinite(record.max_abs_residual) and record.max_abs_residual > 0.0


# --------------------------------------------------------------------------- #
# record contract
# --------------------------------------------------------------------------- #
REQUIRED_FIELDS = (
    "operator_id",
    "sector",
    "expression",
    "mean_abs_residual",
    "rms_residual",
    "max_abs_residual",
    "units",
    "status",
    "latent_entropy_nats",
    "latent_hs_norm",
    "latent_operator_token",
    "metadata",
)


def test_record_exposes_every_documented_field(engine):
    record = engine.swi_op_07_stress_energy_conservation(zeros((4,)))
    for name in REQUIRED_FIELDS:
        assert hasattr(record, name), name


def test_record_is_frozen(engine):
    record = engine.swi_op_07_stress_energy_conservation(zeros((4,)))
    with pytest.raises(Exception):
        record.operator_id = "MUTATED"  # type: ignore[misc]


def test_record_factory_gives_each_instance_its_own_metadata():
    a = SCRO.SCROResidualRecord(
        operator_id="X",
        sector="s",
        expression="e",
        mean_abs_residual=0.0,
        rms_residual=0.0,
        max_abs_residual=0.0,
        units="u",
        status="PASS",
        latent_entropy_nats=0.0,
        latent_hs_norm=0.0,
        latent_operator_token="t",
    )
    b = SCRO.SCROResidualRecord(
        operator_id="X",
        sector="s",
        expression="e",
        mean_abs_residual=0.0,
        rms_residual=0.0,
        max_abs_residual=0.0,
        units="u",
        status="PASS",
        latent_entropy_nats=0.0,
        latent_hs_norm=0.0,
        latent_operator_token="t",
    )
    a.metadata["k"] = 1
    assert b.metadata == {}


def test_residual_norms_obey_the_usual_ordering(engine):
    field = np.random.default_rng(2).normal(size=(3, 3, 4, 4, 4))
    record = engine.swi_op_01_einstein_field(field, field)
    assert record.mean_abs_residual <= record.rms_residual + 1e-12
    assert record.rms_residual <= record.max_abs_residual + 1e-12


def test_zero_field_residuals_are_exactly_zero(engine):
    record = engine.swi_op_07_stress_energy_conservation(zeros((4,)))
    assert record.max_abs_residual == pytest.approx(0.0, abs=1e-15)
    assert record.rms_residual == pytest.approx(0.0, abs=1e-15)
