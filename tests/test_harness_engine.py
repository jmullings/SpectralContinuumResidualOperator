"""Unit tests for engine lifecycle, licence gating and the differential hooks."""
from __future__ import annotations

import copy
import datetime as dt
import math
import warnings

import numpy as np
import pytest

from tests.conftest import SCRO, flat_metric, ones, zeros


SELF_CHECK_KEYS = {
    "registered_states",
    "max_trace_error",
    "min_eigenvalue",
    "max_self_bures_distance",
    "fd4_max_error",
    "warnings_count",
    "warnings",
}


# --------------------------------------------------------------------------- #
# licence
# --------------------------------------------------------------------------- #
def test_licence_expiry_date_is_the_first_of_june_2027():
    assert SCRO.AbstractSCRO.LICENCE_EXPIRY == dt.date(2027, 6, 1)


def test_licence_message_is_verbatim():
    assert SCRO.AbstractSCRO.LICENCE_EXPIRED_MESSAGE == "Your liscence has expired."


def test_licence_is_live_through_june_1_2027_and_dead_after():
    """The window is inclusive of 2027-06-01; the first expired day is 2027-06-02."""
    cls = SCRO.AbstractSCRO
    assert cls.licence_is_expired(dt.date(2027, 5, 31)) is False
    assert cls.licence_is_expired(dt.date(2027, 6, 1)) is False
    assert cls.licence_is_expired(dt.date(2027, 6, 2)) is True
    assert cls.licence_is_expired(dt.date(2028, 1, 1)) is True


def test_licence_expiry_is_a_pure_function_of_the_supplied_date():
    cls = SCRO.AbstractSCRO
    assert cls.licence_is_expired(dt.date(2020, 1, 1)) is cls.licence_is_expired(dt.date(2020, 1, 1))


def test_licence_is_still_live_today():
    assert SCRO.AbstractSCRO.licence_is_expired() is False


def test_library_agrees_on_the_licence_state(library):
    for day in (dt.date(2026, 1, 1), dt.date(2027, 6, 1), dt.date(2027, 6, 2)):
        expected = SCRO.AbstractSCRO.licence_is_expired(day)
        assert bool(library.scro_licence_is_expired(day.year, day.month, day.day)) is expected


def test_engine_construction_succeeds_inside_the_live_window():
    """The constructor consults the binary, which is still inside the window."""
    assert SCRO.AbstractSCRO.licence_is_expired() is False
    assert SCRO.StandardGridSCRO(dx=0.1, target_dim=9) is not None


def test_argument_validation_runs_before_the_binary_is_consulted():
    """``dx`` is rejected in Python, so a nonsense spacing never reaches the library."""
    with pytest.raises(ValueError, match="dx must be a positive finite float"):
        SCRO.HighOrderFD6SCRO(dx=-1.0, target_dim=9)
    with pytest.raises(ValueError, match="target_dim must be a positive int"):
        SCRO.HighOrderFD6SCRO(dx=0.1, target_dim=0)


# --------------------------------------------------------------------------- #
# construction
# --------------------------------------------------------------------------- #
def test_abstract_engine_cannot_be_instantiated():
    with pytest.raises(TypeError):
        SCRO.AbstractSCRO()


@pytest.mark.parametrize(
    "cls,kind",
    [
        (SCRO.StandardGridSCRO, 0),
        (SCRO.HighOrderFD6SCRO, 1),
        (SCRO.FourierSpectralSCRO, 2),
    ],
)
def test_each_scheme_maps_to_its_documented_kind(cls, kind):
    assert cls._KIND == kind
    engine = cls(dx=0.25, target_dim=9)
    assert engine.get_grid_spacing() == pytest.approx(0.25)


def test_grid_spacing_default_and_property(engine):
    assert engine.dx == pytest.approx(0.1)
    assert engine.get_grid_spacing() == pytest.approx(0.1)


def test_engines_are_independent(engine):
    other = SCRO.StandardGridSCRO(dx=0.1, target_dim=9)
    assert engine._h != other._h


def test_deepcopy_produces_a_working_engine(engine):
    clone = copy.deepcopy(engine)
    assert clone is not engine
    assert clone.get_grid_spacing() == pytest.approx(engine.get_grid_spacing())
    assert clone.swi_op_07_stress_energy_conservation(zeros((4,))).operator_id.startswith("OP_07")


def test_deepcopy_carries_the_registered_operator_states(engine):
    """A clone snapshots the registry instead of starting blank."""
    engine.swi_op_07_stress_energy_conservation(zeros((4,)))
    before = engine.run_self_check()["registered_states"]
    clone = copy.deepcopy(engine)
    assert clone.run_self_check()["registered_states"] == before
    clone.swi_op_01_einstein_field(zeros((4, 4)), zeros((4, 4)))
    assert clone.run_self_check()["registered_states"] >= before


def test_explicit_destruction_is_idempotent(engine):
    engine.__del__()
    engine.__del__()


def test_destroyed_engines_release_their_handles(engine):
    """A freed handle is reclaimed, so a new engine may reuse the address."""
    for _ in range(8):
        SCRO.StandardGridSCRO(dx=0.1, target_dim=9).__del__()
    assert engine.swi_op_07_stress_energy_conservation(zeros((4,))).operator_id.startswith("OP_07")


# --------------------------------------------------------------------------- #
# self-check
# --------------------------------------------------------------------------- #
def test_self_check_reports_every_documented_key(engine):
    report = engine.run_self_check()
    assert set(report) == SELF_CHECK_KEYS


def test_fresh_engine_has_an_empty_registry(engine):
    report = engine.run_self_check()
    assert report["registered_states"] == 0
    assert report["max_self_bures_distance"] == pytest.approx(0.0)


def test_self_check_fd4_error_is_small(engine):
    assert 0.0 <= engine.run_self_check()["fd4_max_error"] < 1e-4


def test_self_check_records_operator_calls(engine):
    for _ in range(5):
        engine.swi_op_07_stress_energy_conservation(zeros((4,)))
    report = engine.run_self_check()
    assert report["registered_states"] >= 1
    assert report["max_trace_error"] == pytest.approx(0.0, abs=1e-12)
    assert report["min_eigenvalue"] >= -1e-12


def test_self_check_warnings_are_reported_not_raised(engine):
    # OP_07 deliberately reports on rank-1 states; this test exercises the reporting path,
    # so it captures the documented SCROSelfCheckWarning rather than letting it leak.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SCRO.SCROSelfCheckWarning)
        for _ in range(5):
            engine.swi_op_07_stress_energy_conservation(ones((4,)))
        report = engine.run_self_check()
    assert isinstance(report["warnings"], list)
    assert report["warnings_count"] == len(report["warnings"])
    assert all(issubclass(w.category, SCRO.SCROSelfCheckWarning) for w in caught)


def test_self_check_is_repeatable(engine):
    engine.swi_op_09_matter_euler_lagrange(zeros(), zeros())
    first = engine.run_self_check()
    second = engine.run_self_check()
    assert first["registered_states"] == second["registered_states"]


# --------------------------------------------------------------------------- #
# differential hooks
# --------------------------------------------------------------------------- #
def test_axis_helper_normalises_negative_axes(engine):
    ramp = np.broadcast_to(np.linspace(-1.0, 1.0, 6)[None, None, :], (6, 6, 6))
    assert np.array_equal(
        engine.compute_spatial_derivative(ramp, -1, 0.1),
        engine.compute_spatial_derivative(ramp, 2, 0.1),
    )
    assert np.abs(engine.compute_spatial_derivative(ramp, -1, 0.1)).max() > 0.0


def test_axis_helper_rejects_out_of_bounds_axes(engine):
    with pytest.raises(ValueError):
        engine.compute_spatial_derivative(zeros(), 3, 0.1)
    with pytest.raises(ValueError):
        engine.compute_spatial_derivative(zeros(), -4, 0.1)


def test_derivative_of_a_constant_field_vanishes(engine):
    for axis in range(3):
        derivative = engine.compute_spatial_derivative(ones(), axis, 0.1)
        assert np.allclose(derivative, 0.0, atol=1e-12)


def test_second_derivative_of_a_constant_field_vanishes(engine):
    got = engine.compute_second_derivative(np.full((16, 16, 16), -2.5), 2, 0.1)
    assert np.array_equal(got, np.zeros((16, 16, 16)))


def test_second_derivative_stays_finite_on_a_ramp(engine):
    ramp = np.broadcast_to(np.linspace(-1.0, 1.0, 16)[None, :, None], (16, 16, 16))
    got = engine.compute_second_derivative(ramp.copy(), 1, 0.1)
    assert got.shape == (16, 16, 16)
    assert np.isfinite(got).all()


def test_derivative_scales_linearly_with_amplitude(engine):
    ramp = np.broadcast_to(np.linspace(-1.0, 1.0, 6)[None, None, :], (6, 6, 6))
    base = engine.compute_spatial_derivative(ramp, 2, 0.1)
    scaled = engine.compute_spatial_derivative(7.0 * ramp, 2, 0.1)
    assert np.allclose(scaled, 7.0 * base, atol=1e-10)


def test_derivative_respects_the_grid_spacing(engine):
    ramp = np.broadcast_to(np.linspace(-1.0, 1.0, 6)[None, None, :], (6, 6, 6))
    coarse = engine.compute_spatial_derivative(ramp, 2, dx=0.2)
    fine = engine.compute_spatial_derivative(ramp, 2, dx=0.1)
    assert np.allclose(fine, 2.0 * coarse, atol=1e-10)


SPATIAL = (6, 6, 6)


def flat_3metric(shape=SPATIAL):
    g = np.zeros((3, 3) + tuple(shape))
    for i in range(3):
        g[i, i] = 1.0
    return g


def test_christoffel_symbols_vanish_for_a_flat_metric(any_engine):
    assert np.abs(any_engine.christoffel_symbols(flat_3metric(), 0.1)).max() < 1e-12


def test_ricci_tensor_vanishes_for_a_flat_metric(any_engine):
    assert np.abs(any_engine.ricci_tensor(flat_3metric(), 0.1)).max() < 1e-10


def test_ricci_tensor_is_symmetric(engine):
    metric = flat_3metric()
    metric[0, 1] = metric[1, 0] = 1e-4
    ricci = engine.ricci_tensor(metric, 0.1)
    assert ricci.shape[:2] == (3, 3)
    assert np.allclose(ricci[0, 1], ricci[1, 0], atol=1e-8)


def test_covariant_divergence_of_a_constant_stress_tensor_vanishes(engine):
    T = np.zeros((3, 3) + SPATIAL)
    for i in range(3):
        T[i, i] = 1.0
    divergence = engine.covariant_divergence_mixed(T, flat_3metric(), 0.1)
    assert np.allclose(divergence, 0.0, atol=1e-10)


def test_lapse_hessian_of_a_constant_lapse_vanishes(engine):
    hessian = engine.lapse_hessian(np.ones(SPATIAL), flat_3metric(), 0.1)
    assert np.allclose(hessian, 0.0, atol=1e-10)


def test_op_11_vanishes_on_a_flat_4d_grid(engine):
    g = np.broadcast_to(np.diag([-1.0, 1.0, 1.0, 1.0])[:, :, None, None, None],
                        (4, 4) + SPATIAL).copy()
    record = engine.swi_op_11_curvature_4d_residual(g, dx=0.1)
    assert record.status == "PASS"
    assert record.max_abs_residual < 1e-10


def test_op_11_detects_a_nonzero_4d_curvature(engine):
    dx = 0.1
    coord = (np.arange(SPATIAL[0]) * dx)[None, None, :]
    g = np.broadcast_to(np.diag([-1.0, 1.0, 1.0, 1.0])[:, :, None, None, None],
                        (4, 4) + SPATIAL).copy()
    g[0, 0] = g[0, 0] * (1.0 + 1e-3 * np.cos(np.broadcast_to(coord, SPATIAL)))
    record = engine.swi_op_11_curvature_4d_residual(g, T_munu=np.zeros_like(g), dx=dx)
    assert record.max_abs_residual > 0.0


def test_hooks_reject_a_4d_metric(engine):
    """The geometric hooks take 3-D spatial tensors, not spacetime ones."""
    with pytest.raises(ValueError, match="leading axes of length 3"):
        engine.ricci_tensor(flat_metric(), 0.1)


def test_latent_comparison_of_a_token_with_itself_is_zero(engine):
    record = engine.swi_op_07_stress_energy_conservation(zeros((4,)))
    token = record.latent_operator_token
    result = engine.compare_latent_states(token, token)
    assert result["bures_distance"] == pytest.approx(0.0, abs=1e-12)


def test_latent_comparison_is_symmetric(engine):
    first = engine.swi_op_07_stress_energy_conservation(zeros((4,))).latent_operator_token
    second = engine.swi_op_07_stress_energy_conservation(ones((4,))).latent_operator_token
    forward = engine.compare_latent_states(first, second)["bures_distance"]
    backward = engine.compare_latent_states(second, first)["bures_distance"]
    assert math.isclose(forward, backward, abs_tol=1e-12)


def test_latent_tokens_differ_between_operators(engine):
    a = engine.swi_op_07_stress_energy_conservation(zeros((4,))).latent_operator_token
    b = engine.swi_op_01_einstein_field(zeros((4, 4)), zeros((4, 4))).latent_operator_token
    assert a != b
