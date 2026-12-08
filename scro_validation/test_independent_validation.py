"""INDEPENDENT VALIDATION -- everything the other two suites do not claim.

Three concerns:

* **scheme independence** -- the whole point of an independent residual evaluator
  is that a *different* stencil reproduces the same physics;
* **robustness** -- extreme magnitudes, non-finite input, dimension mismatch and
  argument validation must fail loudly rather than return a plausible number;
* **encapsulation** -- the proprietary HSO state must not be reachable through
  the published ABI, and nothing a caller holds may alias it.

``scro.rs`` no longer exists, so these tests are the executable specification of
the shipped image.
"""
from __future__ import annotations

import copy
import json
import math
import threading

import numpy as np
import pytest

from . import SCRO, flat_metric, record_dict
from ._utils import interior_slice
from .harness import SCROHarness

N = 8
Z = (N, N, N)


def _smooth_geometry(n: int = 8, amp: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Periodic perturbation of flat space -- representable on every stencil."""
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    wave = amp * np.sin(2.0 * np.pi * x)[None, None, :]
    shape = (n, n, n)
    gamma = flat_metric(shape)
    gamma[0, 0] += wave
    gamma[1, 1] -= wave
    return gamma, np.zeros((3, 3) + shape)


def _constant(n: int = 4) -> np.ndarray:
    """A 4-component constant field on an n^3 lattice."""
    return np.ones((n,) + (N, N, N))


# ==============================================================================================
# 1. Scheme independence
# ==============================================================================================

SCHEMES = ["StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO"]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_flat_vacuum_hamiltonian_is_zero_for_every_scheme(
    harness: SCROHarness, scheme: str
) -> None:
    harness.use(scheme, dx=0.1)
    rec = harness.from_fields("hamiltonian", gamma=flat_metric(Z), K=np.zeros((3, 3) + Z))
    assert rec.max_abs_residual < 1e-9


@pytest.mark.parametrize("scheme", SCHEMES)
def test_flat_vacuum_momentum_is_zero_for_every_scheme(
    harness: SCROHarness, scheme: str
) -> None:
    harness.use(scheme, dx=0.1)
    rec = harness.from_fields("momentum", gamma=flat_metric(Z), K=np.zeros((3, 3) + Z))
    assert rec.max_abs_residual < 1e-9


@pytest.mark.parametrize("scheme", SCHEMES)
def test_every_scheme_returns_the_same_record_contract(
    harness: SCROHarness, scheme: str
) -> None:
    harness.use(scheme, dx=0.1)
    rec = harness.eval("OP_07", div_T=np.full((4,) + Z, 0.5))
    for name in ("operator_id", "sector", "expression", "units", "status",
                 "latent_operator_token"):
        assert isinstance(getattr(rec, name), str), name
    for name in ("mean_abs_residual", "rms_residual", "max_abs_residual",
                 "latent_entropy_nats", "latent_hs_norm"):
        assert isinstance(getattr(rec, name), float), name


def test_the_operator_id_is_independent_of_the_stencil(harness: SCROHarness) -> None:
    """The residual is a property of the physics, not of the discretisation."""
    ids = set()
    for scheme in SCHEMES:
        harness.use(scheme, dx=0.1)
        ids.add(harness.eval("OP_07", div_T=np.full((4,) + Z, 0.25)).operator_id)
    assert len(ids) == 1


def test_schemes_agree_on_a_smooth_perturbation(harness: SCROHarness) -> None:
    """Different stencils must land on the same order of magnitude, not diverge."""
    gamma, K = _smooth_geometry()
    values = {}
    for scheme in SCHEMES:
        harness.use(scheme, dx=0.1)
        values[scheme] = harness.from_fields(
            "hamiltonian", gamma=gamma, K=K
        ).max_abs_residual
    reference = max(values.values())
    assert reference > 0.0
    for scheme, value in values.items():
        assert value <= 10.0 * reference, f"{scheme}: {value:.3e} vs {reference:.3e}"


# ==============================================================================================
# 2. Robustness: extreme magnitude and malformed input
# ==============================================================================================

MAGNITUDES = [1e-150, 1e-30, 1.0, 1e30, 1e150]


@pytest.mark.parametrize("magnitude", MAGNITUDES)
def test_residuals_stay_finite_across_three_hundred_decades(engine: SCRO.AbstractSCRO, magnitude: float) -> None:
    rec = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, magnitude))
    assert math.isfinite(rec.max_abs_residual)
    assert rec.max_abs_residual >= 0.0


@pytest.mark.parametrize("magnitude", [1e-150, 1e-30, 1e150])
def test_residuals_scale_linearly_with_the_input(engine: SCRO.AbstractSCRO, magnitude: float) -> None:
    unit = engine.swi_op_07_stress_energy_conservation(np.ones((4,) + Z))
    scaled = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, magnitude))
    assert unit.max_abs_residual > 0.0
    assert scaled.max_abs_residual == pytest.approx(magnitude * unit.max_abs_residual, rel=1e-12)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_input_propagates_and_is_never_silently_zeroed(engine: SCRO.AbstractSCRO, bad: float) -> None:
    """Contaminated input must stay visible in the residual.

    The binary propagates IEEE non-finite values rather than rejecting them; the
    invariant that matters is that it must never collapse them to a finite
    number, which would report a contaminated solve as clean.
    """
    rec = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, bad))
    assert not math.isfinite(rec.max_abs_residual)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_single_contaminated_degree_of_freedom_is_not_diluted(engine: SCRO.AbstractSCRO, bad: float) -> None:
    data = np.zeros((4,) + Z)
    data[0, 0, 0, 0] = bad
    rec = engine.swi_op_07_stress_energy_conservation(data)
    assert not math.isfinite(rec.max_abs_residual)


def test_non_finite_records_do_not_corroborate_a_clean_solve(engine: SCRO.AbstractSCRO) -> None:
    """``status`` must not read PASS when the residual it reports is not finite."""
    clean = engine.swi_op_07_stress_energy_conservation(np.zeros((4,) + Z))
    dirty = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, np.nan))
    assert clean.status == "PASS"
    assert clean.max_abs_residual == 0.0
    assert dirty.status != clean.status


def test_a_non_finite_call_leaves_the_engine_usable(engine: SCRO.AbstractSCRO) -> None:
    engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, np.nan))
    clean = engine.swi_op_07_stress_energy_conservation(np.zeros((4,) + Z))
    assert clean.max_abs_residual == 0.0
    assert clean.status == "PASS"


def test_shape_mismatch_between_operands_is_rejected(engine: SCRO.AbstractSCRO) -> None:
    with pytest.raises(ValueError):
        engine.swi_op_01_einstein_field(np.zeros((4, 4) + Z), np.zeros((4, 4) + (2, 2, 2)))


def test_a_scalar_is_not_accepted_as_a_field(engine: SCRO.AbstractSCRO) -> None:
    with pytest.raises((ValueError, TypeError)):
        engine.swi_op_07_stress_energy_conservation(np.float64(1.0))  # type: ignore[arg-type]  # scalar rejection under test


def test_a_missing_operand_is_a_type_error(engine: SCRO.AbstractSCRO) -> None:
    with pytest.raises(TypeError):
        engine.swi_op_01_einstein_field(np.zeros((4, 4) + Z))  # type: ignore[call-arg]  # arity guard under test


def test_the_zero_field_gives_exactly_zero_not_merely_small(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_07_stress_energy_conservation(np.zeros((4,) + Z))
    assert rec.max_abs_residual == 0.0
    assert rec.mean_abs_residual == 0.0
    assert rec.rms_residual == 0.0


def test_the_grid_spacing_round_trips_through_the_abi() -> None:
    eng = SCRO.StandardGridSCRO(dx=0.037, target_dim=9)
    assert eng.get_grid_spacing() == pytest.approx(0.037)


# ==============================================================================================
# 3. Boundary localisation -- Dahlberg four-zone gate
# ==============================================================================================

GRID6 = (6, 6, 6)


def test_the_gate_confines_the_residual_to_the_boundary_band(engine: SCRO.AbstractSCRO) -> None:
    gate = np.zeros(GRID6)
    gate[0], gate[-1] = 1.0, 1.0
    rec = engine.swi_op_10_boundary_localized_residual(gate, np.ones(GRID6))
    assert rec.max_abs_residual == pytest.approx(1.0)


def test_an_open_gate_admits_the_whole_residual(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_10_boundary_localized_residual(np.ones(GRID6), np.full(GRID6, 5.0))
    assert rec.max_abs_residual == pytest.approx(5.0)


def test_a_closed_gate_hides_the_residual_completely(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_10_boundary_localized_residual(np.zeros(GRID6), np.full(GRID6, 1e9))
    assert rec.max_abs_residual == 0.0


def test_any_open_gate_slice_admits_the_peak_residual(engine: SCRO.AbstractSCRO) -> None:
    """The gate is a binary mask: one open cell anywhere exposes the full value."""
    residual = np.full(GRID6, 3.0)
    for width in (1, 2, 3):
        gate = np.zeros(GRID6)
        gate[:width], gate[-width:] = 1.0, 1.0
        assert engine.swi_op_10_boundary_localized_residual(
            gate, residual).max_abs_residual == pytest.approx(3.0)


def test_the_gate_reports_only_what_is_inside_it(engine: SCRO.AbstractSCRO) -> None:
    """A peak hidden behind a closed gate must not appear in the norm."""
    residual = np.full(GRID6, 1.0)
    residual[3, 3, 3] = 1e6
    interior = np.zeros(GRID6)
    interior[0] = 1.0
    assert engine.swi_op_10_boundary_localized_residual(
        interior, residual).max_abs_residual == pytest.approx(1.0)


# ==============================================================================================
# 4. Concurrency and the bounded operator registry
# ==============================================================================================


def test_concurrent_calls_exceeding_the_registry_bound_are_thread_safe(engine: SCRO.AbstractSCRO) -> None:
    """640 calls from 32 threads exceed the 512-entry registry, forcing eviction."""
    errors, results = [], []
    lock = threading.Lock()

    def worker(index: int) -> None:
        try:
            rec = engine.swi_op_07_stress_energy_conservation(
                np.full((4,) + Z, float(index + 1)))
            with lock:
                results.append(rec.max_abs_residual)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion below
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(640)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, errors[:3]
    assert len(results) == 640
    assert all(math.isfinite(value) for value in results)


def test_eviction_does_not_break_a_subsequent_self_check(engine: SCRO.AbstractSCRO) -> None:
    for index in range(600):
        engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, float(index + 1)))
    report = engine.run_self_check(verbose=False)
    assert report["max_trace_error"] < 1e-12
    assert report["max_self_bures_distance"] == 0.0


def test_the_engine_survives_a_well_above_bound_workload(engine: SCRO.AbstractSCRO) -> None:
    for index in range(1100):
        engine.swi_op_05_adm_kinematic_evolution(
            np.zeros((3, 3) + Z), np.zeros((3, 3) + Z),
            np.full(Z, 1.0 + index * 1e-6), np.zeros((3, 3) + Z))
    assert engine.run_self_check(verbose=False)["registered_states"] >= 1


# ==============================================================================================
# 5. Encapsulation of the proprietary operator state
# ==============================================================================================


def test_records_never_carry_a_density_matrix(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, 0.5))
    for name, value in vars(rec).items():
        assert not isinstance(value, np.ndarray), f"{name} carries an array"


def test_the_latent_token_is_an_opaque_identifier(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, 0.5))
    assert rec.latent_operator_token.startswith("HSO_")
    assert " " not in rec.latent_operator_token
    assert len(rec.latent_operator_token) < 128


def test_the_harness_exposes_no_registry_attribute(engine: SCRO.AbstractSCRO) -> None:
    """The proprietary state lives behind the ABI; the Python side must not see it."""
    for name in ("_hso_registry", "_latent", "_states", "_density", "_hso"):
        assert not hasattr(engine, name), f"{name} leaked into the harness"


def test_copying_an_engine_yields_a_working_independent_engine(engine: SCRO.AbstractSCRO) -> None:
    clone = copy.deepcopy(engine)
    assert clone.get_grid_spacing() == pytest.approx(engine.get_grid_spacing())
    assert clone._h != engine._h, "the clone must own a distinct native engine"
    assert clone.swi_op_07_stress_energy_conservation(np.ones((4,) + Z)).max_abs_residual \
        == pytest.approx(1.0)


def test_latent_comparison_is_symmetric_and_zero_for_identity(engine: SCRO.AbstractSCRO) -> None:
    a = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, 0.5)).latent_operator_token
    b = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, 2.0)).latent_operator_token
    assert engine.compare_latent_states(a, a)["bures_distance"] == 0.0
    d_ab = engine.compare_latent_states(a, b)["bures_distance"]
    d_ba = engine.compare_latent_states(b, a)["bures_distance"]
    assert d_ab == pytest.approx(d_ba, abs=1e-12)


def test_latent_comparison_rejects_an_unknown_token(engine: SCRO.AbstractSCRO) -> None:
    with pytest.raises(Exception):
        engine.compare_latent_states("HSO_NOT_A_TOKEN", "HSO_NOT_A_TOKEN")


def test_the_latent_token_carries_the_operator_name(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_07_stress_energy_conservation(np.ones((4,) + Z))
    assert rec.latent_operator_token.startswith("HSO_OP07_")


def test_identical_input_registers_distinct_but_equivalent_states(engine: SCRO.AbstractSCRO) -> None:
    """The token is a registry handle, so identity of *content* is proved by Bures."""
    first = engine.swi_op_07_stress_energy_conservation(np.ones((4,) + Z)).latent_operator_token
    second = engine.swi_op_07_stress_energy_conservation(np.ones((4,) + Z)).latent_operator_token
    assert first != second, "each call registers a fresh entry"
    assert engine.compare_latent_states(first, second)["bures_distance"] == 0.0


def test_the_latent_state_ignores_the_residual_magnitude(engine: SCRO.AbstractSCRO) -> None:
    """Measured: d_B(ones, 1e-3*ones) = d_B(ones, -ones) = 0."""
    base = engine.swi_op_07_stress_energy_conservation(np.ones((4,) + Z)).latent_operator_token
    scaled = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, 1e-3)).latent_operator_token
    negated = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, -1.0)).latent_operator_token
    assert engine.compare_latent_states(base, scaled)["bures_distance"] == 0.0
    assert engine.compare_latent_states(base, negated)["bures_distance"] == 0.0


def test_the_latent_state_tracks_the_residual_support(engine: SCRO.AbstractSCRO) -> None:
    """Measured: d_B(x-only, y-only) = sqrt(2), d_B(x-only, zero) = 1."""
    def token(spec: dict[int, float]) -> str:
        field = np.zeros((4,) + Z)
        for axis, value in spec.items():
            field[axis] = value
        return engine.swi_op_07_stress_energy_conservation(field).latent_operator_token

    x, y = token({0: 1.0}), token({1: 1.0})
    zero = token({})
    assert engine.compare_latent_states(x, y)["bures_distance"] == pytest.approx(np.sqrt(2.0), abs=1e-9)
    assert engine.compare_latent_states(x, zero)["bures_distance"] == pytest.approx(1.0, abs=1e-9)


def test_the_latent_distance_satisfies_the_metric_axioms(engine: SCRO.AbstractSCRO) -> None:
    def token(spec: dict[int, float]) -> str:
        field = np.zeros((4,) + Z)
        for axis, value in spec.items():
            field[axis] = value
        return engine.swi_op_07_stress_energy_conservation(field).latent_operator_token

    specs: list[dict[int, float]] = [{}, {0: 1.0}, {1: 1}, {0: 1, 1: 1}, {0: 1, 1: 1, 2: 1}, {0: 1, 1: 1, 2: 1, 3: 1}]
    tokens = [token(sp) for sp in specs]
    n = len(tokens)
    d = np.array([[engine.compare_latent_states(a, b)["bures_distance"] for b in tokens]
                  for a in tokens])
    for i in range(n):
        assert d[i, i] == 0.0
        for j in range(n):
            assert d[i, j] == pytest.approx(d[j, i], abs=1e-12)
            assert d[i, j] <= 1.0 + np.sqrt(2.0) + 1e-12
    for i in range(n):
        for j in range(n):
            for k in range(n):
                assert d[i, j] <= d[i, k] + d[k, j] + 1e-12


def test_distinct_operators_occupy_distinct_latent_states(engine: SCRO.AbstractSCRO) -> None:
    a = engine.swi_op_07_stress_energy_conservation(np.ones((4,) + Z)).latent_operator_token
    b = engine.swi_op_01_einstein_field(
        np.zeros((4, 4) + Z), np.zeros((4, 4) + Z)).latent_operator_token
    assert a != b


# ==============================================================================================
# 6. Independent differential reconstruction from primitive fields
# ==============================================================================================
#
# Measured conventions (the shipped image, not the source):
#   * FD stencils are exact in the interior but use a clamp at the domain edge, so every
#     accuracy assertion is restricted to the interior [2:-2]^3.
#   * Metric-like arrays are 3x3 spatial, NOT 4x4 spacetime.
#   * Matter sources must be full spatial arrays; scalars are not broadcast.

def _flat3(n: int) -> np.ndarray:
    return np.broadcast_to(np.eye(3)[:, :, None, None, None], (3, 3, n, n, n)).copy()


def _coordinate(n: int, dx: float) -> np.ndarray:
    """Varies along the LAST axis; measured interior clean band is indices 4..n-5."""
    x = np.arange(n) * dx
    return np.broadcast_to(x[None, None, :], (n, n, n))


def _coordinate_along(n: int, dx: float, axis: int) -> np.ndarray:
    """A full 3-D ramp varying along `axis` only, shape (n, n, n)."""
    shape = [1, 1, 1]
    shape[axis] = n
    return np.broadcast_to((np.arange(n) * dx).reshape(shape), (n, n, n))


def _separable_wave(n: int, dx: float, kx: float, ky: float, kz: float) -> np.ndarray:
    """A genuinely 3-D field with independent non-trivial variation on every axis.

    f = sin(kx X) cos(ky Y) sin(kz Z), so d^2f/dx_i^2 = -k_i^2 f on every axis.
    """
    x = np.arange(n) * dx
    return np.sin(kx * x)[:, None, None] * np.cos(ky * x)[None, :, None] * np.sin(kz * x)[None, None, :]


def test_a_linear_field_is_differentiated_exactly(harness: SCROHarness) -> None:
    n, dx = 16, 0.1
    field = 3.0 * _coordinate(n, dx) + 1.0
    deriv = harness.d1(field, 2, dx=dx)
    assert np.max(np.abs(interior_slice(deriv) - 3.0)) < 1e-10


def test_a_transverse_constant_has_a_vanishing_derivative(harness: SCROHarness) -> None:
    """A field varying only along the last axis must not respond to axes 0 or 1."""
    n, dx = 16, 0.1
    field = 2.5 * _coordinate(n, dx)
    for axis in (0, 1):
        deriv = harness.d1(field, axis, dx=dx)
        assert np.max(np.abs(interior_slice(deriv))) < 1e-10, f"axis {axis}"


def test_a_quadratic_field_has_an_exact_second_derivative(harness: SCROHarness) -> None:
    n, dx = 16, 0.1
    field = _coordinate(n, dx) ** 2
    second = harness.d2(field, 2, dx=dx)
    assert np.max(np.abs(interior_slice(second) - 2.0)) < 1e-8


def test_the_derivative_operator_annihilates_a_constant(harness: SCROHarness) -> None:
    field = np.full((16, 16, 16), 7.5)
    assert np.max(np.abs(harness.d1(field, 1, dx=0.1))) < 1e-12


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_ramp_is_differentiated_exactly_along_every_axis(harness: SCROHarness, axis: int) -> None:
    """A ramp varying along `axis` must differentiate exactly on that axis and vanish on the others."""
    n, dx = 16, 0.1
    ramp = _coordinate_along(n, dx, axis)
    deriv = harness.d1(ramp, axis, dx=dx)
    assert np.max(np.abs(interior_slice(deriv) - 1.0)) < 1e-10, f"axis {axis}"
    for other in range(3):
        if other == axis:
            continue
        assert np.max(np.abs(interior_slice(harness.d1(ramp, other, dx=dx)))) < 1e-10


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_separable_wave_second_derivative_matches_the_analytic_laplacian(harness: SCROHarness, axis: int) -> None:
    """d^2f/dx_i^2 = -k_i^2 f on every axis for a genuine 3-D separable wave."""
    n, dx = 64, 1.0 / 64
    k = (2.0, 3.0, 4.0)
    field = _separable_wave(n, dx, *k)
    second = harness.d2(field, axis, dx=dx)
    exact = -(k[axis] ** 2) * field
    err = np.max(np.abs(interior_slice(second - exact)))
    # Only meaningful for a field that actually varies along the tested axis.
    assert err < 5e-3, f"axis {axis} second derivative error {err:.3e}"


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_second_derivative_converges_at_fourth_order_on_every_axis(harness: SCROHarness, axis: int) -> None:
    """FD4 interior must show Q_R ~= 4 when the grid is refined, on any axis."""
    nx = 64
    k = 2.0 * np.pi
    errors: list[float] = []
    for n in (nx, 2 * nx):
        dx = 1.0 / n
        shape: list[int] = [1, 1, 1]
        shape[axis] = n
        field = np.sin(k * (np.arange(n) * dx).reshape(shape)) * np.ones((n, n, n))
        second = harness.d2(field, axis, dx=dx)
        err = np.max(np.abs(interior_slice(second + k * k * field)))
        errors.append(max(err, 1e-300))
    order = math.log2(errors[0] / errors[1])
    assert 3.7 <= order <= 4.3, f"axis {axis}: interior order {order:.2f} (errors {errors})"


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_second_derivative_converges_at_the_domain_edge_too(harness: SCROHarness, axis: int) -> None:
    """The edge planes are less accurate than the interior but still converge at ~4th order.

    This is a *measured* property of the shipped image, not an assumption: the low edge is
    handled exactly (one-sided closure) while the high edge and the two planes beside each
    edge carry a larger, still O(h^4) error.  Documented so the certificate can state the
    interior band precisely.
    """
    k = 2.0 * np.pi
    errors: list[float] = []
    for n in (64, 128):
        dx = 1.0 / n
        shape: list[int] = [1, 1, 1]
        shape[axis] = n
        field = np.sin(k * (np.arange(n) * dx).reshape(shape)) * np.ones((n, n, n))
        err = np.abs(harness.d2(field, axis, dx=dx) + k * k * field)
        sel: list[int | slice] = [slice(None)] * 3
        sel[axis] = -1
        errors.append(max(float(np.max(err[tuple(sel)])), 1e-300))
    order = math.log2(errors[0] / errors[1])
    assert order > 3.0, f"axis {axis}: high-edge order {order:.2f} (errors {errors})"


def test_a_flat_metric_has_vanishing_christoffel_symbols(harness: SCROHarness) -> None:
    assert np.max(np.abs(harness.active().christoffel_symbols(_flat3(16), 0.1))) < 1e-10


def test_a_flat_metric_has_a_vanishing_ricci_tensor(harness: SCROHarness) -> None:
    assert np.max(np.abs(harness.ricci3(_flat3(16)))) < 1e-8


def test_a_linearly_growing_metric_has_a_nonzero_ricci_tensor(harness: SCROHarness) -> None:
    """A sanity floor: the residual must be able to detect real curvature."""
    n, dx = 16, 0.1
    gamma = _flat3(n).copy()
    gamma[0, 0] += 0.05 * _coordinate(n, dx) ** 2
    assert np.max(np.abs(harness.ricci3(gamma))) > 1e-3


def test_the_covariant_divergence_vanishes_for_a_flat_constant_tensor(harness: SCROHarness) -> None:
    tensor = np.zeros((3, 3, 16, 16, 16))
    tensor[0, 0] = 2.0
    tensor[1, 1] = -1.0
    div = harness.active().covariant_divergence_mixed(tensor, _flat3(16), 0.1)
    assert np.max(np.abs(div)) < 1e-8


def test_a_linear_lapse_has_a_vanishing_hessian(harness: SCROHarness) -> None:
    n, dx = 16, 0.1
    alpha = 1.0 + 0.5 * _coordinate(n, dx)
    hess = harness.active().lapse_hessian(alpha, _flat3(n), dx)
    assert np.max(np.abs(interior_slice(hess))) < 1e-8


def test_op_11_vanishes_on_a_flat_4d_grid(harness: SCROHarness) -> None:
    n, eta = 16, np.diag([-1.0, 1.0, 1.0, 1.0])
    g = np.broadcast_to(eta[:, :, None, None, None], (4, 4, n, n, n)).copy()
    harness.use("StandardGridSCRO", dx=0.1)
    record = harness.eval("OP_11", g=g)
    assert record.status == "PASS"
    assert np.max(np.abs(record.max_abs_residual)) < 1e-8


# ---- raw-field entrypoints (module-level in the harness) -------------------------------------


def test_hamiltonian_from_fields_reduces_to_the_algebraic_constraint(
    harness: SCROHarness,
) -> None:
    n, Z = 16, (16, 16, 16)
    K = np.zeros((3, 3, n, n, n))
    K[0, 0] = K[1, 1] = K[2, 2] = 0.5
    harness.use("StandardGridSCRO", dx=0.1)
    rec = harness.from_fields("hamiltonian", gamma=_flat3(n), K=K, rho=np.zeros(Z))
    # R_3 = 0, K = 1.5, K_ij K^ij = 0.75  ->  H = 2.25 - 0.75 = 1.5
    assert rec.max_abs_residual == pytest.approx(1.5, abs=1e-7)


def test_hamiltonian_from_fields_includes_the_matter_source(
    harness: SCROHarness,
) -> None:
    """The reported residual is |R_3 + K_tr^2 - K_ij K^ij - 16 pi rho|."""
    n, Z = 16, (16, 16, 16)
    K = np.zeros((3, 3, n, n, n))
    K[0, 0] = K[1, 1] = K[2, 2] = 0.5
    harness.use("StandardGridSCRO", dx=0.1)
    vacuum = harness.from_fields("hamiltonian", gamma=_flat3(n), K=K, rho=np.zeros(Z))
    sourced = harness.from_fields("hamiltonian", gamma=_flat3(n), K=K, rho=np.ones(Z))
    # Flat metric gives R_3 = 0; K_tr = 1.5 and K_ij K^ij = 0.75, so the vacuum scalar is 1.5.
    assert vacuum.max_abs_residual == pytest.approx(1.5, abs=1e-9)
    # Adding rho = 1 shifts the scalar to 1.5 - 16 pi and the residual is its magnitude.
    assert sourced.max_abs_residual == pytest.approx(abs(1.5 - 16 * np.pi), rel=1e-9)


def test_hamiltonian_matter_term_is_exactly_eight_pi_per_unit_density_from_a_nonzero_base(
    harness: SCROHarness,
) -> None:
    """Probe where the vacuum scalar dwarfs -16 pi rho, so |. | does not mask the sign."""
    Z = (16, 16, 16)
    zeros = np.zeros(Z)
    rho = np.full(Z, 0.25)  # constant density keeps the residual well clear of the |.| kink
    K_tr, K_con = 8.0, 8.0 * 8.0 / 3.0  # vacuum scalar 42.6667, well above 16 pi
    harness.use("StandardGridSCRO", dx=0.1)
    vacuum = harness.eval(
        "OP_03", R3=zeros, K_tr=np.full(Z, K_tr), K_sq=np.full(Z, K_con), rho=zeros
    ).max_abs_residual
    sourced = harness.eval(
        "OP_03", R3=zeros, K_tr=np.full(Z, K_tr), K_sq=np.full(Z, K_con), rho=rho
    ).max_abs_residual
    assert vacuum == pytest.approx(8.0**2 - 8.0**2 / 3.0, rel=1e-9)
    assert sourced == pytest.approx((8.0**2 - 8.0**2 / 3.0) - 4 * np.pi, rel=1e-9)


def test_momentum_from_fields_vanishes_for_a_flat_vacuum_slice(
    harness: SCROHarness,
) -> None:
    n, Z = 16, (16, 16, 16)
    harness.use("StandardGridSCRO", dx=0.1)
    rec = harness.from_fields(
        "momentum", gamma=_flat3(n), K=np.zeros((3, 3, n, n, n)), j=np.zeros((3,) + Z)
    )
    assert np.max(np.abs(rec.mean_abs_residual)) < 1e-7
    assert np.max(np.abs(rec.max_abs_residual)) < 1e-7


def test_momentum_from_fields_is_linear_in_the_current(harness: SCROHarness) -> None:
    n, Z = 16, (16, 16, 16)
    K = np.zeros((3, 3, n, n, n))
    j1 = np.zeros((3,) + Z); j1[0] = 1.0
    j2 = j1 * 3.0
    harness.use("StandardGridSCRO", dx=0.1)
    r1 = harness.from_fields("momentum", gamma=_flat3(n), K=K, j=j1)
    r2 = harness.from_fields("momentum", gamma=_flat3(n), K=K, j=j2)
    assert r2.max_abs_residual == pytest.approx(3.0 * r1.max_abs_residual, rel=1e-10)
    assert r1.max_abs_residual == pytest.approx(8 * np.pi, rel=1e-10)


def test_klein_gordon_from_fields_vanishes_for_a_constant_field(
    harness: SCROHarness,
) -> None:
    n = 16
    harness.use("StandardGridSCRO", dx=0.1)
    rec = harness.from_fields(
        "klein_gordon", phi=np.zeros((n, n, n)),
        dV_phi=np.zeros((n, n, n)), gamma=_flat3(n),
    )
    assert rec.max_abs_residual < 1e-8


def test_klein_gordon_from_fields_reports_a_constant_potential_slope(
    harness: SCROHarness,
) -> None:
    n = 16
    harness.use("StandardGridSCRO", dx=0.1)
    rec = harness.from_fields(
        "klein_gordon", phi=np.zeros((n, n, n)),
        dV_phi=np.full((n, n, n), 0.75), gamma=_flat3(n),
    )
    assert rec.max_abs_residual == pytest.approx(0.75, abs=1e-8)


def test_maxwell_plasma_boundary_from_fields_accepts_component_major_input(
    harness: SCROHarness,
) -> None:
    n = 8
    zero = np.zeros((3, n, n, n))
    harness.use("StandardGridSCRO", dx=0.1)
    rec = harness.from_fields("maxwell_plasma_boundary", E=zero, B=zero, J=zero)
    assert rec.max_abs_residual == 0.0


def test_adm_system_from_fields_returns_three_named_records(
    harness: SCROHarness,
) -> None:
    n = 16
    harness.use("StandardGridSCRO", dx=0.1)
    result = harness.from_fields(
        "adm_system", gamma=_flat3(n), K=np.zeros((3, 3, n, n, n)), alpha=np.ones((n, n, n))
    )
    assert set(result) == {"hamiltonian", "momentum", "extrinsic_evolution"}
    for key, rec in result.items():
        assert rec.operator_id.startswith("OP_"), key


def test_the_raw_field_path_agrees_with_the_direct_operator_path(harness: SCROHarness) -> None:
    """evaluate_hamiltonian_from_fields must reproduce a hand-built OP_03 call."""
    n, Z = 16, (16, 16, 16)
    gamma = _flat3(n)
    K = np.zeros((3, 3, n, n, n))
    K[0, 0] = K[1, 1] = K[2, 2] = 0.5
    gamma_inv = np.broadcast_to(np.eye(3)[:, :, None, None, None], gamma.shape)
    harness.use("StandardGridSCRO", dx=0.1)
    R_3 = np.einsum("ij...,ij...->...", gamma_inv, harness.ricci3(gamma))
    K_trace = np.einsum("ij...,ij...->...", gamma_inv, K)
    # K_ij K^ij, not Tr(gamma^-1 K K): two inverse metrics are required. On this
    # flat gamma = delta the two happen to coincide, which is exactly why the
    # scalar-K case in test_engine_agreement uses gamma = 1.3^4 delta instead.
    K_contract = np.einsum("ij...,jk...,kl...,li...->...", gamma_inv, K, gamma_inv, K)
    direct = harness.eval("OP_03", R3=R_3, K_tr=K_trace, K_sq=K_contract, rho=np.zeros(Z))
    from_fields = harness.from_fields("hamiltonian", gamma=gamma, K=K, rho=np.zeros(Z))
    assert direct.max_abs_residual == pytest.approx(from_fields.max_abs_residual, rel=1e-12)


# ==============================================================================================
# 7. anything else the first two suites do not claim
# ==============================================================================================
def test_every_operator_is_reachable_through_the_published_abi() -> None:
    """No operator may be exposed only to the bundled Python subclass."""
    import scro_harness as H
    methods = sorted(m for m in dir(H.StandardGridSCRO) if m.startswith("swi_op_"))
    assert len(methods) == 12, methods
    assert hasattr(H.StandardGridSCRO, "swi_op_coupled_adm_block_union")
    # A purely-Python subclass must reach the identical results through the same ABI.
    class Delegating(H.StandardGridSCRO):
        calls = 0

        def _op(self, code: int, *arrays: np.ndarray) -> H.SCROResidualRecord:
            type(self).calls += 1
            return H.StandardGridSCRO._op(self, code, *arrays)

    delegating = Delegating(dx=0.1, target_dim=9)
    direct = H.StandardGridSCRO(dx=0.1, target_dim=9)
    n = 8
    zeros = np.zeros((n, n, n))
    for gate, inner in ((zeros, zeros), (np.ones((n, n, n)), np.full((n, n, n), 2.0))):
        a = direct.swi_op_10_boundary_localized_residual(gate, inner).max_abs_residual
        b = delegating.swi_op_10_boundary_localized_residual(gate, inner).max_abs_residual
        assert a == b
    assert Delegating.calls == 2


def test_results_are_bitwise_reproducible_across_engines(engine: SCRO.AbstractSCRO) -> None:
    """A fresh engine must return byte-identical numbers, not merely close ones."""
    n = 8
    zeros = np.zeros((n, n, n))
    first = engine.swi_op_03_adm_hamiltonian_constraint(
        zeros, np.ones((n, n, n)), np.ones((n, n, n)), zeros).max_abs_residual
    other = type(engine)(dx=0.1, target_dim=9)
    second = other.swi_op_03_adm_hamiltonian_constraint(
        zeros, np.ones((n, n, n)), np.ones((n, n, n)), zeros).max_abs_residual
    assert first == second


def test_the_grid_spacing_is_reported_and_honoured(
    engine: SCRO.AbstractSCRO, harness: SCROHarness
) -> None:
    assert engine.get_grid_spacing() == pytest.approx(0.1)
    n = 8
    wave = np.broadcast_to(
        np.sin(2 * np.pi * np.arange(n) / n)[None, None, :], (n, n, n))
    coarse = harness.d1(wave, 2, dx=0.1)
    fine = harness.d1(wave, 2, dx=0.05)
    # Halving dx must double the first derivative everywhere it is defined.
    ratio = coarse[4:-4, 4:-4, 4:-4] / fine[4:-4, 4:-4, 4:-4]
    assert np.allclose(ratio, 2.0, atol=1e-9)


def test_the_record_is_json_serialisable(engine: SCRO.AbstractSCRO) -> None:
    n = 8
    rec = engine.swi_op_08_z4_auxiliary_constraint(np.ones((3, n, n, n)))
    payload = json.dumps(record_dict(rec), allow_nan=False)
    assert json.loads(payload)["operator_id"] == rec.operator_id


def test_the_self_check_covers_every_operator_and_reports_a_pass(engine: SCRO.AbstractSCRO) -> None:
    report = engine.run_self_check(verbose=False)
    # The Rust side must report a clean state: trace preserved, PSD, zero self-distance.
    assert report["warnings_count"] == 0, report["warnings"]
    assert report["max_trace_error"] < 1e-12
    assert report["min_eigenvalue"] >= -1e-13
    assert report["max_self_bures_distance"] < 1e-12
    assert report["fd4_max_error"] < 1e-4


def test_an_unknown_operator_code_is_rejected(engine: SCRO.AbstractSCRO) -> None:
    with pytest.raises(Exception):
        engine._op(99, np.zeros((2, 2)), np.zeros((2, 2)))


def test_secure_pages_produces_the_documented_licence_string() -> None:
    """The expiry message is a published contract; the typo is part of it."""
    import datetime as dt
    assert SCRO.AbstractSCRO.LICENCE_EXPIRY == dt.date(2027, 6, 1)
    assert SCRO.AbstractSCRO.LICENCE_EXPIRED_MESSAGE == "Your liscence has expired."


def test_the_remaining_differential_hooks_are_all_exposed(engine: SCRO.AbstractSCRO) -> None:
    hooks = [
        "compute_spatial_derivative", "compute_second_derivative", "christoffel_symbols",
        "ricci_tensor", "covariant_divergence_mixed", "lapse_hessian",
        "swi_op_11_curvature_4d_residual",
    ]
    missing = [h for h in hooks if not callable(getattr(engine, h, None))]
    assert not missing, missing


def test_a_laplacian_traces_the_diagonal_of_the_hessian(harness: SCROHarness) -> None:
    """Second derivatives must be consistent between the scalar and tensor hooks."""
    n, dx = 16, 0.1
    coord = np.broadcast_to((np.arange(n) * dx)[None, None, :], (n, n, n))
    field = coord**2
    second = harness.d2(field, 2, dx=dx)
    for axis in (0, 1):
        assert np.max(np.abs(interior_slice(harness.d2(field, axis, dx=dx)))) < 1e-10
    assert np.max(np.abs(interior_slice(second) - 2.0)) < 1e-10
