"""Tests for the raw-field entrypoints and the classical field-equation layer.

These are the parts of the harness that reconstruct derivatives internally
rather than trusting pre-differentiated solver output.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import DX, SHAPE_3D


# --------------------------------------------------------------------------- #
# builders
# --------------------------------------------------------------------------- #
def flat_3metric(shape=SHAPE_3D):
    g = np.zeros((3, 3) + tuple(shape))
    for i in range(3):
        g[i, i] = 1.0
    return g


def smooth_3metric(shape=SHAPE_3D):
    """A slowly varying, positive-definite 3-metric on the grid."""
    n = shape[0]
    x = np.linspace(0.0, 1.0, n)[:, None, None]
    g = flat_3metric(shape)
    g[0, 0] += 0.1 * x
    g[1, 1] += 0.1 * x
    g[0, 1] = g[1, 0] = 0.05 * x
    return g


def random_symmetric3(shape=SHAPE_3D, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.normal(scale=0.01, size=(3, 3) + tuple(shape))
    return 0.5 * (raw + np.swapaxes(raw, 0, 1))


# --------------------------------------------------------------------------- #
# evaluate_hamiltonian_from_fields
# --------------------------------------------------------------------------- #
def test_hamiltonian_from_fields_returns_the_op03_operator(harness, engine):
    got = harness.evaluate_hamiltonian_from_fields(engine, flat_3metric(), random_symmetric3())
    assert got.operator_id == "OP_03_ADM_HAMILTONIAN_CONSTRAINT"


def test_hamiltonian_from_fields_vanishes_on_the_flat_vacuum(harness, engine):
    got = harness.evaluate_hamiltonian_from_fields(
        engine, flat_3metric(), np.zeros((3, 3) + SHAPE_3D)
    )
    assert got.max_abs_residual == pytest.approx(0.0, abs=1e-12)
    assert got.status == "PASS"


def test_hamiltonian_from_fields_scales_with_the_matter_density(harness, engine):
    gamma = flat_3metric()
    k_zero = np.zeros((3, 3) + SHAPE_3D)
    rho = np.full(SHAPE_3D, 1e-3)

    without = harness.evaluate_hamiltonian_from_fields(engine, gamma, k_zero)
    with_matter = harness.evaluate_hamiltonian_from_fields(engine, gamma, k_zero, rho)

    assert without.max_abs_residual == pytest.approx(0.0, abs=1e-12)
    assert with_matter.max_abs_residual == pytest.approx(16.0 * np.pi * 1e-3, rel=1e-12)


def test_hamiltonian_from_fields_accepts_an_explicit_dx(harness, engine):
    gamma, k = smooth_3metric(), random_symmetric3()
    default = harness.evaluate_hamiltonian_from_fields(engine, gamma, k)
    explicit = harness.evaluate_hamiltonian_from_fields(
        engine, gamma, k, dx=engine.get_grid_spacing()
    )
    assert default.max_abs_residual == explicit.max_abs_residual


def test_hamiltonian_from_fields_rejects_a_rank_two_metric(harness, engine):
    with pytest.raises(ValueError, match="gamma must have shape"):
        harness.evaluate_hamiltonian_from_fields(engine, np.eye(3), random_symmetric3())


def test_hamiltonian_from_fields_rejects_a_mismatched_curvature(harness, engine):
    with pytest.raises(ValueError, match="K must have shape"):
        harness.evaluate_hamiltonian_from_fields(engine, flat_3metric(), np.eye(3))


# --------------------------------------------------------------------------- #
# evaluate_momentum_from_fields
# --------------------------------------------------------------------------- #
def test_momentum_from_fields_returns_the_op04_operator(harness, engine):
    got = harness.evaluate_momentum_from_fields(engine, flat_3metric(), random_symmetric3())
    assert got.operator_id == "OP_04_ADM_MOMENTUM_CONSTRAINT"


def test_momentum_from_fields_vanishes_on_the_flat_vacuum(harness, engine):
    got = harness.evaluate_momentum_from_fields(
        engine, flat_3metric(), np.zeros((3, 3) + SHAPE_3D)
    )
    assert got.max_abs_residual == pytest.approx(0.0, abs=1e-12)


def test_momentum_from_fields_reports_the_matter_current(harness, engine):
    gamma = flat_3metric()
    k_zero = np.zeros((3, 3) + SHAPE_3D)
    j = np.zeros((3,) + SHAPE_3D)
    j[0] = 1e-3
    got = harness.evaluate_momentum_from_fields(engine, gamma, k_zero, j)
    assert got.max_abs_residual == pytest.approx(8.0 * np.pi * 1e-3, rel=1e-12)


def test_momentum_from_fields_is_finite_on_a_curved_background(harness, engine):
    got = harness.evaluate_momentum_from_fields(engine, smooth_3metric(), random_symmetric3())
    assert got.units
    assert np.isfinite(got.max_abs_residual)


def test_momentum_from_fields_rejects_a_rank_two_curvature(harness, engine):
    with pytest.raises(ValueError, match="K must have shape"):
        harness.evaluate_momentum_from_fields(engine, flat_3metric(), np.eye(3))


# --------------------------------------------------------------------------- #
# evaluate_klein_gordon_from_fields
# --------------------------------------------------------------------------- #
def test_klein_gordon_from_fields_returns_the_op09_operator(harness, engine):
    got = harness.evaluate_klein_gordon_from_fields(engine, np.zeros(SHAPE_3D))
    assert got.operator_id == "OP_09_MATTER_EULER_LAGRANGE"


def test_klein_gordon_of_a_constant_field_is_an_exact_zero(harness, engine):
    """A constant field has no gradients, so Box(phi) - V'(phi) = 0."""
    got = harness.evaluate_klein_gordon_from_fields(engine, np.ones(SHAPE_3D))
    assert got.max_abs_residual == pytest.approx(0.0, abs=1e-12)


def test_klein_gordon_reports_a_potential_gradient(harness, engine):
    got = harness.evaluate_klein_gordon_from_fields(
        engine, np.zeros(SHAPE_3D), np.full(SHAPE_3D, 0.25)
    )
    assert got.max_abs_residual == pytest.approx(0.25, rel=1e-12)


def test_klein_gordon_responds_to_the_temporal_curvature(harness, engine):
    got = harness.evaluate_klein_gordon_from_fields(
        engine, np.zeros(SHAPE_3D), dt2_phi=np.full(SHAPE_3D, 0.5)
    )
    assert got.max_abs_residual == pytest.approx(0.5, rel=1e-12)


def test_klein_gordon_accepts_a_curved_spatial_metric(harness, engine):
    got = harness.evaluate_klein_gordon_from_fields(
        engine, np.zeros(SHAPE_3D), gamma=smooth_3metric()
    )
    assert np.isfinite(got.max_abs_residual)


def test_klein_gordon_rejects_a_rank_two_metric(harness, engine):
    with pytest.raises(ValueError, match="gamma must have shape"):
        harness.evaluate_klein_gordon_from_fields(engine, np.zeros(SHAPE_3D), gamma=np.eye(3))


# --------------------------------------------------------------------------- #
# evaluate_maxwell_plasma_boundary_from_fields
# --------------------------------------------------------------------------- #
def _vec3(value=0.0, shape=SHAPE_3D):
    return np.full((3,) + tuple(shape), value, dtype=float)


def test_maxwell_from_fields_returns_the_op10_operator(harness, engine):
    got = harness.evaluate_maxwell_plasma_boundary_from_fields(engine, _vec3(), _vec3(), _vec3())
    assert got.operator_id == "OP_10_BOUNDARY_LOCALIZED_RESIDUAL"


def test_maxwell_from_fields_vanishes_on_a_sourceless_vacuum(harness, engine):
    got = harness.evaluate_maxwell_plasma_boundary_from_fields(engine, _vec3(), _vec3(), _vec3())
    assert got.max_abs_residual == pytest.approx(0.0, abs=1e-12)


def test_maxwell_from_fields_reports_the_plasma_current(harness, engine):
    j = _vec3()
    j[1] = 0.5
    got = harness.evaluate_maxwell_plasma_boundary_from_fields(engine, _vec3(), _vec3(), j)
    assert got.max_abs_residual == pytest.approx(0.5, rel=1e-12)


def test_maxwell_from_fields_gate_switches_the_residual_off(harness, engine):
    j = _vec3()
    j[1] = 2.0
    gated = harness.evaluate_maxwell_plasma_boundary_from_fields(
        engine, _vec3(), _vec3(), j, compact_gate=np.zeros(SHAPE_3D)
    )
    assert gated.max_abs_residual == pytest.approx(0.0, abs=1e-12)


def test_maxwell_from_fields_requires_three_matching_fields(harness, engine):
    with pytest.raises(ValueError, match="must share a shape"):
        harness.evaluate_maxwell_plasma_boundary_from_fields(
            engine, _vec3(), _vec3(), np.zeros((3, 2, 2, 2))
        )


def test_maxwell_from_fields_requires_component_major_fields(harness, engine):
    bad = np.zeros(SHAPE_3D)
    with pytest.raises(ValueError, match="component-major"):
        harness.evaluate_maxwell_plasma_boundary_from_fields(engine, bad, bad, bad)


# --------------------------------------------------------------------------- #
# evaluate_adm_system_from_fields
# --------------------------------------------------------------------------- #
def test_adm_system_returns_three_named_residuals(harness, engine):
    out = harness.evaluate_adm_system_from_fields(
        engine, flat_3metric(), np.zeros((3, 3) + SHAPE_3D), np.ones(SHAPE_3D)
    )
    assert set(out) == {"hamiltonian", "momentum", "extrinsic_evolution"}


def test_adm_system_flat_vacuum_is_residual_free(harness, engine):
    out = harness.evaluate_adm_system_from_fields(
        engine, flat_3metric(), np.zeros((3, 3) + SHAPE_3D), np.ones(SHAPE_3D)
    )
    for name, record in out.items():
        assert record.max_abs_residual == pytest.approx(0.0, abs=1e-12), name


def test_adm_system_maps_each_record_to_its_operator(harness, engine):
    out = harness.evaluate_adm_system_from_fields(
        engine, smooth_3metric(), random_symmetric3(), np.ones(SHAPE_3D)
    )
    assert out["hamiltonian"].operator_id == "OP_03_ADM_HAMILTONIAN_CONSTRAINT"
    assert out["momentum"].operator_id == "OP_04_ADM_MOMENTUM_CONSTRAINT"
    assert out["extrinsic_evolution"].operator_id == "OP_05_ADM_KINEMATIC_EVOLUTION"


def test_adm_system_rejects_a_mismatched_lapse(harness, engine):
    with pytest.raises(ValueError):
        harness.evaluate_adm_system_from_fields(
            engine, flat_3metric(), np.zeros((3, 3) + SHAPE_3D), np.ones((2, 2))
        )


# --------------------------------------------------------------------------- #
# classical field-equation wrappers (domain layer)
# --------------------------------------------------------------------------- #
SCALAR = np.zeros(SHAPE_3D)
TENSOR33 = np.zeros((3, 3) + SHAPE_3D)
VECTOR4 = np.zeros((4,) + SHAPE_3D)

WRAPPER_CASES = [
    ("evaluate_adm_vacuum_hamiltonian", (SCALAR, SCALAR, SCALAR), "OP_03_ADM_HAMILTONIAN_CONSTRAINT"),
    ("evaluate_adm_matter_hamiltonian", (SCALAR, SCALAR, SCALAR, SCALAR), "OP_03_ADM_HAMILTONIAN_CONSTRAINT"),
    ("evaluate_adm_shift_momentum_constraint", (TENSOR33, TENSOR33, TENSOR33), "OP_04_ADM_MOMENTUM_CONSTRAINT"),
    ("evaluate_spatial_metric_kinematics", (TENSOR33, TENSOR33, SCALAR, TENSOR33), "OP_05_ADM_KINEMATIC_EVOLUTION"),
    ("evaluate_relativistic_fluid_stress_conservation", (VECTOR4,), "OP_07_STRESS_ENERGY_CONSERVATION"),
    ("evaluate_z4_hyperbolic_constraint_damping", (VECTOR4,), "OP_08_Z4_AUXILIARY_CONSTRAINT"),
    ("evaluate_scalar_inflaton_field", (SCALAR, SCALAR), "OP_09_MATTER_EULER_LAGRANGE"),
    ("evaluate_plasma_boundary_sheath_consistency", (SCALAR, SCALAR), "OP_10_BOUNDARY_LOCALIZED_RESIDUAL"),
    ("evaluate_schwarzschild_static_slice", (SCALAR, 1.0), "OP_03_ADM_HAMILTONIAN_CONSTRAINT"),
    ("evaluate_coupled_adm_evolution_system", (TENSOR33, TENSOR33), "HSO_ADM_COUPLED"),
    ("evaluate_teukolsky_linearized_gravitational_wave", (SCALAR, SCALAR), "OP_09_MATTER_EULER_LAGRANGE"),
    ("evaluate_maxwell_plasma_stress_divergence", (VECTOR4,), "OP_07_STRESS_ENERGY_CONSERVATION"),
]


@pytest.mark.parametrize("name, args, expected", WRAPPER_CASES, ids=[c[0] for c in WRAPPER_CASES])
def test_field_equation_wrapper_routes_to_the_expected_operator(harness, engine, name, args, expected):
    """Every documented field equation must reach the operator it advertises."""
    got = getattr(harness, name)(engine, *args)
    assert got.operator_id == expected


def test_extrinsic_curvature_wrapper_routes_to_op06(harness, engine):
    got = harness.evaluate_extrinsic_curvature_hyperbolic_step(
        engine, TENSOR33, TENSOR33, TENSOR33, SCALAR, TENSOR33,
        TENSOR33, SCALAR, TENSOR33, TENSOR33, TENSOR33, SCALAR, SCALAR,
    )
    assert got.operator_id == "OP_06_ADM_EXTRINSIC_EVOLUTION"


def test_vacuum_einstein_wrapper_uses_a_zero_stress_energy(harness, engine):
    got = harness.evaluate_einstein_vacuum_field(engine, np.zeros((4, 4)))
    assert got.operator_id == "OP_01_EINSTEIN_FIELD"
    assert got.max_abs_residual == pytest.approx(0.0, abs=1e-12)


def test_matter_coupling_wrapper_scales_by_eight_pi(harness, engine):
    got = harness.evaluate_einstein_matter_coupling(engine, np.zeros((4, 4)), np.ones((4, 4)))
    assert got.max_abs_residual == pytest.approx(8.0 * np.pi, rel=1e-12)


def test_flrw_wrapper_matches_the_raw_op02(harness, engine):
    """Same physics as the raw operator; the latent token is per-registration."""
    args = (np.zeros((4, 4)), np.zeros((4, 4)), np.eye(4), np.zeros(4))
    wrapped = harness.evaluate_flrw_trace_reversed_evolution(engine, *args)
    raw = engine.swi_op_02_trace_reversed_ricci(*args)
    assert wrapped.operator_id == raw.operator_id
    assert wrapped.max_abs_residual == raw.max_abs_residual
    assert wrapped.latent_hs_norm == pytest.approx(raw.latent_hs_norm, rel=1e-15)


def test_teukolsky_wrapper_is_a_linearised_wave_operator(harness, engine):
    h = np.full(SHAPE_3D, 0.5)
    got = harness.evaluate_teukolsky_linearized_gravitational_wave(engine, h, np.zeros(SHAPE_3D))
    assert got.max_abs_residual == pytest.approx(0.5, rel=1e-12)


def test_schwarzschild_wrapper_zeroes_the_extrinsic_curvature(harness, engine):
    got = harness.evaluate_schwarzschild_static_slice(engine, np.full(SHAPE_3D, 2.0), 1.0)
    assert got.max_abs_residual == pytest.approx(2.0, rel=1e-12)


def test_coupled_adm_wrapper_is_a_direct_sum_union(harness, engine):
    """The union combines both blocks; it is never a plain sum of residuals."""
    a = np.full((3, 3), 1.0)
    b = np.full((3, 3), 2.0)
    got = harness.evaluate_coupled_adm_evolution_system(engine, a, b)
    assert got.operator_id == "HSO_ADM_COUPLED"
    assert r"\oplus" in got.expression
    assert got.max_abs_residual == pytest.approx(
        2.0 * np.sqrt(2.0), rel=1e-12
    )  # sqrt(2) * ||(1, 2)|| normalised over the block


def test_coupled_adm_wrapper_vanishes_only_when_both_blocks_do(harness, engine):
    zero = np.zeros((3, 3))
    assert harness.evaluate_coupled_adm_evolution_system(engine, zero, zero).max_abs_residual == 0.0
    one = harness.evaluate_coupled_adm_evolution_system(engine, zero, np.ones((3, 3)))
    assert one.max_abs_residual == pytest.approx(np.sqrt(2.0), rel=1e-12)
