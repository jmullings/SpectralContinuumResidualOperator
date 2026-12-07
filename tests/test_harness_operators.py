"""Unit tests for the eleven ``swi_op_*`` operators and the coupled union.

Each operator is driven only through its published signature.  The assertions
check the algebraic law the operator claims -- homogeneity, additivity or
vanishing on a satisfied constraint -- never private latent state.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tests.conftest import SCRO, zeros


OPERATOR_IDS = [
    "OP_01_EINSTEIN_FIELD",
    "OP_02_TRACE_REVERSED_RICCI",
    "OP_03_ADM_HAMILTONIAN_CONSTRAINT",
    "OP_04_ADM_MOMENTUM_CONSTRAINT",
    "OP_05_ADM_KINEMATIC_EVOLUTION",
    "OP_06_ADM_EXTRINSIC_EVOLUTION",
    "OP_07_STRESS_ENERGY_CONSERVATION",
    "OP_08_Z4_AUXILIARY_CONSTRAINT",
    "OP_09_MATTER_EULER_LAGRANGE",
    "OP_10_BOUNDARY_LOCALIZED_RESIDUAL",
    "HSO_ADM_COUPLED",
]

EIGHT_PI = 8.0 * math.pi


def m33():
    """A (3, 3) block -- the shape every metric-like argument must have."""
    return np.zeros((3, 3))


def op06_args(k6=None):
    """The twelve positional arrays of ``swi_op_06_adm_extrinsic_evolution``."""
    return (
        m33(), m33(), m33(),
        np.zeros(3), np.zeros(3),
        m33(), m33(), m33(),
        m33() if k6 is None else k6, m33(),
        np.zeros(3), m33(),
    )


# ------------------------------------------------------------------ identities
def test_every_named_operator_id_is_reachable(engine):
    seen = {
        engine.swi_op_01_einstein_field(zeros((4, 4)), zeros((4, 4))).operator_id,
        engine.swi_op_02_trace_reversed_ricci(
            zeros((4, 4)), zeros((4, 4)), np.eye(4), zeros((4, 4))
        ).operator_id,
        engine.swi_op_03_adm_hamiltonian_constraint(
            (np.zeros(())), (np.zeros(())), (np.zeros(())), (np.zeros(()))
        ).operator_id,
        engine.swi_op_04_adm_momentum_constraint(np.zeros(3), np.zeros(3), np.zeros(3)).operator_id,
        engine.swi_op_05_adm_kinematic_evolution(*[zeros((3, 3))] * 4).operator_id,
        engine.swi_op_06_adm_extrinsic_evolution(*op06_args()).operator_id,
        engine.swi_op_07_stress_energy_conservation(np.zeros(4)).operator_id,
        engine.swi_op_08_z4_auxiliary_constraint(np.zeros(4)).operator_id,
        engine.swi_op_09_matter_euler_lagrange(
            zeros((4, 4, 4)), zeros((4, 4, 4))
        ).operator_id,
        engine.swi_op_10_boundary_localized_residual(np.zeros(4), np.zeros(4)).operator_id,
        engine.swi_op_coupled_adm_block_union(zeros((3, 3)), zeros((3, 3))).operator_id,
    }
    assert sorted(seen) == sorted(OPERATOR_IDS)


@pytest.mark.parametrize(
    "method, args",
    [
        ("swi_op_07_stress_energy_conservation", (np.zeros(4),)),
        ("swi_op_08_z4_auxiliary_constraint", (np.zeros(4),)),
        ("swi_op_09_matter_euler_lagrange", (np.zeros((4, 4, 4)), np.zeros((4, 4, 4)))),
    ],
)
def test_residual_norms_are_ordered(engine, method, args):
    got = getattr(engine, method)(*args)
    assert 0.0 <= got.mean_abs_residual <= got.rms_residual + 1e-12
    assert got.rms_residual <= got.max_abs_residual + 1e-12


# ---------------------------------------------------------------------- OP_01
def test_op01_vanishes_when_the_field_equation_is_satisfied(engine):
    got = engine.swi_op_01_einstein_field(zeros((4, 4)), zeros((4, 4)))
    assert got.max_abs_residual == 0.0
    assert got.status == "PASS"


def test_op01_detects_a_bare_stress_tensor(engine):
    got = engine.swi_op_01_einstein_field(zeros((4, 4)), np.eye(4))
    assert got.max_abs_residual > 0.0
    assert got.status != "PASS"


def test_op01_is_homogeneous_of_degree_one(engine):
    rng = np.random.default_rng(11)
    g, t = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
    base = engine.swi_op_01_einstein_field(g, t).max_abs_residual
    for scale in (1e-6, 1e-3, 7.0, 1e3, 1e-140, 1e140):
        scaled = engine.swi_op_01_einstein_field(scale * g, scale * t).max_abs_residual
        assert math.isclose(scaled / base, scale, rel_tol=1e-9)


def test_op01_propagates_a_non_finite_entry(engine):
    t = np.zeros((4, 4))
    t[0, 0] = np.nan
    got = engine.swi_op_01_einstein_field(zeros((4, 4)), t)
    assert not math.isfinite(got.max_abs_residual)


def test_op01_rejects_mismatched_shapes(engine):
    with pytest.raises(ValueError, match="broadcast"):
        engine.swi_op_01_einstein_field(zeros((4, 4)), zeros((3, 3)))


# ---------------------------------------------------------------------- OP_02
def _op02(engine, ricci, t, t_trace, g):
    return engine.swi_op_02_trace_reversed_ricci(ricci, t, t_trace, g)


def test_op02_vanishes_on_an_empty_spacetime(engine):
    got = _op02(engine, zeros((4, 4)), zeros((4, 4)), np.eye(4), zeros((4, 4)))
    assert got.max_abs_residual == 0.0


def test_op02_detects_a_trace_reversal_mismatch(engine):
    got = _op02(engine, zeros((4, 4)), np.eye(4), np.eye(4), np.eye(4))
    assert got.max_abs_residual == pytest.approx(4.0 * math.pi, rel=1e-12)


def test_op02_is_homogeneous(engine):
    ricci = np.eye(4)
    base = _op02(engine, ricci, zeros((4, 4)), np.eye(4), zeros((4, 4))).max_abs_residual
    assert base > 0.0
    for scale in (1e-4, 3.0, 1e4):
        scaled = _op02(
            engine, scale * ricci, zeros((4, 4)), np.eye(4), zeros((4, 4))
        ).max_abs_residual
        assert math.isclose(scaled / base, scale, rel_tol=1e-9)


def test_op02_accepts_a_scalar_trace_invariant(engine):
    """T_trace is a scalar invariant, so it broadcasts against the (4, 4) blocks."""
    got = _op02(engine, zeros((4, 4)), zeros((4, 4)), np.eye(4), np.zeros(4))
    assert got.max_abs_residual == 0.0


def test_op02_rejects_a_trace_that_cannot_broadcast(engine):
    with pytest.raises(ValueError, match="T_trace"):
        _op02(engine, zeros((4, 4)), zeros((4, 4)), np.eye(4), np.zeros(3))


# ---------------------------------------------------------------------- OP_03
def test_op03_vanishes_on_flat_vacuum(engine):
    got = engine.swi_op_03_adm_hamiltonian_constraint(
        (np.zeros(())), (np.zeros(())), (np.zeros(())), (np.zeros(()))
    )
    assert got.max_abs_residual == 0.0
    assert got.status == "PASS"


def test_op03_scales_the_matter_energy_density_by_16_pi(engine):
    got = engine.swi_op_03_adm_hamiltonian_constraint(
        (np.zeros(())), (np.zeros(())), (np.zeros(())), np.ones(())
    )
    assert got.max_abs_residual == pytest.approx(2.0 * EIGHT_PI, rel=1e-12)


def test_op03_cancels_matching_extrinsic_invariants(engine):
    """K^2 - K_ij K^ij is a pointwise cancellation when the invariants agree."""
    got = engine.swi_op_03_adm_hamiltonian_constraint(
        (np.zeros(())), np.ones(()), np.ones(()), (np.zeros(()))
    )
    assert got.max_abs_residual == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------- OP_04
def test_op04_vanishes_without_curvature_or_momentum(engine):
    got = engine.swi_op_04_adm_momentum_constraint(np.zeros(3), np.zeros(3), np.zeros(3))
    assert got.max_abs_residual == 0.0


def test_op04_scales_the_matter_momentum_by_8_pi(engine):
    got = engine.swi_op_04_adm_momentum_constraint(np.zeros(3), np.zeros(3), np.ones(3))
    assert got.max_abs_residual == pytest.approx(EIGHT_PI, rel=1e-12)


def test_op04_is_linear_in_the_curvature_gradient(engine):
    a = np.array([1.0, 2.0, 3.0])
    base = engine.swi_op_04_adm_momentum_constraint(np.zeros(3), a, np.zeros(3))
    twice = engine.swi_op_04_adm_momentum_constraint(np.zeros(3), 2.0 * a, np.zeros(3))
    assert base.max_abs_residual > 0.0
    assert twice.max_abs_residual == pytest.approx(2.0 * base.max_abs_residual, rel=1e-12)


# ---------------------------------------------------------------------- OP_05
KINEMATIC_SHAPE = (3, 3, 4, 4, 4)


def tile(block):
    """Lift a (3, 3) tensor to the (3, 3, n, n, n) lattice OP_05 expects."""
    out = np.empty(KINEMATIC_SHAPE)
    out[...] = block[..., None, None, None]
    return out


def _op05(engine, dt, lie, alpha, k):
    return engine.swi_op_05_adm_kinematic_evolution(
        tile(dt), tile(lie), tile(alpha), tile(k)
    )


def test_op05_vanishes_for_a_stationary_metric(engine):
    z = np.zeros((3, 3))
    assert _op05(engine, z, z, z, z).max_abs_residual == 0.0


def test_op05_reports_the_gauge_wave_cancellation(engine):
    """dt_gamma + 2 alpha K = 0 is algebraic, so it must cancel exactly."""
    k, zero = np.eye(3), np.zeros((3, 3))
    got = _op05(engine, -2.0 * k, zero, np.ones((3, 3)), k)
    assert got.max_abs_residual == 0.0


def test_op05_grows_linearly_with_the_lapse(engine):
    k, zero = np.eye(3), np.zeros((3, 3))
    one = _op05(engine, zero, zero, np.ones((3, 3)), k).max_abs_residual
    two = _op05(engine, zero, zero, 2.0 * np.ones((3, 3)), k).max_abs_residual
    assert one > 0.0
    assert two == pytest.approx(2.0 * one, rel=1e-12)


def test_op05_rejects_an_unbroadcastable_lapse(engine):
    k, zero = np.eye(3), np.zeros((3, 3))
    with pytest.raises(ValueError, match="alpha"):
        engine.swi_op_05_adm_kinematic_evolution(
            tile(zero), tile(zero), np.zeros((2, 2)), tile(k)
        )


# ---------------------------------------------------------------------- OP_06
def test_op06_identifier_and_metadata(engine):
    got = engine.swi_op_06_adm_extrinsic_evolution(*op06_args())
    assert got.operator_id == "OP_06_ADM_EXTRINSIC_EVOLUTION"
    assert got.metadata["hso_dim"] == 6
    assert got.metadata["diagnostics"] == []


def test_op06_vanishes_on_a_static_flat_background(any_engine):
    got = any_engine.swi_op_06_adm_extrinsic_evolution(*op06_args())
    assert got.max_abs_residual == 0.0


def test_op06_requires_exactly_twelve_arrays(engine):
    with pytest.raises(TypeError):
        engine.swi_op_06_adm_extrinsic_evolution(*op06_args()[:-1])


def test_op06_is_monotone_in_the_extrinsic_curvature(engine):
    clean = engine.swi_op_06_adm_extrinsic_evolution(*op06_args())
    curved = engine.swi_op_06_adm_extrinsic_evolution(*op06_args(k6=np.ones((3, 3))))
    assert curved.max_abs_residual >= clean.max_abs_residual


# ---------------------------------------------------------------------- OP_07
def test_op07_vanishes_on_a_conserved_stress_tensor(engine):
    got = engine.swi_op_07_stress_energy_conservation(np.zeros(4))
    assert got.max_abs_residual == 0.0
    assert got.status == "PASS"


def test_op07_reports_componentwise_statistics(engine):
    got = engine.swi_op_07_stress_energy_conservation(np.array([3.0, 0.0, 0.0, 4.0]))
    assert got.max_abs_residual == pytest.approx(4.0, rel=1e-12)
    assert got.mean_abs_residual == pytest.approx(1.75, rel=1e-12)
    assert got.rms_residual == pytest.approx(2.5, rel=1e-12)


@pytest.mark.parametrize("scale", [1e-150, 1e-6, 1.0, 1e150])
def test_op07_is_scale_safe(engine, scale):
    """Extreme magnitudes must not overflow into a silent zero."""
    vector = np.array([1.0, -2.0, 3.0, -4.0])
    got = engine.swi_op_07_stress_energy_conservation(scale * vector)
    assert math.isfinite(got.max_abs_residual)
    assert got.max_abs_residual == pytest.approx(4.0 * scale, rel=1e-9)


def test_op07_never_zeroes_an_infinite_entry(engine):
    got = engine.swi_op_07_stress_energy_conservation(
        np.array([np.inf, 0.0, 0.0, 0.0])
    )
    assert not math.isfinite(got.max_abs_residual)


# ---------------------------------------------------------------------- OP_08
def test_op08_vanishes_when_the_constraint_is_satisfied(engine):
    assert engine.swi_op_08_z4_auxiliary_constraint(np.zeros(4)).max_abs_residual == 0.0


def test_op08_measures_the_uniform_field(engine):
    got = engine.swi_op_08_z4_auxiliary_constraint(np.ones(4))
    assert got.max_abs_residual == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("magnitude", [1.0, 1e-6, 1e-120, 1e120])
def test_op08_is_scale_free(engine, magnitude):
    """R_i = Theta_,i - Z_i keeps its magnitude at every scale."""
    got = engine.swi_op_08_z4_auxiliary_constraint(np.full(4, magnitude))
    assert got.max_abs_residual == pytest.approx(magnitude, rel=1e-9)


# ---------------------------------------------------------------------- OP_09
def test_op09_vanishes_on_a_free_field(engine):
    got = engine.swi_op_09_matter_euler_lagrange(zeros((4, 4, 4)), zeros((4, 4, 4)))
    assert got.max_abs_residual == 0.0


def test_op09_detects_a_potential_gradient(engine):
    got = engine.swi_op_09_matter_euler_lagrange(zeros((4, 4, 4)), np.ones((4, 4, 4)))
    assert got.max_abs_residual > 0.0


def test_op09_checks_the_field_alignment(engine):
    with pytest.raises(ValueError, match="box_phi"):
        engine.swi_op_09_matter_euler_lagrange(zeros((4, 4, 4)), np.zeros(()))


# ---------------------------------------------------------------------- OP_10
def test_op10_gate_passes_the_masked_residual(engine):
    gate = np.array([0.0, 1.0, 0.0, 1.0])
    got = engine.swi_op_10_boundary_localized_residual(gate, np.full(4, 5.0))
    assert got.max_abs_residual == pytest.approx(5.0, rel=1e-12)


def test_op10_ignores_residual_outside_the_gate(engine):
    """A huge bulk residual must not leak through a closed gate."""
    gate = np.array([0.0, 0.0, 0.0, 1.0])
    residual = np.array([1e6, 1e6, 1e6, 0.0])
    got = engine.swi_op_10_boundary_localized_residual(gate, residual)
    assert got.max_abs_residual == 0.0


def test_op10_does_not_mutate_its_inputs(engine):
    gate = np.array([0.0, 1.0, 0.0, 1.0])
    residual = np.full(4, 5.0)
    gate_before, residual_before = gate.copy(), residual.copy()
    engine.swi_op_10_boundary_localized_residual(gate, residual)
    assert np.array_equal(gate, gate_before)
    assert np.array_equal(residual, residual_before)


# ------------------------------------------------------- OP_14 coupled union
def test_op14_requires_ndarray_operands(engine):
    with pytest.raises(TypeError, match="ndarray"):
        engine.swi_op_coupled_adm_block_union(1.0, np.zeros((3, 3)))


def test_op14_vanishes_when_both_blocks_vanish(engine):
    got = engine.swi_op_coupled_adm_block_union(zeros((3, 3)), zeros((3, 3)))
    assert got.max_abs_residual == 0.0


def test_op14_takes_the_root_sum_of_squares(engine):
    got = engine.swi_op_coupled_adm_block_union(3.0 * np.ones((3, 3)), 4.0 * np.ones((3, 3)))
    assert got.max_abs_residual == pytest.approx(math.hypot(4.0, 4.0), rel=1e-12)


def test_op14_does_not_collapse_overflowing_blocks(engine):
    """The union must stay finite when the two blocks fight extreme scales."""
    got = engine.swi_op_coupled_adm_block_union(
        1e-140 * np.ones((3, 3)), 1e140 * np.ones((3, 3))
    )
    assert math.isfinite(got.max_abs_residual)
    assert got.max_abs_residual == pytest.approx(1e140 * math.sqrt(2.0), rel=1e-9)
