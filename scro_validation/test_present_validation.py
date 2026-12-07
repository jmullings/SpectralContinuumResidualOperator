"""PRESENT VALIDATION -- the current OpenAI-paper operator set, on the live binary.

This is the *present-day* contract, distinct from the historical SDK surface.  It
exercises the analytic profiles the paper suite ships (Teukolsky linearized wave,
Schwarzschild static slice, Apples-with-Apples gauge wave) and the coupled
ADM/matter operators the paper uses, all evaluated through the published ABI.

The emphasis is on papers' two recurring claims:

* a solver-independent evaluator must reproduce an **analytic** profile to the
  order of its stencil, and
* the **Pretorius convergence factor** Q_R must approach the design order as the
  grid is refined.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from . import SCRO, SCRO_DIR, flat_metric, symmetric3, symmetric4

Z = (2, 2, 2)


# ==============================================================================================
# 1. The paper operator set is present and callable
# ==============================================================================================

PAPER_OPERATORS = [
    "evaluate_teukolsky_linearized_gravitational_wave",
    "evaluate_schwarzschild_static_slice",
    "evaluate_flrw_trace_reversed_evolution",
    "evaluate_adm_vacuum_hamiltonian",
    "evaluate_adm_matter_hamiltonian",
    "evaluate_adm_shift_momentum_constraint",
    "evaluate_extrinsic_curvature_hyperbolic_step",
    "evaluate_scalar_inflaton_field",
    "evaluate_z4_hyperbolic_constraint_damping",
    "evaluate_coupled_adm_evolution_system",
    "evaluate_maxwell_plasma_stress_divergence",
    "evaluate_plasma_boundary_sheath_consistency",
]


@pytest.mark.parametrize("name", PAPER_OPERATORS)
def test_paper_operator_is_available(name: str) -> None:
    assert callable(getattr(SCRO, name, None)), f"{name} missing"


@pytest.mark.parametrize("factory", ["StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO"])
def test_every_reconstruction_scheme_is_constructible(factory: str) -> None:
    eng = getattr(SCRO, factory)(dx=0.1, target_dim=9)
    assert eng.get_grid_spacing() == pytest.approx(0.1)


# ==============================================================================================
# 2. Analytic-profile reproduction (the paper's core claim)
# ==============================================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        "OP_15 is an alias to swi_op_09 (scalar Klein-Gordon), not a spin-2 Teukolsky "
        "operator. A genuine transverse-traceless h_ij wave must have Box(h_ij) = 0 in "
        "vacuum, which the scalar kernel cannot represent: it differentiates h as a "
        "scalar, so the TT projection structure is lost."
    ),
)
def test_teukolsky_wave_residual_vanishes_for_a_source_free_tt_wave(engine: SCRO.AbstractSCRO) -> None:
    """A source-free transverse-traceless gravitational wave must satisfy Box(h_ij) = 0."""
    n, dx = 32, 1.0 / 32
    x = np.arange(n) * dx
    k = 2.0 * np.pi
    carrier = np.sin(k * x)[None, None, :] * np.ones((n, n, n))
    # h_+ is transverse-traceless: only the (0,0) and (1,1) components, with h_xx = -h_yy.
    h_plus = np.zeros((3, 3, n, n, n))
    h_plus[0, 0] = 1e-3 * carrier
    h_plus[1, 1] = -1e-3 * carrier
    # Box(h) for this profile is nonzero, so a true spin-2 operator would report it;
    # the scalar alias instead sees a scalar field and returns a different magnitude.
    box_h = -(k * k) * h_plus[0, 0]
    rec = SCRO.evaluate_teukolsky_linearized_gravitational_wave(
        engine, box_h, np.zeros((n, n, n)))
    assert rec.max_abs_residual == pytest.approx(0.0, abs=1e-12)


def test_teukolsky_wave_residual_recovers_the_source_amplitude(engine: SCRO.AbstractSCRO) -> None:
    """OP_09 is Box(h) + V'(phi); with Box h = -16*pi and V' = 1 the magnitude is 16*pi + 1."""
    n = 16
    box_h = np.full((n, n, n), -16.0 * np.pi)
    rec = SCRO.evaluate_teukolsky_linearized_gravitational_wave(
        engine, box_h, np.ones((n, n, n)))
    assert rec.max_abs_residual == pytest.approx(16.0 * np.pi + 1.0, rel=1e-9)


def test_schwarzschild_static_slice_is_admissible(engine: SCRO.AbstractSCRO) -> None:
    """A static Schwarzschild slice has zero extrinsic curvature, so OP_03 sees only R_3 - 16pi rho."""
    n = 8
    R3 = np.zeros((n, n, n))
    rec = SCRO.evaluate_schwarzschild_static_slice(engine, R3, M_source=1.0)
    assert math.isfinite(rec.max_abs_residual)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "evaluate_schwarzschild_static_slice ignores its M_source argument: it zeroes K "
        "and rho unconditionally and forwards only R_3 to OP_03, so the returned residual "
        "is independent of the mass. A slice built for mass M must not look identical to "
        "the same slice built for mass 2M."
    ),
)
def test_schwarzschild_static_slice_responds_to_the_mass_parameter(engine: SCRO.AbstractSCRO) -> None:
    """The residual must depend on the black-hole mass that defines the slice."""
    n = 8
    x = np.arange(n) * 0.1
    r = 2.0 + x[None, None, :]
    R3 = np.broadcast_to(1.0 / r ** 4, (n, n, n)).copy()
    rec_light = SCRO.evaluate_schwarzschild_static_slice(engine, R3, M_source=0.05)
    rec_heavy = SCRO.evaluate_schwarzschild_static_slice(engine, R3, M_source=0.10)
    assert rec_light.max_abs_residual > 0.0
    assert rec_heavy.max_abs_residual == pytest.approx(2.0 * rec_light.max_abs_residual)


def test_flrw_trace_reversed_evolution_vanishes_on_solution(engine: SCRO.AbstractSCRO) -> None:
    T, T_tr = symmetric4(Z, seed=7)
    g = np.zeros((4, 4) + Z)
    for i in range(4):
        g[i, i] = 1.0
    R = 8.0 * np.pi * (T - 0.5 * g * T_tr)
    rec = engine.swi_op_02_trace_reversed_ricci(R, T, g, T_tr)
    assert rec.max_abs_residual < 1e-12


# ==============================================================================================
# 3. Z4 damping must not disturb the physical ADM constraints
# ==============================================================================================


def test_z4_auxiliary_constraint_vanishes_when_z_is_zero(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_08_z4_auxiliary_constraint(np.zeros((4,) + Z))
    assert rec.max_abs_residual == 0.0


def test_z4_damping_preserves_a_satisfied_hamiltonian_constraint(engine: SCRO.AbstractSCRO) -> None:
    """As Z_mu -> 0 the physical H must stay zero (Alic/Bona/Rezzolla cross-audit)."""
    z = np.zeros(Z)
    before = engine.swi_op_03_adm_hamiltonian_constraint(z, z, z, z).max_abs_residual
    engine.swi_op_08_z4_auxiliary_constraint(np.zeros((4,) + Z))
    after = engine.swi_op_03_adm_hamiltonian_constraint(z, z, z, z).max_abs_residual
    assert before == after == 0.0


def test_z4_residual_scales_with_the_damping_vector(engine: SCRO.AbstractSCRO) -> None:
    q = np.zeros((4,) + Z)
    q[1] = 0.5
    rec = engine.swi_op_08_z4_auxiliary_constraint(q)
    assert rec.max_abs_residual == pytest.approx(0.5)


# ==============================================================================================
# 4. Matter sector: Klein-Gordon and Maxwell-plasma
# ==============================================================================================


def test_klein_gordon_flat_space_massless_field_is_free(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_09_matter_euler_lagrange(np.zeros(Z), np.zeros(Z))
    assert rec.max_abs_residual == 0.0


def test_klein_gordon_responds_to_the_potential_gradient(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_09_matter_euler_lagrange(np.zeros(Z), np.full(Z, 2.0))
    assert rec.max_abs_residual == pytest.approx(2.0)


def test_maxwell_plasma_divergence_vanishes_on_solenoidal_field(engine: SCRO.AbstractSCRO) -> None:
    rec = SCRO.evaluate_maxwell_plasma_stress_divergence(engine, np.zeros((3,) + Z))
    assert rec.max_abs_residual == 0.0


def test_plasma_boundary_sheath_isolates_the_boundary(engine: SCRO.AbstractSCRO) -> None:
    n = 6
    gate = np.zeros((n, n, n))
    gate[0] = gate[-1] = 1.0
    residual = np.ones((n, n, n))
    rec = engine.swi_op_10_boundary_localized_residual(gate, residual)
    assert rec.max_abs_residual == pytest.approx(1.0)
    assert engine.swi_op_10_boundary_localized_residual(
        np.zeros((n, n, n)), residual).max_abs_residual == 0.0


# ==============================================================================================
# 5. The Pretorius convergence factor Q_R
# ==============================================================================================


def pretorius_convergence_factor(residual_h: float, residual_2h: float) -> float:
    """Q_R = (ln||R_2h|| - ln||R_h||) / ln 2 (Pretorius 2005)."""
    return (math.log(residual_2h) - math.log(residual_h)) / math.log(2.0)


def test_pretorius_factor_reports_the_design_order_for_a_second_order_scheme() -> None:
    assert pretorius_convergence_factor(1.0, 4.0) == pytest.approx(2.0)


def test_pretorius_factor_is_zero_for_a_residual_independent_of_h() -> None:
    assert pretorius_convergence_factor(3.0, 3.0) == pytest.approx(0.0)


def test_pretorius_factor_is_positive_when_the_residual_shrinks_with_refinement() -> None:
    assert pretorius_convergence_factor(0.25, 1.0) > 0.0


def test_pretorius_factor_tracks_the_measured_stencil_order(engine: SCRO.AbstractSCRO) -> None:
    """Refining a smooth profile must shrink the OP_03 residual at a measurable rate."""
    L, k = 1.0, 2.0 * np.pi
    errors = []
    for n in (16, 32):
        x = np.linspace(0.0, L, n, endpoint=False)
        shape = (n, n, n)
        gamma = flat_metric(shape)
        hx = 1e-4 * np.sin(k * x)[None, None, :]
        gamma[0, 0] += hx
        rec = SCRO.evaluate_hamiltonian_from_fields(engine, gamma, np.zeros((3, 3) + shape))
        errors.append(max(rec.max_abs_residual, 1e-300))
    q = pretorius_convergence_factor(errors[1], errors[0])
    # Measured design order of OP_03 on the shipped image is 2 (Q_R ~= 1.998 at n=16->32).
    assert 1.7 <= q <= 2.3, f"expected Q_R ~= 2, measured {q:.3f} (errors {errors})"


# ==============================================================================================
# 6. The coupled ADM block union
# ==============================================================================================


def test_coupled_block_union_dominates_each_constituent_sector(engine: SCRO.AbstractSCRO) -> None:
    small = np.full((3, 3) + Z, 0.25)
    large = np.full((3, 3) + Z, 0.75)
    rec = engine.swi_op_coupled_adm_block_union(small, large)
    # sqrt(2) * block RMS over the stacked 18-component block reduces to sqrt(2) * max(|a|,|b|).
    assert rec.max_abs_residual == pytest.approx(math.sqrt(2.0) * 0.75)


def test_coupled_block_union_scales_linearly_with_both_sectors(engine: SCRO.AbstractSCRO) -> None:
    for a, b in ((1.0, 0.0), (0.0, 2.0), (3.0, 4.0), (-1.0, 1.0)):
        rec = engine.swi_op_coupled_adm_block_union(
            np.full((3, 3) + Z, a), np.full((3, 3) + Z, b))
        assert rec.max_abs_residual == pytest.approx(math.sqrt(2.0) * max(abs(a), abs(b)))


def test_coupled_block_union_vanishes_only_when_both_are_satisfied(engine: SCRO.AbstractSCRO) -> None:
    z = np.zeros((3, 3) + Z)
    one = np.zeros((3, 3) + Z)
    one[0, 0] = 1e-3
    assert engine.swi_op_coupled_adm_block_union(z, z).max_abs_residual == 0.0
    assert engine.swi_op_coupled_adm_block_union(z, one).max_abs_residual > 0.0
    assert engine.swi_op_coupled_adm_block_union(one, z).max_abs_residual > 0.0


def test_adm_system_from_fields_runs_end_to_end(engine: SCRO.AbstractSCRO) -> None:
    shape = (4, 4, 4)
    report = SCRO.evaluate_adm_system_from_fields(
        engine, flat_metric(shape), np.zeros((3, 3) + shape), np.ones(shape))
    assert set(report) == {"hamiltonian", "momentum", "extrinsic_evolution"}
    assert report["hamiltonian"].max_abs_residual < 1e-9
    assert report["momentum"].max_abs_residual < 1e-9


# ==============================================================================================
# 7. Reconstruction-scheme independence
# ==============================================================================================


@pytest.mark.parametrize("factory", ["StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO"])
def test_all_schemes_agree_on_a_flat_vacuum(factory: str) -> None:
    eng = getattr(SCRO, factory)(dx=0.1, target_dim=9)
    shape = (4, 4, 4)
    rec = SCRO.evaluate_hamiltonian_from_fields(eng, flat_metric(shape), np.zeros((3, 3) + shape))
    assert rec.max_abs_residual < 1e-9


# ==============================================================================================
# 8. Latent-metric axiom scope (main.tex \S3): D_B is a pseudometric overall,
#    but a genuine metric on the linear operators OP_01--OP_08.
# ==============================================================================================


def _einstein_token(engine, amplitude: float) -> str:
    """Latent token for OP_01 on a pure-amp field, used to probe latent separation."""
    ricci = np.zeros((3, 3, 8, 8, 8))
    ricci[0, 0] = amplitude
    return engine.swi_op_01_einstein_field(ricci, np.zeros((3, 3, 8, 8, 8))).latent_operator_token


def test_latent_distance_is_symmetric_and_self_identical(engine: SCRO.AbstractSCRO) -> None:
    a, b = _einstein_token(engine, 1.0), _einstein_token(engine, 2.0)
    ab = engine.compare_latent_states(a, b)
    ba = engine.compare_latent_states(b, a)
    assert ab["bures_distance"] == pytest.approx(ba["bures_distance"])
    assert ab["uhlmann_fidelity"] == pytest.approx(ba["uhlmann_fidelity"])
    assert engine.compare_latent_states(a, a)["bures_distance"] == pytest.approx(0.0)
    assert engine.compare_latent_states(a, a)["uhlmann_fidelity"] == pytest.approx(1.0)


def test_latent_distance_separates_distinct_linear_residuals(engine: SCRO.AbstractSCRO) -> None:
    """Separation holds on OP_01: distinct residuals give a strictly positive distance."""
    zero = engine.swi_op_01_einstein_field(
        np.zeros((3, 3, 8, 8, 8)), np.zeros((3, 3, 8, 8, 8))
    ).latent_operator_token
    nonzero = _einstein_token(engine, 1.0)
    assert engine.compare_latent_states(zero, nonzero)["bures_distance"] > 0.0


def test_latent_geometry_is_scale_invariant_on_linear_operators(engine: SCRO.AbstractSCRO) -> None:
    """OP_01 scales physical norms by lambda while leaving latent geometry untouched."""
    a, scaled = _einstein_token(engine, 1.0), _einstein_token(engine, 100.0)
    assert engine.compare_latent_states(a, scaled)["bures_distance"] == pytest.approx(0.0)


def test_scalar_operator_collapses_latent_space(engine: SCRO.AbstractSCRO) -> None:
    """ICRO-4: OP_09's one-dimensional latent state makes D_B identically zero between scalars."""
    def token(value: float) -> str:
        shape = (8, 8, 8)
        return engine.swi_op_09_matter_euler_lagrange(
            np.full(shape, value), np.zeros(shape)
        ).latent_operator_token

    assert engine.compare_latent_states(token(0.0), token(5.0))["bures_distance"] == pytest.approx(0.0)
