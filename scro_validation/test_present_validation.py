"""PRESENT VALIDATION -- the current OpenAI-paper operator set, on the live binary.

This is the *present-day* contract, distinct from the historical SDK surface.  It
exercises the analytic profiles the paper suite ships (Teukolsky linearized wave,
Schwarzschild static slice, Apples-with-Apples gauge wave) and the coupled
ADM/matter operators the paper uses, all evaluated through the published ABI.

The emphasis is on the two recurring claims:

* a solver-independent evaluator must reproduce an **analytic** profile to the
  order of its stencil (FD4 = 4th order on ``StandardGridSCRO``), and
* the **Pretorius convergence factor** Q_R must approach the design order as the
  grid is refined (with ``dx = L / n`` varied consistently).
"""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pytest

from . import SCRO, flat_metric, symmetric3, symmetric4

from scro_harness import (
    SCROHarness,
    pretorius_q,
)

Z = (2, 2, 2)


def compare(harness: SCROHarness, a: str, b: str) -> Dict[str, Any]:
    """Latent-state comparison on the active engine (not an operator code)."""
    out: Dict[str, Any] = harness.active().compare_latent_states(a, b)
    return out


# ==============================================================================================
# 1. The paper operator set is present and callable
# ==============================================================================================

PAPER_OPERATORS = [
    "evaluate_einstein_vacuum_field",
    "evaluate_einstein_matter_coupling",
    "evaluate_flrw_trace_reversed_evolution",
    "evaluate_adm_vacuum_hamiltonian",
    "evaluate_adm_matter_hamiltonian",
    "evaluate_schwarzschild_static_slice",
    "evaluate_adm_shift_momentum_constraint",
    "evaluate_spatial_metric_kinematics",
    "evaluate_extrinsic_curvature_hyperbolic_step",
    "evaluate_relativistic_fluid_stress_conservation",
    "evaluate_maxwell_plasma_stress_divergence",
    "evaluate_z4_hyperbolic_constraint_damping",
    "evaluate_scalar_inflaton_field",
    "evaluate_plasma_boundary_sheath_consistency",
    "evaluate_coupled_adm_evolution_system",
    "evaluate_teukolsky_linearized_gravitational_wave",
]


@pytest.mark.parametrize("name", PAPER_OPERATORS)
def test_paper_operator_is_available(name: str) -> None:
    assert callable(getattr(SCRO, name, None)), f"{name} missing"


@pytest.mark.parametrize("factory", ["StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO"])
def test_every_reconstruction_scheme_is_constructible(harness: SCROHarness, factory: str) -> None:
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
def test_teukolsky_wave_residual_vanishes_for_a_source_free_tt_wave(harness: SCROHarness) -> None:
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
    rec = harness.eval("OP_09", box_phi=box_h, dV_phi=np.zeros((n, n, n)))
    assert rec.max_abs_residual == pytest.approx(0.0, abs=1e-12)


def test_teukolsky_wave_residual_recovers_the_source_amplitude(harness: SCROHarness) -> None:
    """OP_09 is Box(h) + V'(phi); with Box h = -16*pi and V' = 1 the magnitude is 16*pi + 1."""
    n = 16
    box_h = np.full((n, n, n), -16.0 * np.pi)
    rec = harness.eval("OP_09", box_phi=box_h, dV_phi=np.ones((n, n, n)))
    assert rec.max_abs_residual == pytest.approx(16.0 * np.pi + 1.0, rel=1e-9)


def test_schwarzschild_static_slice_is_admissible(harness: SCROHarness) -> None:
    """A static Schwarzschild slice has zero extrinsic curvature, so OP_03 sees only R_3 - 16pi rho."""
    n = 8
    R3 = np.zeros((n, n, n))
    rec = harness.from_fields("evaluate_schwarzschild_static_slice", R3=R3, M_source=1.0)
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
def test_schwarzschild_static_slice_responds_to_the_mass_parameter(harness: SCROHarness) -> None:
    """The residual must depend on the black-hole mass that defines the slice."""
    n = 8
    x = np.arange(n) * 0.1
    r = 2.0 + x[None, None, :]
    R3 = np.broadcast_to(1.0 / r ** 4, (n, n, n)).copy()
    rec_light = harness.from_fields("evaluate_schwarzschild_static_slice", R3=R3, M_source=0.05)
    rec_heavy = harness.from_fields("evaluate_schwarzschild_static_slice", R3=R3, M_source=0.10)
    assert rec_light.max_abs_residual > 0.0
    assert rec_heavy.max_abs_residual == pytest.approx(2.0 * rec_light.max_abs_residual)


def test_flrw_trace_reversed_evolution_vanishes_on_solution(harness: SCROHarness) -> None:
    T, T_tr = symmetric4(Z, seed=7)
    g = np.zeros((4, 4) + Z)
    for i in range(4):
        g[i, i] = 1.0
    R = 8.0 * np.pi * (T - 0.5 * g * T_tr)
    rec = harness.eval("OP_02", Ric=R, T=T, g=g, T_tr=T_tr)
    assert rec.max_abs_residual < 1e-12


# ==============================================================================================
# 3. Z4 damping must not disturb the physical ADM constraints
# ==============================================================================================

def test_z4_auxiliary_constraint_vanishes_when_z_is_zero(harness: SCROHarness) -> None:
    rec = harness.eval("OP_08", Z4=np.zeros((4,) + Z))
    assert rec.max_abs_residual == 0.0


def test_z4_damping_preserves_a_satisfied_hamiltonian_constraint(harness: SCROHarness) -> None:
    """As Z_mu -> 0 the physical H must stay zero (Alic/Bona/Rezzolla cross-audit)."""
    z = np.zeros(Z)
    before = harness.eval("OP_03", R3=z, K_tr=z, K_sq=z, rho=z).max_abs_residual
    harness.eval("OP_08", Z4=np.zeros((4,) + Z))
    after = harness.eval("OP_03", R3=z, K_tr=z, K_sq=z, rho=z).max_abs_residual
    assert before == after == 0.0


def test_z4_residual_scales_with_the_damping_vector(harness: SCROHarness) -> None:
    q = np.zeros((4,) + Z)
    q[1] = 0.5
    rec = harness.eval("OP_08", Z4=q)
    assert rec.max_abs_residual == pytest.approx(0.5)


# ==============================================================================================
# 4. Matter sector: Klein-Gordon and Maxwell-plasma
# ==============================================================================================

def test_klein_gordon_flat_space_massless_field_is_free(harness: SCROHarness) -> None:
    rec = harness.eval("OP_09", box_phi=np.zeros(Z), dV_phi=np.zeros(Z))
    assert rec.max_abs_residual == 0.0


def test_klein_gordon_responds_to_the_potential_gradient(harness: SCROHarness) -> None:
    rec = harness.eval("OP_09", box_phi=np.zeros(Z), dV_phi=np.full(Z, 2.0))
    assert rec.max_abs_residual == pytest.approx(2.0)


def test_maxwell_plasma_divergence_vanishes_on_solenoidal_field(harness: SCROHarness) -> None:
    rec = harness.from_fields("evaluate_maxwell_plasma_stress_divergence", div_T=np.zeros((3,) + Z))
    assert rec.max_abs_residual == 0.0


def test_plasma_boundary_sheath_isolates_the_boundary(harness: SCROHarness) -> None:
    n = 6
    gate = np.zeros((n, n, n))
    gate[0] = gate[-1] = 1.0
    residual = np.ones((n, n, n))
    rec = harness.eval("OP_10", gate=gate, inner=residual)
    assert rec.max_abs_residual == pytest.approx(1.0)
    assert harness.eval(
        "OP_10", gate=np.zeros((n, n, n)), inner=residual
    ).max_abs_residual == 0.0


# ==============================================================================================
# 5. The Pretorius convergence factor Q_R
# ==============================================================================================

def test_pretorius_factor_reports_the_design_order_for_a_second_order_scheme() -> None:
    assert pretorius_q(0.25, 1.0) == pytest.approx(2.0)


def test_pretorius_factor_is_zero_for_a_residual_independent_of_h() -> None:
    assert pretorius_q(3.0, 3.0) == pytest.approx(0.0)


def test_pretorius_factor_is_positive_when_the_residual_shrinks_with_refinement() -> None:
    assert pretorius_q(0.25, 1.0) > 0.0


def test_pretorius_factor_tracks_the_measured_stencil_order(harness: SCROHarness) -> None:
    """Refining a smooth curved profile with dx = L / n tracks OP_03's FD4 stencil order (~4.0)."""
    L, k, eps = 1.0, 2.0 * np.pi, 1e-4
    # For gamma = diag(1 + eps * sin(k*z), 1, 1), exact continuum R_3(z) = -f''/f + (f')^2/(2 f^2).
    # At sin(k*z) = -1, f = 1 - eps, f' = 0, f'' = eps * k^2, so max |R_3| = eps * k^2 / (1 - eps).
    exact_max = (eps * k * k) / (1.0 - eps)
    errors = []
    for n in (16, 32):
        x = np.linspace(0.0, L, n, endpoint=False)
        shape = (n, n, n)
        gamma = flat_metric(shape)
        gamma[0, 0] += eps * np.sin(k * x)[None, None, :]
        rec = harness.from_fields(
            "hamiltonian", gamma=gamma, K=np.zeros((3, 3) + shape), dx=L / n
        )
        errors.append(max(abs(rec.max_abs_residual - exact_max), 1e-300))
    q = pretorius_q(errors[1], errors[0])
    assert 3.7 <= q <= 4.3, f"expected FD4 Q_R ~= 4.0, measured {q:.3f} (errors {errors})"


# ==============================================================================================
# 6. The coupled ADM block union
# ==============================================================================================

def test_coupled_block_union_dominates_each_constituent_sector(harness: SCROHarness) -> None:
    small = np.full((3, 3) + Z, 0.25)
    large = np.full((3, 3) + Z, 0.75)
    rec = harness.eval("OP_14", kin=small, ext=large)
    # sqrt(2) * block RMS over the stacked 18-component block reduces to sqrt(2) * max(|a|,|b|).
    assert rec.max_abs_residual == pytest.approx(math.sqrt(2.0) * 0.75)


def test_coupled_block_union_scales_linearly_with_both_sectors(harness: SCROHarness) -> None:
    for a, b in ((1.0, 0.0), (0.0, 2.0), (3.0, 4.0), (-1.0, 1.0)):
        rec = harness.eval(
            "OP_14", kin=np.full((3, 3) + Z, a), ext=np.full((3, 3) + Z, b)
        )
        assert rec.max_abs_residual == pytest.approx(math.sqrt(2.0) * max(abs(a), abs(b)))


def test_coupled_block_union_vanishes_only_when_both_are_satisfied(harness: SCROHarness) -> None:
    z = np.zeros((3, 3) + Z)
    one = np.zeros((3, 3) + Z)
    one[0, 0] = 1e-3
    assert harness.eval("OP_14", kin=z, ext=z).max_abs_residual == 0.0
    assert harness.eval("OP_14", kin=z, ext=one).max_abs_residual > 0.0
    assert harness.eval("OP_14", kin=one, ext=z).max_abs_residual > 0.0


def test_adm_system_from_fields_runs_end_to_end(harness: SCROHarness) -> None:
    shape = (4, 4, 4)
    report = harness.from_fields(
        "adm_system", gamma=flat_metric(shape), K=np.zeros((3, 3) + shape), alpha=np.ones(shape))
    assert set(report) == {"hamiltonian", "momentum", "extrinsic_evolution"}
    assert report["hamiltonian"].max_abs_residual < 1e-9
    assert report["momentum"].max_abs_residual < 1e-9


# ==============================================================================================
# 7. Reconstruction-scheme independence
# ==============================================================================================

@pytest.mark.parametrize("factory", ["StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO"])
def test_all_schemes_agree_on_a_flat_vacuum(harness: SCROHarness, factory: str) -> None:
    eng = getattr(SCRO, factory)(dx=0.1, target_dim=9)
    shape = (4, 4, 4)
    rec = harness.eval(
        "OP_03",
        R3=np.zeros(shape),
        K_tr=np.zeros(shape),
        K_sq=np.zeros(shape),
        rho=np.zeros(shape),
        engine=eng,
    )
    assert rec.max_abs_residual < 1e-9


# ==============================================================================================
# 8. Latent-metric axiom scope (main.tex \S3 vs actual HSO lift):
#    D_B is a scale-invariant projective metric on multi-component tensor/vector
#    lifts (D >= 3: OP_01, OP_02, OP_04, OP_05, OP_06, OP_07, OP_08, OP_14), and
#    collapses identically on 1D scalar lifts (D = 1: OP_03, OP_09, OP_10, OP_15).
# ==============================================================================================

def _einstein_token(harness: SCROHarness, amplitude: float) -> str:
    """Latent token for OP_01 on a 4D pure-amp field, used to probe latent separation."""
    g = np.zeros((4, 4, 8, 8, 8))
    g[0, 0] = amplitude
    token: str = harness.eval("OP_01", G=g, T=np.zeros((4, 4, 8, 8, 8))).latent_operator_token
    return token


def test_latent_distance_is_symmetric_and_self_identical(harness: SCROHarness) -> None:
    a, b = _einstein_token(harness, 1.0), _einstein_token(harness, 2.0)
    ab = compare(harness, a, b)
    ba = compare(harness, b, a)
    assert ab["bures_distance"] == pytest.approx(ba["bures_distance"])
    assert ab["uhlmann_fidelity"] == pytest.approx(ba["uhlmann_fidelity"])
    assert compare(harness, a, a)["bures_distance"] == pytest.approx(0.0)
    assert compare(harness, a, a)["uhlmann_fidelity"] == pytest.approx(1.0)


def test_latent_distance_separates_distinct_linear_residuals(harness: SCROHarness) -> None:
    """Separation holds on OP_01: distinct residuals give a strictly positive distance."""
    z = np.zeros((4, 4, 8, 8, 8))
    zero = harness.eval("OP_01", G=z, T=z).latent_operator_token
    nonzero = _einstein_token(harness, 1.0)
    assert compare(harness, zero, nonzero)["bures_distance"] > 0.0


def test_latent_distance_separates_distinct_nonzero_directions(harness: SCROHarness) -> None:
    """Distinct nonzero tensor directions yield a strictly positive Bures distance on OP_01."""
    g1 = np.zeros((4, 4, 8, 8, 8))
    g2 = np.zeros((4, 4, 8, 8, 8))
    g1[0, 0] = 1.0
    g2[1, 1] = 1.0
    t = np.zeros((4, 4, 8, 8, 8))
    a = harness.eval("OP_01", G=g1, T=t).latent_operator_token
    b = harness.eval("OP_01", G=g2, T=t).latent_operator_token
    assert compare(harness, a, b)["bures_distance"] > 1.0


def test_latent_geometry_is_scale_invariant_on_linear_operators(harness: SCROHarness) -> None:
    """OP_01 scales physical norms by lambda while leaving latent geometry untouched."""
    a, scaled = _einstein_token(harness, 1.0), _einstein_token(harness, 100.0)
    assert compare(harness, a, scaled)["bures_distance"] == pytest.approx(0.0)


def test_scalar_hamiltonian_collapses_latent_space(harness: SCROHarness) -> None:
    """OP_03 lifts a 1-component scalar residual, so its 1x1 density matrix collapses D_B to 0."""
    shape = (8, 8, 8)
    z = np.zeros(shape)
    a = harness.eval("OP_03", R3=z, K_tr=z, K_sq=z, rho=z).latent_operator_token
    b = harness.eval("OP_03", R3=np.full(shape, 5.0), K_tr=z, K_sq=z, rho=z).latent_operator_token
    assert compare(harness, a, b)["bures_distance"] == pytest.approx(0.0)


def test_scalar_operator_collapses_latent_space(harness: SCROHarness) -> None:
    """ICRO-4: OP_09's one-dimensional latent state makes D_B identically zero between scalars."""
    def token(value: float) -> str:
        shape = (8, 8, 8)
        token: str = harness.eval(
            "OP_09", box_phi=np.full(shape, value), dV_phi=np.zeros(shape)
        ).latent_operator_token
        return token

    assert compare(harness, token(0.0), token(5.0))["bures_distance"] == pytest.approx(0.0)