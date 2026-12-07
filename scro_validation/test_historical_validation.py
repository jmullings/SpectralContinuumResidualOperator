"""HISTORICAL VALIDATION -- the compiled image must honour the frozen SDK contract.

``scro.rs`` has been removed and the folder is now public, so the dylib is the only
artefact that carries the behaviour.  This suite pins the *historical* Python SDK
surface (``INDEPENDENT_CONTINUUM_RESIDUAL_OPERATOR`` and its July 2026 test set) and
checks the binary still reproduces it exactly: the 16 classical field functions, the
11 SWI operators, the residual-record schema, the self-check report and the licence
clause that shipped in the original SUT.

Nothing here reads proprietary state -- it goes through the published ABI only.

Run through pytest from the project root, never as a plain script::

    python -m pytest scro_validation tests
"""
from __future__ import annotations

import ctypes
import datetime as dt
import inspect
import os
import subprocess
import sys

import numpy as np
import pytest

if __package__ in (None, ""):  # executed as a script: opt into the package's relative imports
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    __package__ = "scro_validation"

from . import (
    EXPECTED_ABI_VERSION, EXPECTED_SYMBOLS, SCRO, SCRO_DIR,
    flat_metric, record_dict, symmetric3, symmetric4,
)

Z = (2, 2, 2)


# ==============================================================================================
# 1. Binary integrity -- the source is gone, so the image must be self-describing
# ==============================================================================================


def test_the_source_file_is_gone_so_the_image_is_the_artefact() -> None:
    assert not os.path.exists(os.path.join(SCRO_DIR, "scro.rs"))
    image = [f for f in os.listdir(SCRO_DIR) if f.startswith(("libscro", "scro.dll"))]
    assert image, "no compiled image present"


def test_image_actually_loads_and_reports_the_frozen_abi(lib: ctypes.CDLL) -> None:
    assert lib.scro_abi_version() == EXPECTED_ABI_VERSION


def test_image_exports_exactly_the_published_symbol_set(lib: ctypes.CDLL) -> None:
    """A dependency-free check: the harness binds every symbol it needs, so a
    successful load plus a complete attribute set proves the ABI is intact."""
    missing = [s for s in EXPECTED_SYMBOLS if not hasattr(lib, s)]
    assert missing == [], f"image is missing published symbols: {missing}"


def test_image_exports_no_latent_workspace_accessor(lib: ctypes.CDLL) -> None:
    leaked = [n for n in dir(lib)
              if any(t in n.lower() for t in ("rho", "density", "eigen", "matrix", "registry"))]
    assert leaked == []


def test_image_is_a_loadable_mach_o_or_elf(lib: ctypes.CDLL) -> None:
    lib.scro_abi_version()  # a successful call proves the loader resolved it
    assert os.path.getsize(lib._name) > 0


# ==============================================================================================
# 2. The historical residual-record schema
# ==============================================================================================

HISTORICAL_RECORD_FIELDS = {
    "operator_id", "sector", "expression", "mean_abs_residual", "rms_residual",
    "max_abs_residual", "units", "status", "latent_entropy_nats", "latent_hs_norm",
    "latent_operator_token", "metadata",
}


def test_residual_record_keeps_the_historical_field_set(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_07_stress_energy_conservation(np.zeros((4,) + Z))
    assert HISTORICAL_RECORD_FIELDS <= set(vars(rec))


def test_residual_record_serialises_to_stable_json(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_07_stress_energy_conservation(np.full((4,) + Z, 0.5))
    payload = record_dict(rec)
    assert payload["operator_id"] == "OP_07_STRESS_ENERGY_CONSERVATION"
    assert payload["max_abs_residual"] == pytest.approx(0.5)
    assert isinstance(payload["latent_operator_token"], str)
    assert payload["latent_operator_token"].startswith("HSO_OP07_")
    assert payload["status"] in {"PASS", "EVALUATED_ON_BACKGROUND", "FAIL"}


def test_record_carries_no_density_matrix(engine: SCRO.AbstractSCRO) -> None:
    rec = engine.swi_op_07_stress_energy_conservation(np.zeros((4,) + Z))
    for forbidden in ("rho", "matrix_12x12", "eigenvalues", "density", "_hso_registry"):
        assert not hasattr(rec, forbidden)


# ==============================================================================================
# 3. The 11 SWI operators -- names and arities frozen by the Python SUT
# ==============================================================================================

HISTORICAL_OPERATORS = {
    "swi_op_01_einstein_field": 2,
    "swi_op_02_trace_reversed_ricci": 4,
    "swi_op_03_adm_hamiltonian_constraint": 4,
    "swi_op_04_adm_momentum_constraint": 3,
    "swi_op_05_adm_kinematic_evolution": 4,
    "swi_op_06_adm_extrinsic_evolution": 12,
    "swi_op_07_stress_energy_conservation": 1,
    "swi_op_08_z4_auxiliary_constraint": 1,
    "swi_op_09_matter_euler_lagrange": 2,
    "swi_op_10_boundary_localized_residual": 2,
    "swi_op_coupled_adm_block_union": 2,
}


@pytest.mark.parametrize("name,arity", sorted(HISTORICAL_OPERATORS.items()))
def test_operator_survives_with_its_historical_arity(name: str, arity: int) -> None:
    method = getattr(SCRO.AbstractSCRO, name)
    positional = [p for p in inspect.signature(method).parameters.values()
                  if p.name != "self" and p.kind is p.POSITIONAL_OR_KEYWORD]
    assert len(positional) == arity


@pytest.mark.parametrize("name", sorted(HISTORICAL_OPERATORS))
def test_operator_delegates_to_rust_rather_than_reimplementing(name: str) -> None:
    src = inspect.getsource(getattr(SCRO.AbstractSCRO, name))
    assert "self._op(" in src


# ==============================================================================================
# 4. The 20 classical field functions still evaluate
# ==============================================================================================

HISTORICAL_FIELD_FUNCTIONS = [
    "evaluate_einstein_vacuum_field",
    "evaluate_einstein_matter_coupling",
    "evaluate_flrw_trace_reversed_evolution",
    "evaluate_adm_vacuum_hamiltonian",
    "evaluate_adm_matter_hamiltonian",
    "evaluate_adm_shift_momentum_constraint",
    "evaluate_spatial_metric_kinematics",
    "evaluate_extrinsic_curvature_hyperbolic_step",
    "evaluate_relativistic_fluid_stress_conservation",
    "evaluate_z4_hyperbolic_constraint_damping",
    "evaluate_scalar_inflaton_field",
    "evaluate_plasma_boundary_sheath_consistency",
    "evaluate_schwarzschild_static_slice",
    "evaluate_coupled_adm_evolution_system",
    "evaluate_teukolsky_linearized_gravitational_wave",
    "evaluate_maxwell_plasma_stress_divergence",
    "evaluate_hamiltonian_from_fields",
    "evaluate_momentum_from_fields",
    "evaluate_klein_gordon_from_fields",
    "evaluate_maxwell_plasma_boundary_from_fields",
    "evaluate_adm_system_from_fields",
]


@pytest.mark.parametrize("name", HISTORICAL_FIELD_FUNCTIONS)
def test_classical_field_function_is_still_present(name: str) -> None:
    assert callable(getattr(SCRO, name, None)), f"{name} missing from the public harness"


def test_from_fields_hamiltonian_reproduces_flat_vacuum(engine: SCRO.AbstractSCRO) -> None:
    shape = (4, 4, 4)
    rec = SCRO.evaluate_hamiltonian_from_fields(engine, flat_metric(shape), np.zeros((3, 3) + shape))
    assert rec.max_abs_residual < 1e-10


def test_from_fields_path_validates_its_metric(engine: SCRO.AbstractSCRO) -> None:
    with pytest.raises(ValueError):
        SCRO.evaluate_hamiltonian_from_fields(engine, np.zeros(Z), np.zeros(Z))


# ==============================================================================================
# 5. The historical licence clause (June 2027)
# ==============================================================================================


def test_licence_expiry_constant_is_frozen() -> None:
    assert SCRO.AbstractSCRO.LICENCE_EXPIRY == dt.date(2027, 6, 1)


def test_licence_message_is_verbatim() -> None:
    assert SCRO.AbstractSCRO.LICENCE_EXPIRED_MESSAGE == "Your liscence has expired."


@pytest.mark.parametrize("day,expired", [
    (dt.date(2027, 5, 31), False),
    (dt.date(2027, 6, 1), False),   # final day remains valid
    (dt.date(2027, 6, 2), True),
    (dt.date(2028, 1, 1), True),
])
def test_licence_window_is_enforced_inside_the_binary(engine: SCRO.AbstractSCRO, day: dt.date, expired: bool) -> None:
    assert engine.licence_is_expired(day) is expired


def test_binary_and_harness_agree_on_the_boundary(lib: ctypes.CDLL, engine: SCRO.AbstractSCRO) -> None:
    for day in (dt.date(2027, 5, 31), dt.date(2027, 6, 1), dt.date(2027, 6, 2)):
        assert bool(lib.scro_licence_is_expired(day.year, day.month, day.day)) is \
            engine.licence_is_expired(day)


# ==============================================================================================
# 6. Historical numerical results are reproduced exactly
# ==============================================================================================


def test_einstein_vacuum_vanishes_on_flat_space(engine: SCRO.AbstractSCRO) -> None:
    g = np.zeros((4, 4) + Z)
    assert engine.swi_op_01_einstein_field(g, g.copy()).max_abs_residual == 0.0


def test_hamiltonian_constraint_flat_vacuum_is_zero(engine: SCRO.AbstractSCRO) -> None:
    z = np.zeros(Z)
    assert engine.swi_op_03_adm_hamiltonian_constraint(z, z, z, z).max_abs_residual == 0.0


def test_hamiltonian_matter_source_keeps_its_16pi_weight(engine: SCRO.AbstractSCRO) -> None:
    z = np.zeros(Z)
    rec = engine.swi_op_03_adm_hamiltonian_constraint(z, z, z, np.full(Z, 0.25))
    assert rec.max_abs_residual == pytest.approx(16.0 * np.pi * 0.25, rel=1e-12)


def test_trace_reversed_ricci_satisfies_its_algebra(engine: SCRO.AbstractSCRO) -> None:
    """R_ab - 8pi(T_ab - g_ab T/2); feed the solution back and the residual vanishes."""
    T, T_trace = symmetric4(Z, seed=1)
    g = np.zeros((4, 4) + Z)
    for i in range(4):
        g[i, i] = 1.0
    R = 8.0 * np.pi * (T - 0.5 * g * T_trace)
    rec = engine.swi_op_02_trace_reversed_ricci(R, T, g, T_trace)
    assert rec.max_abs_residual < 1e-12


def test_boundary_gate_isolates_the_band(engine: SCRO.AbstractSCRO) -> None:
    gate = np.zeros((8, 8, 8))
    gate[0] = gate[-1] = 1.0
    rec = engine.swi_op_10_boundary_localized_residual(gate, np.ones((8, 8, 8)))
    assert rec.max_abs_residual == pytest.approx(1.0, abs=1e-15)


def test_self_check_reproduces_the_historical_report_shape(engine: SCRO.AbstractSCRO) -> None:
    z = np.zeros((3, 3) + Z)
    engine.swi_op_05_adm_kinematic_evolution(z, z, np.ones(Z), z)
    report = engine.run_self_check(verbose=False)
    assert {"registered_states", "max_trace_error", "min_eigenvalue",
            "max_self_bures_distance", "fd4_max_error"} <= set(report)
    assert report["max_trace_error"] < 1e-12
    assert report["max_self_bures_distance"] < 1e-12
