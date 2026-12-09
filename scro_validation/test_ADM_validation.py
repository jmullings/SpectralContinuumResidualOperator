"""scro_validation/test_ADM_validation.py

Certifies the OP_19 unified multi-sector residual entry point (ADM_31, MAXWELL,
SPIN2, Z4) through ``scro_harness.SCROHarness`` and validates the underlying
sector physics against independent continuum references.

Four contract surfaces are pinned:

  1. Guard rails        -- the N=8 coarse-stencil rule, coordinate/boundary
                           vocabulary, and honest failure for unimplemented modes.
  2. ADM physics        -- H and M are genuine OP_03/OP_04 residuals on both flat
                           and non-diagonal curved metrics, with independent 16*pi
                           and 8*pi matter couplings preserved.
  3. Encapsulation      -- no arrays or registry state escape in the record.
  4. Sector physics &   -- schema invariants across all 4 sectors, plus real
     residual schema       sector-native physics tests for MAXWELL (E, B, J, rho_e),
                           SPIN2 (h_ij, box_h_ij, T_ij), and Z4 (Z_mu, dt_Z_i,
                           Theta, H, M_i) — never validating non-ADM sectors by
                           perturbing ADM extrinsic curvature K_ij.
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, cast

import numpy as np
import pytest

import scro_harness as SCRO
from scro_harness import SCROHarness

from . import assert_gate_schema, jsonable
from .conftest import _session_harness_for

N = 16
DX = 2.0 * math.pi / N

SECTORS: Tuple[str, ...] = ("ADM_31", "MAXWELL", "SPIN2", "Z4")

FloatArray = np.ndarray


def _load_op19_v3() -> Any:
    """Import the verified OP_19 v3 oracle for sector-native physics tests."""
    here = Path(__file__).resolve().parent
    candidates = (
        here,
        here.parent.parent / "ANALYSIS" / "scro_validation",
    )
    for d in candidates:
        if d.is_dir() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    try:
        return importlib.import_module("poc_op19_unified_system_v3")
    except ImportError:
        return None


@pytest.fixture(scope="module")
def engine(pytestconfig: pytest.Config) -> Generator[SCROHarness, None, None]:
    """One harness for the module; OP_19 resolves its own native scheme.

    The ledger is folded back into the session harness on teardown.
    """
    h = SCROHarness(transport=pytestconfig.getoption("--scro-transport"))
    try:
        yield h
    finally:
        if h.ledger.entries:
            session = _session_harness_for(pytestconfig)
            for entry in h.ledger.entries:
                session.ledger.record(entry)
        h.close()


def _flat_adm(n: int = N) -> Tuple[FloatArray, FloatArray]:
    gamma = np.zeros((3, 3, n, n, n), dtype=np.float64)
    for i in range(3):
        gamma[i, i] = 1.0
    return gamma, np.zeros_like(gamma)


def _cyl_adm(nr: int = 8, nphi: int = 10, nz: int = 12) -> Tuple[FloatArray, FloatArray]:
    gamma = np.zeros((3, 3, nr, nphi, nz), dtype=np.float64)
    for i in range(3):
        gamma[i, i] = 1.0
    return gamma, np.zeros_like(gamma)


def _curved_periodic_adm(n: int = N) -> Tuple[FloatArray, FloatArray, FloatArray, FloatArray, float]:
    """Smooth non-diagonal curved metric + asymmetric mixed K^j_i on [0, 2*pi)^3."""
    h = 2.0 * math.pi / n
    xs = (np.arange(n) + 0.5) * h
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")

    gamma = np.zeros((3, 3, n, n, n), dtype=np.float64)
    gamma[0, 0] = 1.0 + 0.10 * np.sin(X) * np.cos(Y)
    gamma[1, 1] = 1.0 + 0.08 * np.cos(Y + Z)
    gamma[2, 2] = 1.0 + 0.06 * np.sin(Z + X)
    gamma[0, 1] = gamma[1, 0] = 0.03 * np.sin(Y + Z)
    gamma[0, 2] = gamma[2, 0] = 0.02 * np.cos(X - Z)
    gamma[1, 2] = gamma[2, 1] = 0.02 * np.sin(X + Y)

    K = np.zeros((3, 3, n, n, n), dtype=np.float64)
    K[0, 0] = 0.05 * np.cos(X + Y)
    K[1, 1] = -0.03 * np.sin(Y - Z)
    K[2, 2] = 0.04 * np.cos(Z)
    K[0, 1] = K[1, 0] = 0.02 * np.sin(X)
    K[1, 2] = K[2, 1] = 0.015 * np.cos(Y)

    rho = 0.02 * np.sin(X) * np.sin(Y)
    j_i = np.stack([0.01 * np.cos(X), -0.01 * np.sin(Y), 0.005 * np.cos(Z)], axis=0)
    return gamma, K, rho, j_i, h


def _vector(nr: int, nphi: int, nz: int) -> FloatArray:
    return np.zeros((3, nr, nphi, nz), dtype=np.float64)


def _op19(engine: SCROHarness, sector: str, **kwargs: Any) -> SCRO.Op19Result:
    """Run one OP_19 sector through the harness front door."""
    result = engine.op("swi_op_19_unified_system", sectors=sector, **kwargs)
    assert isinstance(result, SCRO.Op19Result)
    return result


def _sectors(engine: SCROHarness, sectors: Any, **kwargs: Any) -> List[SCRO.Op19Result]:
    result = engine.op("swi_op_19_unified_system", sectors=sectors, **kwargs)
    assert isinstance(result, list)
    return result


# ==================================================================================================
# 1. Guard rails
# ==================================================================================================


def test_op19_is_registered() -> None:
    spec = SCRO.lookup("OP_19")
    assert spec is not None, "OP_19 is not registered in the operator table"
    assert spec.method == "swi_op_19_unified_system"
    assert set(spec.args) == set(SCRO.OP19_ARG_KEYS)


def test_op19_adm_vacuum_flat_space_passes(engine: SCROHarness) -> None:
    gamma, K = _flat_adm()
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=DX)

    assert rec.operator_id == "OP_19_ADM_31"
    assert rec.status == "PASS"
    assert rec.residuals["hamiltonian_max_abs"] == pytest.approx(0.0, abs=1e-12)
    assert rec.residuals["momentum_max_abs"] == pytest.approx(0.0, abs=1e-12)
    assert rec.metadata["hso_dim"] == 4
    assert rec.metadata["lift_components"] == 4


@pytest.mark.parametrize("n", [8, 16, 32, 64])
def test_coarse_guard_uses_fd4_across_run43_hierarchy(engine: SCROHarness, n: int) -> None:
    """Every Run 43 resolution must evaluate on FD4; FD6 is forbidden below 12 points."""
    gamma, K = _flat_adm(n)
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=1.0 / n)

    assert rec.status == "PASS"
    assert rec.metadata["scheme"] == "FD4"


def test_fd6_on_n8_raises_abierror_before_any_stencil_work(engine: SCROHarness) -> None:
    """The N=8 rule: FD6 must be rejected up front, not discovered mid-stencil."""
    gamma, K = _flat_adm(8)
    with pytest.raises(SCRO.AbiError):
        _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, scheme="FD6", dx=0.125)


def test_fd6_is_allowed_at_and_above_the_cutoff(engine: SCROHarness) -> None:
    gamma, K = _flat_adm(16)
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, scheme="FD6", dx=1.0 / 16)
    assert rec.metadata["scheme"] == "FD6"


def test_op19_requires_complete_rank_primary(engine: SCROHarness) -> None:
    """A rank-deficient primary must be rejected rather than silently mis-indexed."""
    with pytest.raises((ValueError, SCRO.AbiError)):
        _op19(engine, "ADM_31", gamma_ij=np.zeros((N, N, N)), dx=DX)


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("cylindrical_rz", "cylindrical_rz"),
        ("cylindrical-rz", "cylindrical_rz"),
        ("cylindrical", "cylindrical_rz"),
        ("cartesian", "cartesian"),
    ],
)
def test_coord_mode_aliases_normalize(engine: SCROHarness, alias: str, canonical: str) -> None:
    """Every spelling must resolve to one canonical name *in the record*."""
    gamma, K = _flat_adm(8)
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, coord_mode=alias, dx=0.125)
    assert rec.metadata["coord_mode"] == canonical


def test_unimplemented_boundary_mode_is_rejected_not_silently_downgraded(
    engine: SCROHarness,
) -> None:
    """``sbp_sat`` is an accepted alias with no implementation; it must raise."""
    gamma, K = _flat_adm(8)
    with pytest.raises(NotImplementedError, match="SBP-SAT is not implemented"):
        _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, boundary="sbp_sat", dx=0.125)


def test_unknown_coord_mode_raises(engine: SCROHarness) -> None:
    gamma, K = _flat_adm(8)
    with pytest.raises(ValueError):
        _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, coord_mode="bogus", dx=0.125)


def test_unknown_sector_raises(engine: SCROHarness) -> None:
    gamma, K = _flat_adm(8)
    with pytest.raises(ValueError):
        _op19(engine, "NOT_A_SECTOR", gamma_ij=gamma, K_ij=K, dx=0.125)


# ==================================================================================================
# 2. ADM physics -- the residuals must be real constraint content (flat & curved)
# ==================================================================================================


def test_adm_matter_weights_are_independent(engine: SCROHarness) -> None:
    """H uses 16*pi and M_i uses 8*pi; the facade must not collapse them to one weight."""
    n = 8
    gamma, K = _flat_adm(n)
    rho = np.full((n, n, n), 0.01, dtype=np.float64)
    j_i = _vector(n, n, n)
    j_i[0] = 0.01

    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, rho=rho, j_i=j_i, dx=0.1)
    res = rec.residuals
    ratio = res["hamiltonian_max_abs"] / res["momentum_max_abs"]
    assert math.isclose(ratio, 2.0, rel_tol=1e-12), (
        f"ADM matter weights collapsed: H/M = {ratio}, expected 2.0 (16*pi / 8*pi)"
    )


def test_adm_hamiltonian_matches_operator_op03(engine: SCROHarness) -> None:
    """OP_19's H slot must equal a direct OP_03 evaluation on the same fields."""
    n = 12
    rng = np.random.default_rng(7)
    gamma, K = _flat_adm(n)
    for i in range(3):
        gamma[i, i] = 1.0 + 0.2 * rng.random((n, n, n))
    rho = 0.02 * rng.random((n, n, n))

    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, rho=rho, dx=0.1)
    direct = SCRO.evaluate_hamiltonian_from_fields(
        engine.active(), gamma, K, rho_adm=rho, dx=0.1
    )
    assert rec.residuals["hamiltonian_max_abs"] == pytest.approx(
        abs(float(direct.max_abs_residual)), rel=0, abs=0
    )


def test_adm_momentum_matches_operator_op04(engine: SCROHarness) -> None:
    """OP_19's M slot must equal a direct OP_04 evaluation on the same fields."""
    n = 12
    rng = np.random.default_rng(11)
    gamma, K = _flat_adm(n)
    for i in range(3):
        K[i, i] = 0.05 * rng.random((n, n, n))
    j_i = 0.01 * rng.standard_normal((3, n, n, n))

    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, j_i=j_i, dx=0.1)
    direct = SCRO.evaluate_momentum_from_fields(
        engine.active(), gamma, K, j_adm=j_i, dx=0.1
    )
    assert rec.residuals["momentum_max_abs"] == pytest.approx(
        abs(float(direct.max_abs_residual)), rel=0, abs=0
    )


def test_adm_curved_nondiagonal_metric_matches_independent_reference(engine: SCROHarness) -> None:
    """Verify ADM_31 on a curved non-diagonal metric with asymmetric K^j_i != K^i_j.

    Guards against flat-space degeneracy (Gamma = 0, K^j_i == K^i_j) masking
    Ricci or momentum-divergence index errors.
    """
    gamma, K, rho, j_i, h = _curved_periodic_adm(N)
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, rho=rho, j_i=j_i, dx=h)

    # Independent periodic FD4 NumPy reference
    def _fd4(f: FloatArray, axis: int) -> FloatArray:
        return (
            -np.roll(f, -2, axis=axis)
            + 8.0 * np.roll(f, -1, axis=axis)
            - 8.0 * np.roll(f, 1, axis=axis)
            + np.roll(f, 2, axis=axis)
        ) / (12.0 * h)

    ginv = np.moveaxis(np.linalg.inv(np.moveaxis(gamma, (0, 1), (-2, -1))), (-2, -1), (0, 1))
    k_up = np.einsum("jk...,ki...->ji...", ginv, K)  # K^j_i
    asym_k = float(np.max(np.abs(k_up - np.swapaxes(k_up, 0, 1))))
    assert asym_k > 1e-4, "Precondition failed: mixed tensor K^j_i must be asymmetric"

    dg = np.stack([_fd4(gamma, a + 2) for a in range(3)], axis=0)
    d1 = np.moveaxis(dg, (0, 1, 2), (-3, -2, -1)).reshape(-1, 3, 3, 3)
    gi_f = np.moveaxis(ginv, (0, 1), (-2, -1)).reshape(-1, 3, 3)
    gl = 0.5 * (np.einsum("nbdc->ndbc", d1) + np.einsum("ncdb->ndbc", d1) - d1)
    gam_f = np.einsum("nad,ndbc->nabc", gi_f, gl)
    gam = np.moveaxis(gam_f.reshape((N, N, N, 3, 3, 3)), (-3, -2, -1), (0, 1, 2))
    dgam = np.stack([_fd4(gam, e + 3) for e in range(3)], axis=0)
    dgam_f = np.moveaxis(dgam, (0, 1, 2, 3), (-4, -3, -2, -1)).reshape(-1, 3, 3, 3, 3)
    ric_f = (
        np.einsum("nccab->nab", dgam_f)
        - np.einsum("nbcac->nab", dgam_f)
        + np.einsum("nccd,ndab->nab", gam_f, gam_f)
        - np.einsum("ncbd,ndac->nab", gam_f, gam_f)
    )
    ric = np.moveaxis(ric_f.reshape((N, N, N, 3, 3)), (-2, -1), (0, 1))
    r3 = np.einsum("ab...,ab...->...", ginv, ric)
    k_tr = np.einsum("ii...->...", k_up)
    k_sq = np.einsum("ij...,ji...->...", k_up, k_up)
    H_ref = r3 + k_tr ** 2 - k_sq - 16.0 * math.pi * rho

    div_k = sum(_fd4(k_up[j], j + 1) for j in range(3))
    div_k = div_k + np.einsum("jjm...,mi...->i...", gam, k_up) - np.einsum("mji...,jm...->i...", gam, k_up)
    dk_tr = np.stack([_fd4(k_tr, i) for i in range(3)], axis=0)
    M_ref = div_k - dk_tr - 8.0 * math.pi * j_i

    assert rec.residuals["hamiltonian_max_abs"] == pytest.approx(
        float(np.max(np.abs(H_ref))), rel=1e-11
    )
    assert rec.residuals["momentum_max_abs"] == pytest.approx(
        float(np.max(np.abs(M_ref))), rel=1e-11
    )


def test_adm_vacuum_constraints_vanish_on_flat_space(engine: SCROHarness) -> None:
    """Flat space with K=0 is a genuine vacuum solution of both constraints."""
    gamma, K = _flat_adm(8)
    res = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=0.125).residuals
    assert res["hamiltonian_max_abs"] == pytest.approx(0.0, abs=1e-12)
    assert res["momentum_max_abs"] == pytest.approx(0.0, abs=1e-12)


def test_adm_constraints_detect_a_non_solution(engine: SCROHarness) -> None:
    """A non-trivial conformal metric must produce a non-zero Hamiltonian residual."""
    n = 12
    rng = np.random.default_rng(3)
    gamma, K = _flat_adm(n)
    for i in range(3):
        gamma[i, i] = 1.0 + 0.3 * rng.random((n, n, n))

    res = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=0.1).residuals
    assert res["hamiltonian_max_abs"] > 1e-6
    assert res["combined_max_abs"] >= res["hamiltonian_max_abs"]


def test_adm_cylindrical_nonperiodic_payload_preserves_rectangular_metadata(
    engine: SCROHarness,
) -> None:
    """Non-cubic cylindrical (r, phi, z) metadata and shape checks on a flat slice.

    Uses a flat metric (where cylindrical Christoffel terms vanish identically) so this
    does not assert ``PASS`` on curved cylindrical geometry, which remains a documented
    KNOWN GAP (G8) until cylindrical coordinate Christoffels are implemented.
    """
    nr, nphi, nz = 8, 10, 12
    gamma, K = _cyl_adm(nr, nphi, nz)

    rec = _op19(
        engine, "ADM_31",
        gamma_ij=gamma, K_ij=K, dx=0.1,
        boundary="one_sided", coord_mode="cylindrical_rz",
    )
    assert rec.metadata["coord_mode"] == "cylindrical_rz"
    assert rec.metadata["boundary"] == "one_sided"
    assert rec.residuals["hamiltonian_max_abs"] == pytest.approx(0.0, abs=1e-12)
    assert rec.status == "PASS"


# ==================================================================================================
# 3. Encapsulation -- the record is a boundary, not a window
# ==================================================================================================


@pytest.mark.parametrize("forbidden", ["rho", "matrix", "density", "_hso_registry", "eigenvalues", "state"])
def test_op19_encapsulation_boundary(engine: SCROHarness, forbidden: str) -> None:
    gamma, K = _flat_adm(8)
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=0.125)
    assert not hasattr(rec, forbidden), f"OP_19 leaked {forbidden} into the public record!"


def test_op19_metadata_holds_no_arrays(engine: SCROHarness) -> None:
    """The metadata channel must stay scalar-only so it round-trips through JSON."""
    gamma, K = _flat_adm(8)
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=0.125)

    for key, value in rec.metadata.items():
        assert not isinstance(value, np.ndarray), f"OP_19 leaked array metadata under {key!r}"

    assert all(isinstance(v, float) for v in rec.metadata["residuals"].values())
    assert all(isinstance(v, float) for v in rec.metadata["intermediate_max_abs"].values())


def test_op19_record_serialises_to_rfc8259_json(engine: SCROHarness) -> None:
    """The record must scrub clean: no NaN/Inf survives into the JSON payload."""
    import json

    gamma, K = _flat_adm(8)
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=0.125)
    payload = jsonable(rec.as_dict())
    text = json.dumps(payload, allow_nan=False)
    assert json.loads(text) == payload


def test_op19_result_as_dict_is_a_gate_record(engine: SCROHarness) -> None:
    """``as_dict`` feeds the 5-key gate schema, so it must satisfy it verbatim."""
    gamma, K = _flat_adm(8)
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=0.125)
    assert_gate_schema(
        {
            "status": rec.status,
            "detail": f"OP_19 {rec.sector}",
            "metrics": rec.residuals,
            "thresholds": {},
            "evidence": rec.metadata,
        },
        "G_OP19_ADM_31",
    )


# ==================================================================================================
# 4. Residual schema & real sector-native physics (MAXWELL, SPIN2, Z4)
# ==================================================================================================

RESIDUAL_KEYS: Dict[str, Tuple[str, ...]] = {
    "ADM_31": (
        "hamiltonian_max_abs",
        "momentum_max_abs",
        "momentum_invariant_max_abs",
        "combined_max_abs",
    ),
    "SPIN2": (
        "wave_max_abs",
        "trace_penalty_max_abs",
        "divergence_penalty_max_abs",
        "combined_max_abs",
    ),
    "MAXWELL": (
        "ampere_maxwell_max_abs",
        "faraday_max_abs",
        "gauss_B_max_abs",
        "gauss_E_max_abs",
        "charge_max_abs",
        "dt_gauss_e_max_abs",
        "combined_max_abs",
    ),
    "Z4": ("theta_max_abs", "z_i_max_abs", "combined_max_abs"),
}


def test_residual_key_table_matches_the_harness() -> None:
    """The suite's schema table and the harness's must not drift apart."""
    assert dict(SCRO.OP19_RESIDUAL_KEYS) == RESIDUAL_KEYS


def _all_sector_records(engine: SCROHarness) -> Dict[str, SCRO.Op19Result]:
    nr, nphi, nz = 8, 10, 12
    gamma, K = _cyl_adm(nr, nphi, nz)
    return {
        rec.sector: rec
        for rec in _sectors(engine, list(SECTORS), gamma_ij=gamma, K_ij=K, dx=0.1)
    }


def test_every_sector_emits_its_documented_residual_keys(engine: SCROHarness) -> None:
    """Each sector must emit exactly the documented residual keys and no others."""
    records = _all_sector_records(engine)
    assert set(records) == set(SECTORS)

    for sector, record in records.items():
        emitted = set(record.residuals)
        expected = set(RESIDUAL_KEYS[sector])
        assert emitted == expected, (
            f"{sector} residual schema drifted: "
            f"missing={sorted(expected - emitted)}, "
            f"unexpected={sorted(emitted - expected)}"
        )


@pytest.mark.parametrize("sector", SECTORS)
def test_every_sector_mints_a_distinct_latent_token(
    engine: SCROHarness, sector: str,
) -> None:
    """Sector lifts must not collide onto one latent token."""
    records = _all_sector_records(engine)
    tokens = [rec.metadata["token"] for rec in records.values()]
    assert len(set(tokens)) == len(SECTORS)
    assert records[sector].metadata["token"].startswith(f"HSO_OP19_{sector}")


def test_each_sector_routes_through_its_own_native_operator(engine: SCROHarness) -> None:
    """Non-ADM sectors must not be aliased onto the ADM Hamiltonian operator."""
    records = _all_sector_records(engine)
    for sector, record in records.items():
        assert record.metadata["native_operator"] != "HSO_ADM_COUPLED" or sector == "ADM_31", (
            f"{sector} is aliased onto the ADM operator: {record.metadata['native_operator']}"
        )
    assert len({rec.metadata["native_operator"] for rec in records.values()}) == len(SECTORS)


def test_lift_ranks_match_sector_contract(engine: SCROHarness) -> None:
    """Each sector's isometric lift has the documented component count."""
    expected = {
        "ADM_31": 4,   # H(1) + M_i(3)
        "SPIN2": 8,    # wave Mandel(6) + trace(1) + divergence(1)
        "MAXWELL": 8,  # R_E(3) + R_B(3) + C_B(1) + C_E(1)
        "Z4": 4,       # R_Theta(1) + R_Zi(3)
    }
    records = _all_sector_records(engine)
    for sector, count in expected.items():
        assert records[sector].metadata["lift_components"] == count
        assert records[sector].metadata["hso_dim"] == count
    assert dict(SCRO.OP19_SECTOR_LIFT) == expected


@pytest.mark.parametrize("sector", SECTORS)
def test_each_sector_is_individually_addressable(engine: SCROHarness, sector: str) -> None:
    """A single sector name must yield a bare record; a list must yield a list."""
    gamma, K = _flat_adm(8)
    single = _op19(engine, sector, gamma_ij=gamma, K_ij=K, dx=0.125)
    batched = _sectors(engine, [sector], gamma_ij=gamma, K_ij=K, dx=0.125)

    assert single.operator_id == f"OP_19_{sector}"
    assert [r.operator_id for r in batched] == [single.operator_id]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "SCROHarness OP_19 facade currently accepts only ADM tensors (gamma_ij, K_ij) "
        "rather than sector-native fields (E/B for MAXWELL, h_ij/box_h_ij for SPIN2, "
        "Z_mu/dt_Z_i for Z4). Until SCRO.OP19_ARG_KEYS accepts sector-native fields, "
        "non-ADM sector physics must be verified directly on the OP_19 v3 oracle below."
    ),
)
def test_op19_harness_accepts_sector_native_field_contracts() -> None:
    """Tracks whether SCROHarness OP_19 exposes sector-native physical arguments."""
    required_native_keys = {"E", "B", "h_ij", "box_h_ij", "Z_mu", "dt_Z_i"}
    missing = required_native_keys - set(SCRO.OP19_ARG_KEYS)
    assert not missing, f"SCRO.OP19_ARG_KEYS missing sector-native fields: {sorted(missing)}"


def test_op19_maxwell_sector_equations_and_fourth_order_convergence() -> None:
    """Real MAXWELL physics on (E, B, dt_E, dt_B, J, rho_e) via OP_19 v3."""
    mod = _load_op19_v3()
    if mod is None:
        pytest.skip("poc_op19_unified_system_v3 not importable")

    ampere_errs: List[float] = []
    faraday_errs: List[float] = []
    eps0, mu0 = 2.0, 0.5  # eps0 * mu0 = 1.0

    for n in (16, 32, 64):
        h = 2.0 * math.pi / n
        xs = (np.arange(n) + 0.5) * h
        _, _, Z = np.meshgrid(xs, xs, xs, indexing="ij")

        # E_x = sin(z), B_y = cos(z), J_x = 0.2 sin(z), rho_e = 0.1 cos(z)
        # (curl B)_x = -d_z B_y = +sin(z) ; (curl E)_y = +d_z E_x = +cos(z)
        E = np.zeros((3, n, n, n), dtype=np.float64)
        B = np.zeros((3, n, n, n), dtype=np.float64)
        E[0] = np.sin(Z)
        B[1] = np.cos(Z)

        J = np.zeros_like(E)
        J[0] = 0.2 * np.sin(Z)
        rho_e = 0.1 * np.cos(Z)

        # Choose dt_E, dt_B so R_E = 0 and R_B = 0 in the continuum
        dt_E = np.zeros_like(E)
        dt_E[0] = np.sin(Z) / (eps0 * mu0) - J[0] / eps0
        dt_B = np.zeros_like(B)
        dt_B[1] = -np.cos(Z)

        rec = mod.swi_op_19_unified_system(
            None,
            "maxwell",
            E,
            B,
            dx=h,
            sources={"dt_E": dt_E, "dt_B": dt_B, "J": J, "rho_e": rho_e},
            parameters={"eps0": eps0, "mu0": mu0},
        )
        res = rec["residuals"]
        ampere_errs.append(float(res["ampere_maxwell_max_abs"]))
        faraday_errs.append(float(res["faraday_max_abs"]))
        assert res["gauss_B_max_abs"] < 1e-12
        # div E = 0 -> C_E = -rho_e / eps0 -> max = 0.1 / 2.0 = 0.05
        assert res["gauss_E_max_abs"] == pytest.approx(0.05, rel=1e-12)

    rates_e = [math.log(a / b) / math.log(2.0) for a, b in zip(ampere_errs, ampere_errs[1:])]
    rates_b = [math.log(a / b) / math.log(2.0) for a, b in zip(faraday_errs, faraday_errs[1:])]
    assert all(3.5 <= r <= 4.5 for r in rates_e), f"Ampere-Maxwell rates {rates_e}"
    assert all(3.5 <= r <= 4.5 for r in rates_b), f"Faraday rates {rates_b}"


def test_op19_spin2_sector_wave_and_tt_penalties() -> None:
    """Real SPIN2 physics on (h_ij, box_h_ij, T_ij) via OP_19 v3."""
    mod = _load_op19_v3()
    if mod is None:
        pytest.skip("poc_op19_unified_system_v3 not importable")

    n = 16
    h = 2.0 * math.pi / n
    xs = (np.arange(n) + 0.5) * h
    _, _, Z = np.meshgrid(xs, xs, xs, indexing="ij")

    # Transverse-traceless perturbation
    h_tt = np.zeros((3, 3, n, n, n), dtype=np.float64)
    h_tt[0, 0] = 0.01 * np.cos(Z)
    h_tt[1, 1] = -0.01 * np.cos(Z)
    box_h = 0.2 * h_tt
    T_ij = box_h / (8.0 * math.pi)

    satisfied = mod.swi_op_19_unified_system(
        None, "spin2", h_tt, box_h, dx=h, sources={"T_ij": T_ij}
    )
    assert satisfied["residuals"]["wave_max_abs"] < 1e-14
    assert satisfied["residuals"]["trace_penalty_max_abs"] < 1e-14
    assert satisfied["residuals"]["divergence_penalty_max_abs"] < 1e-14

    # Perturb trace (h_22 = 0.05) and divergence (h_02 = 0.01 sin(z)) and remove source
    h_bad = h_tt.copy()
    h_bad[2, 2] = 0.05
    h_bad[0, 2] = h_bad[2, 0] = 0.01 * np.sin(Z)
    violated = mod.swi_op_19_unified_system(None, "spin2", h_bad, box_h, dx=h)
    assert violated["residuals"]["wave_max_abs"] == pytest.approx(0.002, rel=1e-12)
    assert violated["residuals"]["trace_penalty_max_abs"] == pytest.approx(0.05, rel=1e-12)
    assert violated["residuals"]["divergence_penalty_max_abs"] > 5e-3


def test_op19_z4_sector_damping_and_constraint_coupling() -> None:
    """Real Z4 physics on (Z_mu, dt_Z_i, dt_Theta, H, M_i) via OP_19 v3."""
    mod = _load_op19_v3()
    if mod is None:
        pytest.skip("poc_op19_unified_system_v3 not importable")

    n = 12
    shape = (n, n, n)
    h = 2.0 * math.pi / n

    Z_mu = np.zeros((4,) + shape, dtype=np.float64)
    Z_mu[0], Z_mu[1], Z_mu[2], Z_mu[3] = 0.2, 0.3, -0.1, 0.4
    dt_Z = np.zeros((3,) + shape, dtype=np.float64)
    dt_Z[0], dt_Z[1], dt_Z[2] = 0.1, 0.0, -0.2
    dt_Theta = np.full(shape, 0.05, dtype=np.float64)
    H = np.full(shape, 0.4, dtype=np.float64)
    M_i = np.zeros((3,) + shape, dtype=np.float64)
    M_i[0], M_i[1], M_i[2] = -0.2, 0.1, 0.3

    rec = mod.swi_op_19_unified_system(
        None,
        "z4",
        Z_mu,
        dt_Z,
        dx=h,
        sources={"dt_Theta": dt_Theta, "H": H, "M_i": M_i},
        parameters={"kappa1": 0.5, "kappa2": 0.2, "alpha": 0.8},
    )
    # R_Theta = 0.05 + 0.5*0.8*0.4 + 0.5*(1+0.2)*0.2 = 0.33
    # R_Z = [0.1 + 0.8*(-0.2) + 0.5*0.3, 0.0 + 0.8*0.1 + 0.5*(-0.1), -0.2 + 0.8*0.3 + 0.5*0.4]
    #     = [0.09, 0.03, 0.24]
    assert rec["residuals"]["theta_max_abs"] == pytest.approx(0.33, rel=1e-12)
    assert rec["residuals"]["z_i_max_abs"] == pytest.approx(0.24, rel=1e-12)
    assert rec["diagnostics"]["dt_Z_i_source"] == "secondary"

    # Double-supply of dt_Z_i (secondary + sources) must be rejected
    with pytest.raises(mod.AbiError):
        mod.swi_op_19_unified_system(
            None, "z4", Z_mu, dt_Z, dx=h, sources={"dt_Z_i": dt_Z}
        )


# ==================================================================================================
# 5. Native ADM differential-geometry validators
# ==================================================================================================

LAPSE_N = 8
LAPSE_DX = 0.1


def _grid(n: int = LAPSE_N, dx: float = LAPSE_DX) -> Tuple[FloatArray, FloatArray, FloatArray]:
    x = np.arange(n) * dx
    return cast(Tuple[FloatArray, FloatArray, FloatArray], np.meshgrid(x, x, x, indexing="ij"))


def _flat_metric_at(
    n: int = LAPSE_N, dx: float = LAPSE_DX
) -> Tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    X, Y, Z = _grid(n, dx)
    g = np.zeros((3, 3, n, n, n))
    for i in range(3):
        g[i, i] = 1.0
    return X, Y, Z, g


def test_christoffel_symbols_vanish_on_flat_space(engine: SCROHarness) -> None:
    """A flat metric has no affine connection -- the stencil must not invent one."""
    _, _, _, g = _flat_metric_at()
    christ = engine.active().christoffel_symbols(g, LAPSE_DX)
    assert christ.shape == (3, 3, 3, LAPSE_N, LAPSE_N, LAPSE_N)
    assert float(np.max(np.abs(christ))) == 0.0


def test_christoffel_symbols_are_symmetric_in_the_lower_pair(engine: SCROHarness) -> None:
    r"""``Gamma^a_{bc} = Gamma^a_{cb}`` is exact for any torsion-free connection."""
    X, _, _ = _grid()
    psi = 1.0 + 0.1 * np.sin(X)
    g = np.zeros((3, 3, LAPSE_N, LAPSE_N, LAPSE_N))
    for i in range(3):
        g[i, i] = psi ** 4
    christ = engine.active().christoffel_symbols(g, LAPSE_DX)
    assert np.allclose(christ, np.swapaxes(christ, 1, 2), atol=1e-14)


def test_ricci_tensor_vanishes_on_flat_space(engine: SCROHarness) -> None:
    _, _, _, g = _flat_metric_at()
    ricci = engine.active().ricci_tensor(g, LAPSE_DX)
    assert ricci.shape == (3, 3, LAPSE_N, LAPSE_N, LAPSE_N)
    assert float(np.max(np.abs(ricci))) < 1e-13


def test_covariant_divergence_contracts_the_upper_index(engine: SCROHarness) -> None:
    """``D_j T^j{}_i`` leaves ``i`` free: the result must be a vector, not a 2-tensor."""
    X, Y, _, g = _flat_metric_at()
    T = np.zeros((3, 3, LAPSE_N, LAPSE_N, LAPSE_N))
    T[0, 0] = X
    T[1, 1] = 3.0 * Y
    div = engine.active().covariant_divergence_mixed(T, g, LAPSE_DX)
    assert div.shape == (3, LAPSE_N, LAPSE_N, LAPSE_N)
    core = (slice(2, -2),) * 3
    assert np.allclose(div[0][2:-2], 1.0, atol=1e-10)
    assert np.allclose(div[1][:, 2:-2], 3.0, atol=1e-10)
    assert np.allclose(div[1][core], 3.0, atol=1e-10)
    assert np.allclose(div[2], 0.0, atol=1e-13)


def test_covariant_divergence_of_a_constant_tensor_is_zero(engine: SCROHarness) -> None:
    _, _, _, g = _flat_metric_at()
    T = np.zeros((3, 3, LAPSE_N, LAPSE_N, LAPSE_N))
    T[0, 0], T[1, 1], T[2, 2] = 1.0, 2.0, -3.0
    div = engine.active().covariant_divergence_mixed(T, g, LAPSE_DX)
    assert float(np.max(np.abs(div))) < 1e-14


def test_lapse_hessian_vanishes_for_constant_lapse(engine: SCROHarness) -> None:
    """``D_i D_j alpha = 0`` for constant ``alpha``; a nonzero value is spurious curvature."""
    _, _, _, g = _flat_metric_at()
    alpha = np.ones((LAPSE_N, LAPSE_N, LAPSE_N))
    hess = engine.active().lapse_hessian(alpha, g, LAPSE_DX)
    assert float(np.max(np.abs(hess))) == 0.0


def test_lapse_hessian_is_symmetric(engine: SCROHarness) -> None:
    X, _, _, g = _flat_metric_at()
    alpha = 1.0 + 0.2 * np.sin(X)
    hess = engine.active().lapse_hessian(alpha, g, LAPSE_DX)
    assert np.allclose(hess, np.swapaxes(hess, 0, 1), atol=1e-12)


def test_adm_system_reports_all_three_closures(engine: SCROHarness) -> None:
    """The raw-field audit must surface H, M and the kinematic evolution together."""
    X, _, _, g = _flat_metric_at()
    K = np.zeros_like(g)
    K[0, 0] = 0.5
    alpha = 1.0 + 0.2 * np.sin(X)
    audit = SCRO.evaluate_adm_system_from_fields(engine.active(), g, K, alpha, dx=LAPSE_DX)
    assert set(audit) == {"hamiltonian", "momentum", "extrinsic_evolution"}
    for name, rec in audit.items():
        assert rec.operator_id.startswith("OP_"), name
        assert np.isfinite(float(rec.max_abs_residual)), name


def test_adm_system_hamiltonian_matches_its_own_slot(engine: SCROHarness) -> None:
    """The audit's H entry must be the same number the standalone Hamiltonian gives."""
    X, _, _, g = _flat_metric_at()
    K = np.zeros_like(g)
    K[0, 0] = 0.5
    alpha = np.ones((LAPSE_N, LAPSE_N, LAPSE_N))
    audit = SCRO.evaluate_adm_system_from_fields(engine.active(), g, K, alpha, dx=LAPSE_DX)
    standalone = SCRO.evaluate_hamiltonian_from_fields(engine.active(), g, K, dx=LAPSE_DX)
    assert audit["hamiltonian"].max_abs_residual == standalone.max_abs_residual


def test_op19_preserves_scheme_choice_across_native_operators(engine: SCROHarness) -> None:
    """Switching to FD6 must not change a flat-space vacuum residual away from zero."""
    gamma, K = _flat_adm()
    fd4 = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=DX,
                scheme="StandardGridSCRO")
    fd6 = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=DX,
                scheme="HighOrderFD6SCRO")
    for rec in (fd4, fd6):
        assert rec.status == "PASS"
        assert rec.residuals["hamiltonian_max_abs"] == pytest.approx(0.0, abs=1e-12)
    assert fd4.metadata["scheme"] == "FD4"
    assert fd6.metadata["scheme"] == "FD6"


def test_op19_residuals_are_never_non_finite(engine: SCROHarness) -> None:
    """A NaN reaching the certificate would silently pass naive comparisons."""
    gamma, K = _cyl_adm()
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=DX, rho=np.full((8, 10, 12), 0.01))
    assert rec.residuals, "expected a populated residual map"
    for key, value in rec.residuals.items():
        assert np.isfinite(value), f"{key} is not finite"


def test_op19_combined_residual_dominates_every_sector_slot(engine: SCROHarness) -> None:
    """``combined_max_abs`` is an aggregation, so it can never undershoot its parts."""
    gamma, _ = _flat_adm()
    perturbed = np.array(gamma, copy=True)
    x = np.arange(N) * DX
    perturbed[0, 0] += 0.1 * np.sin(np.meshgrid(x, x, x, indexing="ij")[0])
    K = np.zeros_like(gamma)
    rec = _op19(engine, "ADM_31", gamma_ij=perturbed, K_ij=K, dx=DX)
    parts = [v for k, v in rec.residuals.items() if k != "combined_max_abs"]
    assert parts, "expected sector slots alongside the aggregate"
    assert rec.residuals["combined_max_abs"] >= max(parts) - 1e-15


def test_op19_rejects_a_mismatched_curvature_payload(engine: SCROHarness) -> None:
    """``K_ij`` on a different grid is a caller error, not something to broadcast."""
    gamma, _ = _flat_adm()
    wrong = np.zeros((3, 3, 4, 4, 4))
    with pytest.raises(ValueError, match="does not match"):
        _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=wrong, dx=DX)


def test_op19_rejects_a_non_finite_metric(engine: SCROHarness) -> None:
    """A NaN metric must fail the completeness gate before any stencil runs."""
    gamma, K = _flat_adm()
    poisoned = np.array(gamma, copy=True)
    poisoned[1, 1, 2, 2, 2] = np.nan
    with pytest.raises(ValueError):
        _op19(engine, "ADM_31", gamma_ij=poisoned, K_ij=K, dx=DX)


def test_op19_guard_reads_the_payload_not_the_spacing(engine: SCROHarness) -> None:
    """Regression: inferring N from ``dx`` alone mis-sized every non-unit domain."""
    gamma = np.zeros((3, 3, 8, 8, 8))
    for i in range(3):
        gamma[i, i] = 1.0
    assert SCRO._op19_grid_points(gamma) == 8
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=np.zeros_like(gamma), dx=0.1)
    assert rec.status == "PASS"


def test_op19_fd6_cutoff_is_exact_at_the_boundary(engine: SCROHarness) -> None:
    """12 points is the first grid FD6 may touch; 11 must still be refused."""
    for n, expected in ((11, "reject"), (12, "accept")):
        gamma = np.zeros((3, 3, n, n, n))
        for i in range(3):
            gamma[i, i] = 1.0
        kwargs = dict(gamma_ij=gamma, K_ij=np.zeros_like(gamma), dx=1.0 / n,
                      scheme="HighOrderFD6SCRO")
        if expected == "reject":
            with pytest.raises(SCRO.AbiError):
                _op19(engine, "ADM_31", **kwargs)
        else:
            assert _op19(engine, "ADM_31", **kwargs).metadata["scheme"] == "FD6"