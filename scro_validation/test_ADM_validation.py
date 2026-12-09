"""scro_validation/test_ADM_validation.py

Certifies the OP_19 unified multi-sector residual entry point (ADM_31, MAXWELL,
SPIN2, Z4) through ``scro_harness.SCROHarness``, and validates the 3+1 ADM
constraint content that OP_19's ADM_31 sector reports.

OP_19 is a *facade*: it owns the guard rails and the vocabulary, but every
residual number comes from the native constraint operators it delegates to
(OP_03 Hamiltonian, OP_04 momentum, OP_14 coupled block union).  These tests pin
four contract surfaces:

  1. Guard rails        -- the N=8 coarse-stencil rule, coordinate/boundary
                           vocabulary, and honest failure for unimplemented modes.
  2. ADM physics        -- H and M are genuine OP_03/OP_04 residuals, with the
                           independent 16*pi / 8*pi matter couplings preserved.
  3. Encapsulation      -- no arrays or registry state escape in the record.
  4. Residual schema    -- each sector emits exactly its documented key set, so a
                           rename in the native layer fails here rather than in a
                           downstream Run 43 ingest.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Generator, List, Tuple, cast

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


@pytest.fixture(scope="module")
def engine(pytestconfig: pytest.Config) -> Generator[SCROHarness]:
    """One harness for the module; OP_19 resolves its own native scheme.

    The ledger is folded back into the session harness on teardown -- without that the self-test
    reports ``operators not exercised: OP_19`` even though this module exercises it throughout.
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

    # OP_14 reports the magnitude of the coupled block itself (the identity metric has
    # norm 1), so ``max_abs_residual`` is not the constraint violation here -- the H and
    # M slots are.  They must vanish for flat space, which is an exact vacuum solution.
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
    """Every spelling must resolve to one canonical name *in the record*.

    Reading it back distinguishes "the alias was understood" from "the alias was
    ignored and we silently got the default".
    """
    gamma, K = _flat_adm(8)
    rec = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, coord_mode=alias, dx=0.125)
    assert rec.metadata["coord_mode"] == canonical


def test_unimplemented_boundary_mode_is_rejected_not_silently_downgraded(
    engine: SCROHarness,
) -> None:
    """``sbp_sat`` is an accepted alias with no implementation; it must raise.

    Falling back to periodic here would report a confident residual for a boundary
    treatment that was never applied.
    """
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
# 2. ADM physics -- the residuals must be real constraint content
# ==================================================================================================


def test_adm_matter_weights_are_independent(engine: SCROHarness) -> None:
    """H uses 16*pi and M_i uses 8*pi; the facade must not collapse them to one weight.

    Equal-magnitude rho and j_0 make the Hamiltonian exactly twice the momentum
    residual.  A shared ``matter_coupling`` would flatten that ratio to 1.
    """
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
    # The field-level helpers take a raw operator image, not the harness front door.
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


def test_adm_vacuum_constraints_vanish_on_flat_space(engine: SCROHarness) -> None:
    """Flat space with K=0 is a genuine vacuum solution of both constraints."""
    gamma, K = _flat_adm(8)
    res = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=0.125).residuals
    assert res["hamiltonian_max_abs"] == pytest.approx(0.0, abs=1e-12)
    assert res["momentum_max_abs"] == pytest.approx(0.0, abs=1e-12)


def test_adm_constraints_detect_a_non_solution(engine: SCROHarness) -> None:
    """A non-trivial conformal metric must produce a non-zero Hamiltonian residual.

    Guards the opposite failure of the flat-space test: a slot that is hard-coded
    to zero would pass there but fail here.
    """
    n = 12
    rng = np.random.default_rng(3)
    gamma, K = _flat_adm(n)
    for i in range(3):
        gamma[i, i] = 1.0 + 0.3 * rng.random((n, n, n))

    res = _op19(engine, "ADM_31", gamma_ij=gamma, K_ij=K, dx=0.1).residuals
    assert res["hamiltonian_max_abs"] > 1e-6
    assert res["combined_max_abs"] >= res["hamiltonian_max_abs"]


def test_adm_cylindrical_nonperiodic_payload_survives_the_facade(
    engine: SCROHarness,
) -> None:
    """An external cylindrical (r, phi, z) payload must survive intact.

    A plasma column is non-periodic in r, so ``coord_mode`` and ``boundary`` have
    to travel with the fields.  A rectangular grid is used deliberately: the
    operator must not assume a cubic domain.
    """
    nr, nphi, nz = 8, 10, 12
    gamma, K = _cyl_adm(nr, nphi, nz)
    gamma[2, 2] = (1.0 + np.arange(nr) / nr)[:, None, None]

    rec = _op19(
        engine, "ADM_31",
        gamma_ij=gamma, K_ij=K, dx=0.1,
        boundary="one_sided", coord_mode="cylindrical_rz",
    )
    assert rec.metadata["coord_mode"] == "cylindrical_rz"
    assert rec.metadata["boundary"] == "one_sided"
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
# 4. Residual schema -- one documented key set per sector
# ==================================================================================================

#: The residual keys each sector guarantees.  External adapters (including the Run 43
#: ingest) index these directly, so a rename in the native layer is a breaking schema
#: change and must fail here rather than in a downstream certification run.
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
    """Non-ADM sectors must not be aliased onto the ADM Hamiltonian operator.

    A sector that reports ``HSO_ADM_COUPLED`` is really re-reading the ADM residual, so it can
    never disagree with it -- which would make the sector structurally incapable of detecting
    anything during external-solver cross-validation.
    """
    records = _all_sector_records(engine)
    for sector, record in records.items():
        assert record.metadata["native_operator"] != "HSO_ADM_COUPLED" or sector == "ADM_31", (
            f"{sector} is aliased onto the ADM operator: {record.metadata['native_operator']}"
        )
    assert len({rec.metadata["native_operator"] for rec in records.values()}) == len(SECTORS)


@pytest.mark.parametrize("sector", [s for s in SECTORS if s != "ADM_31"])
def test_non_adm_sectors_respond_to_a_broken_extrinsic_curvature(
    engine: SCROHarness, sector: str,
) -> None:
    """A stubbed sector returns the same constant residual for any input; a real one does not."""
    nr, nphi, nz = 8, 10, 12
    gamma, K_flat = _cyl_adm(nr, nphi, nz)

    K_broken = K_flat.copy()
    x = np.arange(nr, dtype=np.float64).reshape(nr, 1, 1)
    K_broken[0, 1] = 1.0e3 * (x ** 2)

    flat = _op19(engine, sector, gamma_ij=gamma, K_ij=K_flat, dx=0.1)
    broken = _op19(engine, sector, gamma_ij=gamma, K_ij=K_broken, dx=0.1)

    assert broken.max_abs_residual != flat.max_abs_residual, (
        f"{sector} returned an identical residual for flat and broken K_ij "
        f"({flat.max_abs_residual!r}); the sector is not reading its input"
    )
    assert broken.max_abs_residual > 0.0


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


# ==================================================================================================
# 5. Native ADM differential-geometry validators
#
# OP_19 is a facade; these tests reach past it to the geometry primitives it delegates to, so a
# defect in the Christoffel/Ricci/divergence layer cannot hide behind a PASS from the sector
# wrapper.  Every expectation here is an independent identity, not a regression snapshot.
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
    # On flat space with a constant metric this is the ordinary divergence, so each
    # component recovers the seeded derivative exactly -- but only on the planes the
    # differentiated axis does not touch.  The outer two cells along that axis are the
    # one-sided closure, which a linear ramp extrapolates as 5/3 of the true slope.
    core = (slice(2, -2),) * 3
    # away from the x-closure, div[0] is exact across the whole y-z plane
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
    # dx = 0.1 on 8 points implies N = 10 if you divide 1.0 by dx, and N = 1 if you
    # round a physical 2*pi/n spacing.  Neither is the grid we were handed.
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
