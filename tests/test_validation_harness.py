"""Phase 1 gate for ``scro_harness``.

``SCROHarness`` is the single front door the validation suites will use to
reach the SUT.  These tests pin the two contracts that make that safe:

* both transports return the same physics, and
* the ledger records what was actually exercised, without touching private
  ``_hso_*`` state.

Nothing here re-derives geometry; the oracle is the SUT itself, so a drift in
either transport shows up as a disagreement rather than a physics opinion.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import SCRO_DIR  # noqa: F401  (ensures sys.path bootstrap)

import scro_harness as H

from scro_harness import (
    FlatTransportUnsupported,
    RequirementLedger,
    SCROHarness,
    normalize_scheme,
    Requirement,
)

N = 8
DX = 0.1

def _coords(n: int = N) -> np.ndarray:
    return np.arange(n) * DX

def _grid(n: int = N) -> np.ndarray:
    x = _coords(n)
    return np.meshgrid(x, x, x, indexing="ij")

def _perturbed_metric(n: int = N) -> np.ndarray:
    """Slightly off-Minkowski so the residual is not trivially zero."""
    X, Y, Z = _grid(n)
    g = np.zeros((4, 4) + X.shape)
    g[0, 0] = -1.0
    g[1, 1] = 1.0 + 0.01 * np.sin(2 * np.pi * X)
    g[2, 2] = 1.0 + 0.01 * np.cos(2 * np.pi * Y)
    g[3, 3] = 1.0 + 0.01 * np.sin(2 * np.pi * Z)
    return g

def _flat_3metric(n: int = N) -> np.ndarray:
    X, _, _ = _grid(n)
    gamma = np.zeros((3, 3) + X.shape)
    for i in range(3):
        gamma[i, i] = 1.0
    return gamma

# -- scheme normalisation ---------------------------------------------------------

@pytest.mark.parametrize(
    "given,expected",
    [
        ("StandardGridICRO", "StandardGridSCRO"),
        ("StandardGridSCRO", "StandardGridSCRO"),
        ("standard", "StandardGridSCRO"),
        ("HighOrderFD6ICRO", "HighOrderFD6SCRO"),
        ("fd6", "HighOrderFD6SCRO"),
        ("FourierSpectralICRO", "FourierSpectralSCRO"),
        ("spectral", "FourierSpectralSCRO"),
        (H.HighOrderFD6SCRO, "HighOrderFD6SCRO"),
        (None, "StandardGridSCRO"),
    ],
)
def test_legacy_and_current_scheme_names_resolve_to_one_class(given, expected):
    assert normalize_scheme(given) == expected

def test_an_unknown_scheme_name_is_rejected():
    with pytest.raises(ValueError, match="unknown scheme"):
        normalize_scheme("RK45MagnetoHydro")

# -- transport parity -------------------------------------------------------------

@pytest.mark.parametrize(
    "scheme", ["StandardGridICRO", "HighOrderFD6ICRO", "FourierSpectralICRO"]
)
def test_both_transports_return_the_same_op11_residual(scheme):
    g = _perturbed_metric()
    results = {}
    for transport in ("direct", "flat"):
        with SCROHarness(transport=transport) as h:
            engine = h.engine(scheme, dx=DX)
            rec = h.op11(engine, g, None, dx=DX)
        results[transport] = rec

    assert results["direct"].operator_id == results["flat"].operator_id
    assert results["direct"].status == results["flat"].status
    assert np.isclose(
        results["direct"].max_abs_residual,
        results["flat"].max_abs_residual,
        rtol=1e-12,
        atol=0.0,
    )

def test_combined_transport_asserts_parity_inline():
    """``transport="both"`` must raise rather than return a silent mismatch."""
    g = _perturbed_metric()
    with SCROHarness(transport="both") as h:
        rec = h.op11(h.engine("StandardGridICRO"), g, None, dx=DX)
    assert np.isfinite(rec.max_abs_residual)
    assert {e.transport for e in h.ledger.entries} == {"direct", "flat"}

def test_a_dict_returning_operator_agrees_across_transports():
    gamma, K = _flat_3metric(), np.zeros((3, 3, N, N, N))
    alpha = np.ones((N, N, N))
    with SCROHarness(transport="both") as h:
        engine = h.engine("StandardGridICRO")
        records = h.from_fields(engine, "adm_system", gamma=gamma, K=K, alpha=alpha)
    assert set(records) == {"hamiltonian", "momentum", "extrinsic_evolution"}
    assert all(isinstance(r, H.SCROResidualRecord) for r in records.values())

def test_flat_transport_refuses_a_call_it_cannot_name():
    with SCROHarness(transport="flat") as h:
        engine = h.engine("StandardGridICRO")
        with pytest.raises(FlatTransportUnsupported):
            h.op("evaluate_schwarzschild_static_slice", engine, np.zeros((4, 4)), 1.0, "surplus")

# -- differential tools -----------------------------------------------------------

@pytest.mark.parametrize("scheme,order", [("StandardGridICRO", 4.0), ("HighOrderFD6ICRO", 6.0)])
def test_differential_tools_dispatch_to_the_engine_stencil(scheme, order):
    """The engine's own stencil governs, so FD6 converges faster than FD4."""
    n_coarse, n_fine = 16, 32
    errors = {}
    for n in (n_coarse, n_fine):
        x = np.arange(n) * (1.0 / n)
        _, Y, _ = np.meshgrid(x, x, x, indexing="ij")
        f = np.sin(2 * np.pi * Y)
        with SCROHarness() as h:
            engine = h.engine(scheme, dx=1.0 / n)
            d = h.diff(engine, f, axis=1)
        exact = 2 * np.pi * np.cos(2 * np.pi * Y)
        errors[n] = float(np.max(np.abs(d - exact)))
    observed = np.log2(errors[n_coarse] / errors[n_fine]) / np.log2(2)
    assert observed > order - 1.5, (scheme, errors, observed)

def test_ricci_tool_is_recorded_in_the_ledger():
    gamma = _flat_3metric()
    with SCROHarness() as h:
        ricci = h.ricci_tensor3(gamma, engine=h.engine("StandardGridICRO"), dx=DX)
    assert ricci.shape == (3, 3, N, N, N)
    assert [e.op_id for e in h.ledger.entries] == ["ricci_tensor"]
    assert h.ledger.entries[0].status == "DERIVED"

# -- lifecycle --------------------------------------------------------------------

def test_close_releases_every_engine_the_harness_created():
    h = SCROHarness()
    h.engine("StandardGridICRO")
    h.engine("HighOrderFD6ICRO")
    assert len(h._owned) == 2
    h.close()
    assert h._owned == []
    assert h._owned is not None and h._closed

def test_close_is_idempotent():
    h = SCROHarness()
    h.engine("StandardGridICRO")
    h.close()
    h.close()
    assert h._owned == []

def test_an_invalid_transport_name_is_rejected():
    with pytest.raises(ValueError, match="transport must be"):
        SCROHarness(transport="carrier-pigeon")

# -- ledger -----------------------------------------------------------------------

def test_ledger_records_the_requirement_tuple_and_reports_gaps():
    ledger = RequirementLedger()
    g = _perturbed_metric()
    with SCROHarness(transport="direct") as h:
        h.op11(h.engine("StandardGridICRO"), g, None, dx=DX)
    summary = SCROHarness().requirements_summary()
    assert summary["calls"] == 0 and summary["complete"] is False

    with SCROHarness() as h:
        h.op11(h.engine("StandardGridICRO"), g, None, dx=DX)
        summary = h.requirements_summary()
    assert summary["calls"] == 1
    # Coverage axes report canonical codes so they partition against ``operators_missing``;
    # the descriptive label stays available as the detailed ``per_operator`` key.
    assert summary["operators_covered"] == ["OP_11"]
    assert summary["operators_missing"] == sorted(H.REQUIRED_OPERATORS - {"OP_11"})
    assert summary["schemes_covered"] == ["FD4"]
    assert "OP_01" in summary["operators_missing"]
    assert summary["complete"] is False

def test_ledger_summary_is_json_serialisable(tmp_path):
    import json

    g = _perturbed_metric()
    with SCROHarness() as h:
        h.op11(h.engine("StandardGridICRO"), g, None, dx=DX)
        out = h.ledger.to_json(tmp_path / "requirements.json")
    payload = json.loads(open(out, encoding="utf-8").read())
    assert payload["calls"] == 1
    assert payload["per_operator"]["OP_11_CURVATURE_4D_RESIDUAL"]["calls"] == 1

def test_coverage_is_complete_once_every_required_axis_is_touched():
    ledger = RequirementLedger()
    

    # Iterate the declared requirement set so a new operator cannot be added to the harness
    # while this completeness proof silently keeps checking the old roster.
    for op in sorted(H.REQUIRED_OPERATORS):
        for scheme in ("FD4", "FD6", "FFT"):
            for boundary in ("periodic", "one_sided"):
                ledger.record(Requirement(op, scheme, boundary, (8, 8, 8), 9, "PASS", True, "direct"))
    assert ledger.summary()["complete"] is True
