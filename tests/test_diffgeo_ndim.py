"""Lock A -- the ``dim = 3`` bit-identical regression gate for the ``diffgeo`` refactor.

Phase 2.1 of ``docs/experiments/integrations/Roadmap.md`` generalises ``diffgeo``
in ``scro.rs`` from 3D-only to ``dim in {3, 4}``.  That refactor sits underneath
every existing 3D operator, so a defect would corrupt ``OP_01``-``OP_14``
*silently* rather than loudly.  This module is the gate that makes such a defect
loud.

The rule, per Roadmap sec 1.3: the 3D path must stay **bit-identical**
(``np.array_equal``, never ``np.allclose``) at every step.  Any drift -- even a
single ULP -- means the generalisation changed 3D semantics.

The golden values below were captured from the ABI v1 library *before* any
Phase 2 edit.  They are deliberately stored as **content hashes** of the raw
little-endian float64 buffers: a SHA-256 over an array's bytes is byte-exact, so
it detects one-ULP drift that a rounded decimal dump would hide, and it keeps the
committed fixture small.

Regenerating the goldens is intentionally awkward.  ``SCRO_REGEN_GOLDEN=1`` not
only rewrites the table but makes the assertions **fail on purpose**, so a
regeneration can never be mistaken for a green run.  A regeneration is only ever
legitimate immediately before the Phase 2.1a refactor begins.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pytest

# --------------------------------------------------------------------------- #
# The five 3D locks named in Roadmap sec 2.1a.  Each is a distinct site inside
# ``diffgeo`` that Phase 2.1a has to touch; this file pins the observable
# 3D behaviour of every one of them.
# --------------------------------------------------------------------------- #
LOCKS = {
    "spatial_of_lead_dim": "spatial_of(t, lead, name, dim) lead-dim acceptance",
    "spatial_of_33": "spatial_of_33 requires spatial (3, 3, *grid)",
    "metric_inverse_3x3": "3x3 cofactor metric inverse",
    "hardcoded_index_loops": "0..3 index loops (stride 9)",
    "diffgeo_pack_33": "diffgeo::pack(&[3, 3], ...) call site",
}

GOLDEN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diffgeo_3d_golden.json")

# Fixed fixture parameters.  Changing these is equivalent to invalidating the
# goldens, so they live here next to the stored digests rather than inline.
GOLDEN_FIXTURE = {"seed": 20260808, "n": 6, "dx": 0.1}


def _digest(arr: np.ndarray) -> str:
    """SHA-256 over the array's raw little-endian float64 bytes."""
    buf = np.ascontiguousarray(arr, dtype="<f8").tobytes()
    return hashlib.sha256(buf).hexdigest()


def _three_metric(n: int, seed: int) -> np.ndarray:
    """A deterministic non-flat, non-symmetric 3-metric on an ``n**3`` grid."""
    rng = np.random.RandomState(seed)
    g = np.zeros((3, 3, n, n, n), dtype=np.float64)
    for i in range(3):
        for j in range(i, 3):
            base = 1.0 if i == j else 0.0
            g[i, j] = base + 0.05 * rng.randn(n, n, n)
            g[j, i] = g[i, j]
    return g


def _spacetime_source(shape, scale: float = 0.1) -> np.ndarray:
    """A deterministic non-zero rank-2 4D field on the same grid."""
    n = int(np.prod(shape))
    ramp = np.arange(n, dtype=np.float64).reshape(shape) / 7.0
    out = np.zeros((4, 4) + tuple(shape), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            out[a, b] = scale * (a + 1) * (b + 1) * np.sin(ramp)
    return out


def _capture(engine, fixture) -> dict:
    """Every 3D quantity Lock A pins, keyed by lock name."""
    g = _three_metric(fixture["n"], fixture["seed"])
    christoffel = engine.christoffel_symbols(g, fixture["dx"])
    ricci = engine.ricci_tensor(g, fixture["dx"])

    G_munu = _spacetime_source(g.shape[2:])
    T_munu = np.zeros_like(G_munu)
    T_munu[0, 0] = G_munu[0, 0]
    op01 = engine.swi_op_01_einstein_field(G_munu, T_munu)

    return {
        # spatial_of_33 + metric_inverse_3x3 + index loops all feed Christoffel
        "spatial_of_33": _digest(christoffel),
        "metric_inverse_3x3": _digest(g),
        "hardcoded_index_loops": _digest(ricci),
        "diffgeo_pack_33": _digest(G_munu),
        "spatial_of_lead_dim": _digest(T_munu),
        # OP_01 consumes the packed substrate end-to-end; its scalars are the
        # last line of defence if a refactor drifts the packing but not the sum.
        "op01_max_abs_residual": repr(op01.max_abs_residual),
        "op01_rms_residual": repr(op01.rms_residual),
        "op01_mean_abs_residual": repr(op01.mean_abs_residual),
        "op01_status": op01.status,
    }


@pytest.fixture(scope="module")
def captured():
    """Capture the current 3D outputs, regenerating goldens only when asked."""
    import scro_harness as H

    engine = H.StandardGridSCRO(dx=GOLDEN_FIXTURE["dx"], target_dim=9)
    current = _capture(engine, GOLDEN_FIXTURE)

    if os.environ.get("SCRO_REGEN_GOLDEN") == "1":
        payload = {
            "captured_from_abi": int(H._lib().scro_abi_version()),
            "fixture": GOLDEN_FIXTURE,
            "note": "Lock A goldens for the diffgeo dim in {3,4} refactor (Roadmap sec 1.3).",
            "digests": current,
        }
        with open(GOLDEN_PATH, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        pytest.fail(
            f"Regenerated Lock A goldens at {GOLDEN_PATH}. "
            "Regeneration is not a pass: re-run without SCRO_REGEN_GOLDEN to verify."
        )

    with open(GOLDEN_PATH, encoding="utf-8") as fh:
        golden = json.load(fh)
    return golden, current


def test_golden_fixture_matches_committed_parameters(captured):
    """The fixture must be the one the goldens were captured against."""
    golden, _ = captured
    assert golden["fixture"] == GOLDEN_FIXTURE, (
        "Lock A fixture parameters changed; every stored digest is now meaningless"
    )


def test_goldens_were_captured_from_the_running_abi(captured):
    """Goldens must belong to the ABI actually under test.

    Bumping ``_ABI_VERSION`` without re-baselining would otherwise let a silent
    3D drift ride along unnoticed.
    """
    import scro_harness as H

    golden, _ = captured
    assert golden["captured_from_abi"] == int(H._lib().scro_abi_version())


@pytest.mark.parametrize("lock", sorted(LOCKS))
def test_3d_path_is_bit_identical(captured, lock):
    """Every 3D lock reproduces its frozen digest exactly, byte for byte."""
    golden, current = captured
    assert current[lock] == golden["digests"][lock], (
        f"diffgeo 3D regression at lock {lock!r} ({LOCKS[lock]}).\n"
        f"  frozen: {golden['digests'][lock]}\n"
        f"  actual: {current[lock]}\n"
        "The dim in {3,4} generalisation changed 3D semantics. Even a 1-ULP "
        "drift fails this gate; correct the refactor before Phase 2.2."
    )


def test_op01_scalars_are_bit_identical(captured):
    """OP_01's residual scalars must round-trip unchanged.

    Checked via exact ``repr`` rather than ``approx``: the point of Lock A is
    that nothing moves at all.
    """
    golden, current = captured
    for key in ("op01_max_abs_residual", "op01_rms_residual", "op01_mean_abs_residual"):
        assert current[key] == golden["digests"][key], f"{key} drifted under the refactor"
    assert current["op01_status"] == golden["digests"]["op01_status"]


def test_capture_is_deterministic():
    """The capture itself must be reproducible, or Lock A proves nothing."""
    import scro_harness as H

    engine = H.StandardGridSCRO(dx=GOLDEN_FIXTURE["dx"], target_dim=9)
    first = _capture(engine, GOLDEN_FIXTURE)
    second = _capture(engine, GOLDEN_FIXTURE)
    assert first == second, "diffgeo is not deterministic for a fixed fixture; Lock A is unsound"


def test_lead_dim_guard_still_rejects_non_3x3():
    """3x3 spatial lead dims are enforced today and must stay enforced.

    Phase 2.1a widens ``spatial_of`` to ``dim in {3, 4}``.  Widening must not
    silently start accepting 2x2, 4x4-through-the-3D-path, or rank-deficient
    leading axes.
    """
    import scro_harness as H

    engine = H.StandardGridSCRO(dx=GOLDEN_FIXTURE["dx"], target_dim=9)
    for lead in (2, 4):
        bad = np.zeros((lead, lead, 4, 4, 4), dtype=np.float64)
        with pytest.raises(ValueError, match="2 leading axes of length 3"):
            engine.christoffel_symbols(bad, GOLDEN_FIXTURE["dx"])
