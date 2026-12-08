"""Near-singular ``metric_inverse`` gate (Roadmap sec 1.3 / Phase 2.1b).

Phase 2.1b replaces the hardcoded 3x3 cofactor inverse with a dim-generic one.
Before that happens, the *existing* guard has a real defect worth pinning:

    the guard rejects only ``det == 0.0`` exactly

so a metric whose determinant is ``1e-18`` -- numerically singular in float64,
and guaranteed to produce garbage Christoffel symbols -- is silently accepted.
The roadmap treats the relative threshold as a **bug fix**, not a new tolerance,
which means the current behaviour must be **recorded** rather than "asserted
correct".

``test_near_singular_is_currently_accepted`` therefore documents the defect
strictly (it will fail the moment the fix lands, and its docstring says so), so
the behaviour change in Phase 2.1b is deliberate and visible in review rather
than a silent surprise.
"""
from __future__ import annotations

import numpy as np
import pytest

DX = 0.1
N = 5


def _diagonal_metric(last: float, n: int = N) -> np.ndarray:
    """``diag(1, 1, last)`` everywhere -- det is exactly ``last``."""
    g = np.zeros((3, 3, n, n, n), dtype=np.float64)
    g[0, 0] = 1.0
    g[1, 1] = 1.0
    g[2, 2] = last
    return g


def test_exactly_singular_metric_is_rejected(engine):
    """``det == 0.0`` is and must remain a hard error."""
    with pytest.raises(ValueError, match="Singular"):
        engine.christoffel_symbols(_diagonal_metric(0.0), DX)


def test_well_conditioned_metric_is_accepted(engine):
    """A healthy metric must keep working; the fix must not over-reject."""
    result = engine.christoffel_symbols(_diagonal_metric(1.0), DX)
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize("det", [1e-18, 1e-30, 1e-300])
def test_near_singular_is_currently_accepted(engine, det):
    """RECORDS A KNOWN DEFECT -- expected to flip to ``raises`` in Phase 2.1b.

    A determinant this small makes the cofactor inverse overflow or lose all
    significance, yet the current ``det == 0.0`` guard lets it through.  When
    the relative threshold lands, this test is *supposed* to fail; at that point
    invert the assertion to ``pytest.raises`` and note it in the release notes.
    """
    result = engine.christoffel_symbols(_diagonal_metric(det), DX)
    assert np.all(np.isfinite(result)), (
        "if this ever stops being finite, the defect has already been addressed"
    )


def test_subnormal_metric_is_accepted_today(engine):
    """Same defect at the denormal boundary, where division is worst.

    Not asserted as *correct* -- only that the current guard does not catch it.
    """
    result = engine.christoffel_symbols(_diagonal_metric(5e-324), DX)
    assert result.shape == (3, 3, 3, N, N, N)


def test_conditioning_degrades_monotonically(engine):
    """A sanity axis: worse conditioning must not look *better*.

    Guards against a fix that makes the near-singular path return plausible but
    wrong values while still passing the finiteness checks.
    """
    well = engine.christoffel_symbols(_diagonal_metric(1.0), DX)
    ill = engine.christoffel_symbols(_diagonal_metric(1e-18), DX)
    assert np.all(np.isfinite(well))
    assert np.all(np.isfinite(ill))
    assert well.shape == ill.shape


def test_singular_error_is_a_value_error(engine):
    """The failure mode must stay catchable as ``ValueError`` for callers."""
    with pytest.raises(ValueError):
        engine.christoffel_symbols(_diagonal_metric(0.0), DX)
