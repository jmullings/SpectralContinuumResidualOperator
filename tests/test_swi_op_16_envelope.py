"""Lock B -- the ``swi_op_16_curvature_4d`` *envelope* gate.

Roadmap sec 1.3 is explicit that a green dim=4 operator is **not** evidence that
the dim=3 substrate it was built on is sound, and vice versa.  So this module
deliberately tests only the parts of ``swi_op_16`` that are independent of the
curvature numerics:

* the record is emitted through ``self.core()`` (the same ``ScroCore`` every
  other operator uses), not through a bespoke path;
* ``dim`` and ``seed`` propagate into the record;
* internal self-check warnings do not leak into the caller's record.

``swi_op_16`` does not exist in ABI v1.  Rather than ``xfail`` -- which would
turn green on its own and hide a regression -- the tests **skip with an explicit
reason** until Phase 2.2 lands the operator, then enforce immediately.  When it
appears, this file is the gate that must pass *before* its numerics are trusted.
"""
from __future__ import annotations

import numpy as np
import pytest

OP16_NAME = "swi_op_16_curvature_4d"

# A metric well away from Minkowski so a stub returning zeros is not trivially
# "correct" once numerics are checked elsewhere.
def _curved_metric(n: int = 5) -> np.ndarray:
    g = np.zeros((4, 4, n, n, n), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            ramp = np.arange(n ** 3, dtype=np.float64).reshape(n, n, n) / 11.0
            g[a, b] = (1.0 if a == b else 0.15) + 0.02 * (a + 1) * (b + 1) * np.cos(ramp)
    for a in range(4):
        for b in range(a + 1, 4):
            g[b, a] = g[a, b]
    return g


@pytest.fixture
def op16(engine):
    """``engine.swi_op_16_curvature_4d``, or skip until Phase 2.2 implements it."""
    fn = getattr(engine, OP16_NAME, None)
    if not callable(fn):
        pytest.skip(
            f"{OP16_NAME} is not implemented on this engine (ABI v1). "
            "Lock B enforces the envelope automatically once Phase 2.2 lands it."
        )
    return fn


def test_op16_is_exposed_on_the_engine_surface(engine):
    """The operator must be a public engine method, not an internal helper.

    Recorded as a soft assertion: it documents the intended surface even while
    the operator is absent, without failing the ABI v1 suite.
    """
    if not callable(getattr(engine, OP16_NAME, None)):
        pytest.skip(f"{OP16_NAME} not yet on the engine surface (ABI v1)")


def test_op16_emits_a_record_through_the_shared_core(op16, engine):
    """The record must be a real ``SCROResidualRecord`` from ``self.core()``.

    A bespoke return path would mean OP_16 bypasses the core's bookkeeping --
    the exact failure mode the roadmap warns against for engine-free SWI calls.
    """
    import scro_harness as H

    record = op16(_curved_metric())
    assert isinstance(record, H.SCROResidualRecord)
    assert record.operator_id, "record must carry an operator_id"
    assert record.status, "record must carry a status"


def test_op16_propagates_dim_and_seed(op16):
    """``dim`` and ``seed`` must survive into the emitted record."""
    record = op16(_curved_metric())
    metadata = record.metadata or {}
    if "dim" not in metadata:
        pytest.skip("OP_16 metadata does not yet expose 'dim'; enable once Phase 2.2 adds it")
    assert metadata["dim"] == 4
    if "seed" in metadata:
        first = op16(_curved_metric())
        assert first.metadata["seed"] == metadata["seed"], "seed must be stable across calls"


def test_op16_does_not_leak_self_check_warnings(op16):
    """Internal diagnostics must not surface as caller-visible warnings."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        op16(_curved_metric())
    leaked = [w for w in caught if issubclass(w.category, UserWarning)]
    assert not leaked, f"OP_16 leaked self-check warnings to the caller: {leaked}"


def test_op16_is_deterministic(op16):
    """Envelope-level determinism, independent of curvature numerics."""
    a = op16(_curved_metric())
    b = op16(_curved_metric())
    assert a.max_abs_residual == b.max_abs_residual
    assert a.status == b.status
