"""``OP_04`` ADM momentum-constraint arithmetic guard (Roadmap sec 1.3).

``OP_04`` is pure scalar arithmetic with no differential machinery, so it is the
cheapest operator to pin and the first place a refactor of the surrounding
substrate would show up as a changed residual.

The residual is ``div_K_i - grad_K_i - 8*pi*j_adm_i``.  The ``8*pi`` coupling is
the part most likely to be dropped or mis-scaled during the ABI v2 rewrite, so
each term is isolated here rather than only checked in aggregate.
"""
from __future__ import annotations

import math

import numpy as np

GRID = (3, 6, 6, 6)


def _field(value: float) -> np.ndarray:
    return np.full(GRID, float(value), dtype=np.float64)


def test_all_terms_cancel_to_zero(engine):
    """``div - grad == 8*pi*j`` must give an exactly-zero residual."""
    j = _field(1.0 / (8.0 * math.pi))
    record = engine.swi_op_04_adm_momentum_constraint(_field(2.0), _field(1.0), j)
    assert record.max_abs_residual == 0.0
    assert record.status == "PASS"


def test_matter_coupling_is_eight_pi(engine):
    """``j = 1`` must contribute exactly ``8*pi``, not ``4*pi`` or ``pi``."""
    record = engine.swi_op_04_adm_momentum_constraint(_field(1.0), _field(1.0), _field(1.0))
    assert record.max_abs_residual == 8.0 * math.pi


def test_divergence_term_is_plus(engine):
    """Sign of the ``div_K_i`` term."""
    record = engine.swi_op_04_adm_momentum_constraint(_field(5.0), _field(0.0), _field(0.0))
    assert record.max_abs_residual == 5.0


def test_gradient_term_is_minus(engine):
    """Sign of the ``grad_K_i`` term."""
    record = engine.swi_op_04_adm_momentum_constraint(_field(0.0), _field(5.0), _field(0.0))
    assert record.max_abs_residual == 5.0


def test_zero_everything_is_zero(engine):
    record = engine.swi_op_04_adm_momentum_constraint(_field(0.0), _field(0.0), _field(0.0))
    assert record.max_abs_residual == 0.0


def test_superposition_holds(engine):
    """The operator is linear in its three arguments; pin that explicitly.

    Linearity is a *signed* property, so the comparison uses the signed
    residual ``div - grad - 8*pi*j`` rather than the reported absolute value.
    """
    a_args, b_args = (3.0, 1.0, 0.0), (0.0, 2.0, 1.0)
    c_args = tuple(x + y for x, y in zip(a_args, b_args))

    def signed(args):
        div, grad, j = args
        record = engine.swi_op_04_adm_momentum_constraint(_field(div), _field(grad), _field(j))
        return div - grad - 8.0 * math.pi * j, record

    a_signed, a = signed(a_args)
    b_signed, b = signed(b_args)
    c_signed, c = signed(c_args)

    assert a.max_abs_residual == pytest_approx(abs(a_signed))
    assert b.max_abs_residual == pytest_approx(abs(b_signed))
    assert c.max_abs_residual == pytest_approx(abs(c_signed))
    assert a_signed + b_signed == pytest_approx(c_signed)


def test_record_carries_operator_identity(engine):
    """The record must identify itself as OP_04, not a generic SWI record."""
    record = engine.swi_op_04_adm_momentum_constraint(_field(0.0), _field(0.0), _field(0.0))
    assert "04" in record.operator_id
    assert record.operator_id == "OP_04_ADM_MOMENTUM_CONSTRAINT"


def test_residual_statistics_agree_on_a_uniform_field(engine):
    """For a uniform residual, mean == rms == max."""
    record = engine.swi_op_04_adm_momentum_constraint(_field(1.0), _field(0.0), _field(0.0))
    assert record.mean_abs_residual == record.max_abs_residual
    assert record.rms_residual == record.max_abs_residual


def pytest_approx(value):
    """Tiny local helper so the module does not need a fixture for one comparison."""
    import pytest

    return pytest.approx(value, rel=1e-12, abs=1e-12)
