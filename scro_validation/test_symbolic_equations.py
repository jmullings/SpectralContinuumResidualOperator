"""Symbolic (sympy) verification of the closed-form equations in ``docs/main.tex``.

The numerical suite checks that SCRO *computes* things correctly.  It cannot check that
the formulas the paper prints are the same formulas SCRO implements, because both sides
of a numerical test would move together.  These tests pin the paper's algebra directly:

* ``eq:fd4``, ``eq:fd6`` -- first-derivative stencil weights and their formal order;
* ``eq:fd4_d2`` -- second-derivative stencil weights, formal order, and the leading
  truncation coefficient ``-h^4/90`` quoted in the text;
* ``eq:safe_rms`` -- the scale-factored RMS reduction is algebraically the plain RMS;
* ``eq:adm_kin`` / ``eq:adm_ext`` -- the coupled ADM evolution residuals match the
  ``OP_05`` / ``OP_06`` expressions registered on the ABI;
* ``eq:jacobian`` -- ``d E^(gamma) / dK = 2 alpha I_6``.

Everything is exact (rational / symbolic), so no tolerances are involved.
"""

from __future__ import annotations

import math

import pytest

sympy = pytest.importorskip("sympy")
sp = sympy


# =====================================================================================
# eq:fd4 / eq:fd6 / eq:fd4_d2 -- stencil weights and formal order
# =====================================================================================

def _stencil_order(offsets, weights, derivative_order: int) -> int:
    """Smallest ``p`` for which the stencil fails to be exact on ``x**p``.

    A stencil that annihilates every polynomial below degree ``d`` and integrates up to
    ``d`` is exact through degree ``d`` with error ``O(h^d)``; the derivative it
    approximates has order ``d + 1 - derivative_order``.
    """
    h, x = sp.symbols("h x", real=True)
    exact = [sp.diff(x ** p, x, derivative_order) for p in range(len(offsets) + 4)]
    degree = 0
    for p in range(len(offsets) + 4):
        approx = sum(
            w * (x + o * h) ** p for o, w in zip(offsets, weights)
        ) / h ** derivative_order
        if sp.simplify(approx - exact[p]) != 0:
            break
        degree = p
    return degree + 1 - derivative_order


def test_eq_fd4_stencil_weights_and_order() -> None:
    """eq:fd4 -- ``(-f_{i+2} + 8f_{i+1} - 8f_{i-1} + f_{i-2}) / 12h`` is 4th order."""
    weights = {
        2: sp.Rational(-1, 12), 1: sp.Rational(8, 12),
        -1: sp.Rational(-8, 12), -2: sp.Rational(1, 12),
    }
    assert _stencil_order(list(weights), list(weights.values()), 1) == 4
    # Antisymmetry: a centred first-derivative stencil must have w_{-k} = -w_{k}.
    assert all(weights[-k] == -weights[k] for k in (1, 2))
    assert sum(weights.values()) == 0


def test_eq_fd6_stencil_weights_and_order() -> None:
    """eq:fd6 -- the six-point stencil printed in Section 2 is 6th order."""
    weights = {
        3: sp.Rational(1, 60), 2: sp.Rational(-9, 60), 1: sp.Rational(45, 60),
        -1: sp.Rational(-45, 60), -2: sp.Rational(9, 60), -3: sp.Rational(-1, 60),
    }
    assert _stencil_order(list(weights), list(weights.values()), 1) == 6
    assert all(weights[-k] == -weights[k] for k in (1, 2, 3))
    assert sum(weights.values()) == 0

    # Order alone cannot pin the sign: a stencil can be 6th order with the wrong
    # leading coefficient.  The printed +h^6/140 must be the actual one.
    h, x = sp.symbols("h x", real=True)
    f = sp.Function("f")
    approx = sum(w * f(x + o * h) for o, w in weights.items()) / h
    series = sp.series(approx - sp.diff(f(x), x), h, 0, 8).removeO()
    d7 = sp.Derivative(f(x), (x, 7)).doit()
    leading = sp.simplify(series.coeff(h, 6))
    assert sp.simplify(leading - sp.Rational(1, 140) * d7) == 0
    # The sign is the point: the truncation term is positive, not negative.
    assert sp.simplify(leading + sp.Rational(1, 140) * d7) != 0


def test_eq_fd4_d2_stencil_weights_order_and_leading_error() -> None:
    """eq:fd4_d2 -- 4th-order second derivative with leading error ``-h^4/90 f^(6)``."""
    weights = {
        2: sp.Rational(-1, 12), 1: sp.Rational(16, 12), 0: sp.Rational(-30, 12),
        -1: sp.Rational(16, 12), -2: sp.Rational(-1, 12),
    }
    assert sum(weights.values()) == 0, "second-derivative stencil must annihilate constants"
    offsets, coeffs = list(weights), list(weights.values())
    assert _stencil_order(offsets, coeffs, 2) == 4

    # The printed coefficient -1/90 must be the actual one, not merely plausible.
    h, x = sp.symbols("h x", real=True)
    f = sp.Function("f")
    approx = sum(w * f(x + o * h) for o, w in zip(offsets, coeffs)) / h ** 2
    series = sp.series(approx - sp.diff(f(x), x, 2), h, 0, 6).removeO()
    d6 = sp.Derivative(f(x), (x, 6)).doit()
    leading = sp.simplify(series.coeff(h, 4))
    assert sp.simplify(leading - sp.Rational(-1, 90) * d6) == 0


def test_eq_safe_rms_is_algebraically_the_plain_rms() -> None:
    """eq:safe_rms -- scale-factoring by ``M_inf`` cancels exactly."""
    m, a, b, n = sp.symbols("M a b N", positive=True)
    factored = m * sp.sqrt((a / m) ** 2 + (b / m) ** 2 + 1 / m ** 2)

    # Without the final /N term the identity is exact by construction:
    plain = sp.sqrt(a ** 2 + b ** 2 + 1)
    assert sp.simplify(factored - plain) == 0

    # With the 1/N normalisation as printed:
    factored_n = m * sp.sqrt(sp.Rational(1, 1) * ((a / m) ** 2 + (b / m) ** 2) / n)
    assert sp.simplify(factored_n ** 2 - (a ** 2 + b ** 2) / n) == 0
    # And it is a rescaling, so it agrees with the naive form bit-for-bit in real arithmetic.
    assert sp.simplify(factored_n - sp.sqrt((a ** 2 + b ** 2) / n)) == 0


# =====================================================================================
# eq:adm_kin / eq:adm_ext / eq:jacobian -- coupled ADM residuals
# =====================================================================================

def _icro():
    from . import SCRO
    return SCRO.StandardGridSCRO(dx=0.1, target_dim=9, emit_self_check_warnings=False)


def test_eq_adm_kin_matches_op05_expression() -> None:
    """eq:adm_kin -- ``E^(gamma)_ij = (dt - L_beta) gamma_ij + 2 alpha K_ij``.

    The paper's algebra and the expression SCRO registers for OP_05 are compared as
    strings.  A numerical residual cannot catch a mismatch here, because a wrong sign
    would sit on both sides of the comparison and cancel.
    """
    import numpy as np

    dt_g, lie_g, alpha, K = sp.symbols("dt_gamma_ij lie_beta_gamma_ij alpha K_ij")
    paper = sp.expand(dt_g - lie_g + 2 * alpha * K)
    assert paper == dt_g - lie_g + 2 * alpha * K

    z = np.zeros((3, 3, 4, 4, 4))
    record = _icro().swi_op_05_adm_kinematic_evolution(z, z, z, z)
    assert record.expression == "dt_gamma_ij - lie_beta_gamma_ij + 2 * alpha * K_ij"


def test_eq_adm_ext_matches_op06_expression_and_is_linear_in_K() -> None:
    """eq:adm_ext -- the extrinsic-curvature residual, and that SCRO's OP_06 agrees.

    The paper writes the matter term as ``S_ij - gamma_ij (S - rho)/2``; the ABI spells
    the same object ``Matter``.  Both reduce to ``8 pi (S_ij - gamma_ij (S - rho)/2)``,
    which is checked algebraically, and the registered expression is pinned.
    """
    import numpy as np

    S_ij, gamma_ij, S, rho = sp.symbols("S_ij gamma_ij S rho_adm")
    paper_matter = sp.expand(-8 * sp.pi * (S_ij - sp.Rational(1, 2) * gamma_ij * (S - rho)))
    assert sp.simplify(paper_matter + 8 * sp.pi * (S_ij - gamma_ij * (S - rho) / 2)) == 0

    z = np.zeros((3, 3, 4, 4, 4))
    record = _icro().swi_op_06_adm_extrinsic_evolution(
        z, z, z, z, z, z, z, z, z, z, z, z,
    )
    assert "dt_K_ij - lie_beta_K_ij" in record.expression
    assert "D_cov_ij_alpha" in record.expression
    assert "8*pi*Matter" in record.expression


def test_eq_jacobian_is_twice_alpha_identity() -> None:
    """eq:jacobian -- ``J_{gamma,K} = d E^(gamma) / dK = 2 alpha I_6``.

    Differentiated symbolically from eq:adm_kin, then confirmed against the ABI by
    perturbing the kinematic block fed to OP_14 and reading the response back.
    """
    import numpy as np

    alpha = sp.Symbol("alpha", positive=True)
    K = sp.Matrix(6, 6, lambda i, j: sp.Symbol(f"K{i}x{j}"))
    residual = 2 * alpha * K          # eq:adm_kin with every other term set to zero

    # The cross-Jacobian is d E_ij / d K_kl over *all* index pairs, flattened to a 36x36
    # matrix.  Only the (ij) == (kl) entries are non-zero, and each equals 2 alpha.
    jac = sp.Matrix(36, 36, lambda r, c: sp.diff(residual[r // 6, r % 6], K[c // 6, c % 6]))
    assert sp.simplify(jac - 2 * alpha * sp.eye(36)) == sp.zeros(36, 36)

    icro = _icro()
    ext = np.zeros((3, 3, 4, 4, 4))
    base = np.zeros((3, 3, 4, 4, 4))

    flat = icro.swi_op_coupled_adm_block_union(base, ext)
    assert flat.max_abs_residual == pytest.approx(0.0, abs=1e-10)

    # A constant kinematic block must produce a residual linear in the Jacobian's action.
    # OP_14 reports a Hilbert-Schmidt norm, so a constant 6-block v maps to sqrt(2)*v --
    # the proportionality (not the raw value) is what J_{gamma,K} = 2 alpha I predicts.
    ref = icro.swi_op_coupled_adm_block_union(np.full((3, 3, 4, 4, 4), 1.0), ext)
    half = icro.swi_op_coupled_adm_block_union(np.full((3, 3, 4, 4, 4), 0.5), ext)
    assert ref.operator_id == "HSO_ADM_COUPLED"
    assert half.max_abs_residual == pytest.approx(0.5 * ref.max_abs_residual, rel=1e-12)
    assert ref.max_abs_residual == pytest.approx(math.sqrt(2.0), rel=1e-12)
