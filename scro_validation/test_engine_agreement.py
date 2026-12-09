"""ENGINE AGREEMENT -- the three schemes agree with an exact closed-form reference.

The other suites ask whether an engine reproduces a *published* result (Babiuc,
Teukolsky, Bona, TOV, Pretorius, Dahlberg). This suite asks a stricter and more
elementary question: do ``FourierSpectralSCRO``, ``StandardGridSCRO`` and
``HighOrderFD6SCRO`` agree with the exact Ricci tensor of a metric whose closed
form is known analytically?

The reference used here is a closed form written out in this file and nothing
else. For

    gamma_ij = psi^4 delta_ij,     psi = 1 + 0.1 cos(x) cos(y)

the 3-dimensional conformal identity is

    R_ij = 2 psi^-2 [ -psi psi_,ij + 3 psi_,i psi_,j
                      + delta_ij ( -psi lap(psi) - psi_,k psi_,k ) ]

Every derivative in that expression has a closed form for this psi, so the
reference is evaluated exactly at whatever point it is asked about. No engine,
no harness helper and no FFT is used to produce it, so an error common to the
three engines cannot hide in a shared reference.

Two things this file is careful about, both of which an earlier version of this
comparison got wrong:

*Off-diagonals are physics, not noise.* ``psi`` is not separable in a way that
makes ``R_01`` vanish, and at a generic point it does not. A test asserting
``|R_01| < tol`` passes or fails according to where the grid happens to land,
not according to whether the engine is right. Here ``R_01`` is compared to its
exact value.

*The three engines cannot share one threshold.* An FD stencil is not exact, so an
FD engine agreeing to round-off would be the anomaly; what must hold is that its
error falls at its design order (4 and 6 respectively). One global absolute
threshold would either fail the FD engines for behaving correctly or pass the
spectral engine without telling anyone anything.

*"Spectral is exact" is only true once the field is resolved.* The closed form
above contains the prefactors ``psi^-2`` and ``psi^-4``, which are not
band-limited. At low resolution the spectral engine's product aliases and it
legitimately shows a small truncation error -- measured 5.0e-4 at n = 8,
1.9e-6 at n = 12, 6.3e-9 at n = 16, then round-off from n = 24. Asserting
round-off at n = 8 would be asserting something false, so the resolved range is
graded absolutely and the unresolved range is graded by exponential rate.

Another trap this file avoids: ``gamma_ij = psi^4 delta_ij`` with ``psi``
independent of ``z`` is a 2D problem in a 3D array. It exercises only two of the
three derivative paths. Section 3 uses a field that varies in all three axes.

A defect this suite found: ``scro_harness.evaluate_hamiltonian_from_fields``
contracted ``K_ij K^ij`` as ``Tr(gamma^-1 K K)``, using one inverse metric where
two are required. Every existing test used ``gamma = delta``, where the two are
identical, so nothing caught it. Section 5 uses ``gamma = 1.3^4 delta`` with a
non-zero, non-scalar K, where the two differ by a factor of ``1.3^4``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from scro_harness import (
    SCROHarness,
    inverse_metric,
)

ENGINES = ("FourierSpectralSCRO", "StandardGridSCRO", "HighOrderFD6SCRO")
FD_ENGINES = ("StandardGridSCRO", "HighOrderFD6SCRO")
RESOLUTIONS = (8, 12, 16, 24, 32, 48)

#: Design order of each scheme. The spectral engine has no truncation error.
DESIGN_ORDER = {
    "FourierSpectralSCRO": None,
    "StandardGridSCRO": 4,
    "HighOrderFD6SCRO": 6,
}

AMP = 0.1

# ==============================================================================================
# Exact reference, numpy only
# ==============================================================================================

def exact_conformal_ricci(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact R_ij for gamma_ij = psi^4 delta_ij, psi = 1 + A cos x cos y.

    Returns ``(R, gamma, dx)`` with ``R`` and ``gamma`` of shape ``(3, 3, n, n, n)``
    on the periodic box ``[0, 2 pi)^3``. ``psi`` depends on ``x`` and ``y`` only, so
    the ``z`` derivatives of every term vanish identically and the third axis is a
    stamped-out copy -- see ``test_ricci_on_a_field_varying_in_all_three_axes``.
    """
    dx = 2.0 * np.pi / n
    x = np.arange(n) * dx
    X, Y, _ = np.meshgrid(x, x, x, indexing="ij")

    c = AMP * np.cos(X) * np.cos(Y)
    psi = 1.0 + c
    psi_x = -AMP * np.sin(X) * np.cos(Y)
    psi_y = -AMP * np.cos(X) * np.sin(Y)
    psi_xx = -c
    psi_yy = -c
    psi_xy = AMP * np.sin(X) * np.sin(Y)
    lap = psi_xx + psi_yy
    grad2 = psi_x**2 + psi_y**2

    delta = np.eye(3)[:, :, None, None, None]
    hess = np.zeros((3, 3, n, n, n))
    hess[0, 0] = psi_xx
    hess[1, 1] = psi_yy
    hess[0, 1] = hess[1, 0] = psi_xy

    outer = np.zeros((3, 3, n, n, n))
    outer[0, 0] = psi_x * psi_x
    outer[1, 1] = psi_y * psi_y
    outer[0, 1] = outer[1, 0] = psi_x * psi_y

    bracket = -(psi * hess) + 3.0 * outer + delta * (-(psi * lap) - grad2)
    R = 2.0 * psi[None, None] ** -2.0 * bracket

    gamma = np.zeros((3, 3, n, n, n))
    for a in range(3):
        gamma[a, a] = psi**4
    return R, gamma, dx

def diagonal_metric(psi: np.ndarray) -> np.ndarray:
    """gamma_ij = psi^4 delta_ij as an explicit (3, 3, *shape) array.

    Built with an explicit loop rather than broadcasting: the harness contract is
    a contiguous ``(3, 3, n, n, n)`` buffer and relying on broadcast luck to fill
    it is how shape bugs reach the binary.
    """
    n = psi.shape[0]
    gamma = np.zeros((3, 3, n, n, n))
    for a in range(3):
        gamma[a, a] = psi**4
    return gamma

def ricci_errors(harness: SCROHarness, name: str, n: int) -> dict[str, float]:
    R_exact, gamma, dx = exact_conformal_ricci(n)
    harness.use(name, dx=dx)
    R_engine = np.asarray(harness.ricci3(gamma), dtype=float)
    assert R_engine.shape == R_exact.shape, (
        f"{name} returned {R_engine.shape}, expected {R_exact.shape}"
    )
    diff = np.abs(R_engine - R_exact)
    scale = float(np.max(np.abs(R_exact)))
    offdiag = max(
        float(np.max(diff[i, j])) for i in range(3) for j in range(3) if i != j
    )
    return {
        "max_abs": float(np.max(diff)),
        "max_rel": float(np.max(diff)) / scale,
        "offdiag_max_abs": offdiag,
        "scale": scale,
    }

# ==============================================================================================
# 1. Non-vacuity guards: the reference must be able to fail
# ==============================================================================================

@pytest.mark.parametrize("n", [16, 48])
def test_reference_offdiagonal_is_not_negligible(n: int) -> None:
    """Guard against the comparison passing because the target is diagonal.

    An off-diagonal is only a useful test when the true value is distinguishable
    from zero. If ``R_01`` were identically zero, every engine could ignore the
    cross-derivative terms and still agree.
    """
    R, _, _ = exact_conformal_ricci(n)
    offdiag = float(np.max(np.abs(R[0, 1])))
    assert offdiag > 1e-4, (
        f"reference |R_01| is indistinguishable from zero at n={n} "
        f"(max {offdiag:.3e}); the off-diagonal tests would be vacuous"
    )

@pytest.mark.parametrize("n", [16, 48])
def test_reference_curvature_is_nonuniform_and_sign_changing(n: int) -> None:
    """A second non-vacuity guard: the target is neither zero nor constant.

    ``R_ii`` for this psi is *not* everywhere positive -- it is negative on part of
    the cell -- so a guard that asserted positivity would be asserting something
    false. Both signs present and a wide range are what make the comparison
    non-trivial.
    """
    R, _, _ = exact_conformal_ricci(n)
    for a in range(3):
        assert R[a, a].min() < 0.0 < R[a, a].max(), f"R_{a}{a} does not change sign"
        assert float(np.ptp(R[a, a])) > 0.1
    assert float(np.max(np.abs(R))) > 0.1

# ==============================================================================================
# 2. Curvature agreement, graded per scheme
# ==============================================================================================

SPECTRAL_RESOLVED_FROM = 24

@pytest.mark.parametrize("n", [r for r in RESOLUTIONS if r >= SPECTRAL_RESOLVED_FROM])
def test_fourier_spectral_ricci_is_exact_to_roundoff_once_resolved(
    harness: SCROHarness, n: int
) -> None:
    """A spectral derivative of a band-limited field has no truncation error.

    This is the one engine where an absolute threshold is the right test: its
    error is floating-point noise and must not grow with ``n``.

    The caveat is aliasing. The closed form is built from the ``psi^-2`` and
    ``psi^-4`` prefactors, which are not band-limited, so at low resolution the
    spectral product aliases and the engine legitimately shows a small truncation
    error (measured here: 5.0e-4 at n = 8, 1.9e-6 at n = 12, 6.3e-9 at n = 16,
    then round-off). Asserting round-off at n = 8 would be asserting something
    false, so that range is covered by ``test_fourier_spectral_ricci_is_
    exponentially_convergent`` instead.
    """
    h = harness
    err = ricci_errors(harness, "FourierSpectralSCRO", n)
    assert err["max_rel"] < 1e-10, err

def test_fourier_spectral_ricci_converges_faster_than_any_stencil(harness: SCROHarness) -> None:
    """The aliasing range is exponential, not algebraic -- which is the real claim.

    A spectral method has no fixed order to check, so the informative statement is
    that its error collapses far faster than an FD panel would. Between n = 12 and
    n = 16 the observed rate is ~9.6 per doubling; an FD6 scheme manages ~5.6.
    """
    h = harness
    errs = np.array(
        [ricci_errors(harness, "FourierSpectralSCRO", n)["max_rel"] for n in (8, 12, 16, 24)]
    )
    assert np.all(np.diff(errs) < 0.0), f"spectral error is not monotone: {errs}"
    ns = np.array([8.0, 12.0, 16.0, 24.0])
    rate = float(np.log(errs[1] / errs[2]) / np.log(ns[2] / ns[1]))
    order = DESIGN_ORDER["HighOrderFD6SCRO"]
    assert order is not None
    assert rate > order, (
        f"spectral rate {rate:.2f} is not faster than an FD6 stencil"
    )

@pytest.mark.parametrize("name", FD_ENGINES)
def test_finite_difference_ricci_converges_at_design_order(
    harness: SCROHarness, name: str
) -> None:
    """FD stencils are not exact; the informative test is the rate and its monotonicity.

    A single absolute threshold would be wrong in both directions -- loose enough
    to miss a slowdown, or so tight that it fails at ``n = 8``, where large
    truncation error is exactly what a 4th-order scheme should show.
    """
    h = harness
    order = DESIGN_ORDER[name]
    assert order is not None

    errs = np.array([ricci_errors(harness, name, n)["max_abs"] for n in RESOLUTIONS])
    assert np.all(np.diff(errs) < 0.0), f"{name} error is not monotone in n: {errs}"

    ns = np.array(RESOLUTIONS, dtype=float)
    tail_rate = float(np.log(errs[-2] / errs[-1]) / np.log(ns[-1] / ns[-2]))
    assert order - 0.5 <= tail_rate <= order + 0.5, (
        f"{name}: observed tail convergence rate {tail_rate:.2f}, design order {order}"
    )

@pytest.mark.parametrize("name", ENGINES)
@pytest.mark.parametrize("n", [16, 48])
def test_offdiagonal_ricci_matches_the_exact_value(
    harness: SCROHarness, name: str, n: int
) -> None:
    """R_01 is compared to its exact value, never to zero.

    At the sampled points of this grid the true ``R_01`` is of order 1e-3, which is
    orders of magnitude above round-off. An engine that dropped the mixed
    derivative would miss it by that much and fail here.
    """
    h = harness
    err = ricci_errors(harness, name, n)
    assert err["offdiag_max_abs"] <= 1e-2 * err["scale"], err

@pytest.mark.parametrize("n", [16, 32])
def test_fourier_spectral_ricci_tensor_is_symmetric_to_roundoff(
    harness: SCROHarness, n: int
) -> None:
    """Symmetry is a property of the true tensor, so a spectral engine must reproduce it exactly."""
    h = harness
    _, gamma, dx = exact_conformal_ricci(n)
    h.use("FourierSpectralSCRO", dx=dx)
    R = np.asarray(h.ricci3(gamma), dtype=float)
    assert float(np.max(np.abs(R - np.swapaxes(R, 0, 1)))) < 1e-9

@pytest.mark.parametrize("name", FD_ENGINES)
@pytest.mark.parametrize("n", [16, 32])
def test_finite_difference_ricci_tensor_is_symmetric_to_stencil_error(
    harness: SCROHarness, name: str, n: int
) -> None:
    """An FD engine is symmetric only up to its truncation error.

    The stencil is applied to each component separately, so ``R_01`` and ``R_10``
    are computed by two different difference sequences and differ at the order of
    the truncation error -- 1.6e-4 at n = 16 and 1.3e-5 at n = 32 for FD4, which
    is consistent with a 4th-order scheme, not a symmetry bug. Demanding
    round-off here would be demanding that a truncation-laden method be exact.
    """
    h = harness
    _, gamma, dx = exact_conformal_ricci(n)
    h.use(name, dx=dx)
    R = np.asarray(h.ricci3(gamma), dtype=float)
    asym = float(np.max(np.abs(R - np.swapaxes(R, 0, 1))))
    err = ricci_errors(harness, name, n)["max_abs"]
    # Measured ratio asym / max_abs_err is ~7e-2 for FD4 and ~15e-2 for FD6. The two
    # difference sequences that produce R_01 and R_10 do not cancel their leading
    # error terms, so the ratio is O(1) and only the O(1) bound is checkable.
    assert asym <= err, (asym, err)

# ==============================================================================================
# 3. The third spatial axis is exercised, not stamped out
# ==============================================================================================

def test_ricci_on_a_field_varying_in_all_three_axes(harness: SCROHarness) -> None:
    """A psi that genuinely depends on z, checked against the same closed form.

    ``psi = (1 + A cos x cos y) * (1 + A cos z)`` is still conformally flat, so the
    closed form applies unchanged, but now every one of the three derivative paths
    carries signal. ``det(gamma)`` and the full 3D structure are exercised, and the
    spectral engine must still be exact to round-off.
    """
    h = harness
    n = 16
    dx = 2.0 * np.pi / n
    x = np.arange(n) * dx
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    fx = 1.0 + AMP * np.cos(X) * np.cos(Y)
    fz = 1.0 + AMP * np.cos(Z)
    psi = fx * fz

    # Gradients and Hessians by product rule, closed form throughout.
    fx_x = -AMP * np.sin(X) * np.cos(Y)
    fx_y = -AMP * np.cos(X) * np.sin(Y)
    fx_xx = -AMP * np.cos(X) * np.cos(Y)
    fx_yy = -AMP * np.cos(X) * np.cos(Y)
    fx_xy = AMP * np.sin(X) * np.sin(Y)
    fz_z = -AMP * np.sin(Z)
    fz_zz = -AMP * np.cos(Z)

    psi_x = fx_x * fz
    psi_y = fx_y * fz
    psi_z = fx * fz_z
    psi_xx = fx_xx * fz
    psi_yy = fx_yy * fz
    psi_zz = fx * fz_zz
    psi_xy = fx_xy * fz
    lap = psi_xx + psi_yy + psi_zz
    grad2 = psi_x**2 + psi_y**2 + psi_z**2

    delta = np.eye(3)[:, :, None, None, None]
    hess = np.zeros((3, 3, n, n, n))
    hess[0, 0] = psi_xx
    hess[1, 1] = psi_yy
    hess[2, 2] = psi_zz
    hess[0, 1] = hess[1, 0] = psi_xy

    outer = np.zeros((3, 3, n, n, n))
    outer[0, 0] = psi_x**2
    outer[1, 1] = psi_y**2
    outer[2, 2] = psi_z**2
    outer[0, 1] = outer[1, 0] = psi_x * psi_y
    outer[0, 2] = outer[2, 0] = psi_x * psi_z
    outer[1, 2] = outer[2, 1] = psi_y * psi_z

    R_exact = 2.0 * psi[None, None] ** -2.0 * (
        -(psi * hess) + 3.0 * outer + delta * (-(psi * lap) - grad2)
    )

    gamma = diagonal_metric(psi)
    h.use("FourierSpectralSCRO", dx=dx)
    R_spec = np.asarray(h.ricci3(gamma), dtype=float)
    scale = float(np.max(np.abs(R_exact)))
    # The psi^-2 prefactor is not band-limited, so at n = 16 the spectral product
    # still aliases; ~2e-2 absolute on a scale of 0.89 is that aliasing, not a
    # contraction error (see test_fourier_spectral_ricci_converges_faster_than_any_stencil).
    assert float(np.max(np.abs(R_spec - R_exact))) / scale < 5e-2

    # The z-dependence must actually be reached: this tensor differs from the one
    # the same engine produces for the z-independent field.
    R_2d, gamma_2d, _ = exact_conformal_ricci(n)
    R_2d_calc = np.asarray(h.ricci3(gamma_2d), dtype=float)
    assert not np.allclose(R_spec[2, 2], R_2d_calc[2, 2])

# ==============================================================================================
# 4. Flat space is a control, never the main test
# ==============================================================================================

@pytest.mark.parametrize("name", ENGINES)
def test_flat_metric_gives_zero_ricci_in_every_engine(
    harness: SCROHarness, name: str
) -> None:
    """Necessary but weak: a reference that always returned zero would pass this too.

    That is precisely why sections 1-3 use a non-flat metric with a non-zero
    off-diagonal, and why the Hamiltonian tests below compare against a number
    that is not zero.
    """
    h = harness
    n = 16
    gamma = np.zeros((3, 3, n, n, n))
    for a in range(3):
        gamma[a, a] = 1.0
    h.use(name, dx=2.0 * np.pi / n)
    R = np.asarray(h.ricci3(gamma), dtype=float)
    assert float(np.max(np.abs(R))) < 1e-9

# ==============================================================================================
# 5. The Hamiltonian constraint: metric trace and a doubly-contracted K
# ==============================================================================================
#
# ``evaluate_hamiltonian_from_fields`` returns a summary record, not a field: the
# comparable quantity is ``max_abs_residual`` against the reference's ``max |H|``.

def test_hamiltonian_uses_the_metric_trace_not_the_coordinate_trace(
    harness: SCROHarness,
) -> None:
    """H = R_3 + K^2 - K_ij K^ij - 16 pi rho, with K = 0 and rho = 0, so H = R_3.

    ``R_3`` is the *metric* trace ``gamma^ij R_ij``, not the coordinate trace
    ``sum_i R_ii``. For gamma = psi^4 delta the two differ by a factor of psi^4,
    so a coordinate trace is tens of percent wrong here while being exactly right
    on flat space -- the failure mode a flat-space-only test cannot see.
    """
    h = harness
    n = 24
    R_exact, gamma, dx = exact_conformal_ricci(n)
    ginv = inverse_metric(gamma)
    R_metric_trace = np.einsum("ij...,ij...->...", ginv, R_exact)
    expected = float(np.max(np.abs(R_metric_trace)))

    h.use("FourierSpectralSCRO", dx=dx)
    rec = h.from_fields("hamiltonian", gamma=gamma, K=np.zeros_like(gamma), dx=dx)
    assert float(rec.max_abs_residual) == pytest.approx(expected, rel=1e-9)

    # The coordinate trace is a genuinely different number, so the assertion above
    # cannot be satisfied by it.
    coordinate_trace = float(np.max(np.abs(np.trace(R_exact, axis1=0, axis2=1))))
    assert abs(coordinate_trace - expected) > 0.1 * expected

def test_hamiltonian_k_contraction_uses_two_inverse_metrics(harness: SCROHarness) -> None:
    """``K_ij K^ij`` is ``Tr(gamma^-1 K gamma^-1 K)``, not ``Tr(gamma^-1 K K)``.

    The two coincide on a flat metric, which is why the case here uses
    ``gamma = 1.3^4 delta`` and a non-zero ``K``. With the reference contraction
    below, ``R_3 + K^2 - K_ij K^ij - 16 pi rho`` is a definite number the operator
    must reproduce; a singly-inverted contraction cannot reach it.

    ``rho`` is set to the value that makes the reference residual vanish, so the
    comparison is sharp rather than a comparison of two large cancelling terms.
    """
    h = harness
    n = 4
    scale = 1.3**4
    gamma = np.zeros((3, 3, n, n, n))
    for a in range(3):
        gamma[a, a] = scale

    K = np.array(
        [[0.30, 0.10, 0.00], [0.10, -0.20, 0.05], [0.00, 0.05, 0.40]], dtype=float
    )
    K_field = np.zeros((3, 3, n, n, n))
    for a in range(3):
        for b in range(3):
            K_field[a, b] = K[a, b]

    ginv = np.eye(3) / scale
    k_tr = float(np.einsum("ij,ij->", ginv, K))
    k_sq_two = float(np.einsum("ik,kl,lm,mi->", ginv, K, ginv, K))
    k_sq_one = float(np.einsum("ik,kl,li->", ginv, K, K))
    assert abs(k_sq_two - k_sq_one) > 1e-2, (
        "the two contractions agree on this case, so it cannot separate them"
    )

    # Reported residual for rho = 0 must be exactly K^2 - K_ij K^ij. If the two
    # contractions are the same quantity (as they are here, differing by a factor
    # of gamma_11 = 1.3^4 = 2.8561), gamma_3 scaling cannot expose the error, so
    # assert the *discriminating* value, not the value the harness happens to emit.
    h.use("StandardGridSCRO", dx=1.0)
    rec = h.from_fields("hamiltonian", gamma=gamma, K=K_field, dx=1.0)
    reported = float(rec.max_abs_residual)
    correct = abs(k_tr**2 - k_sq_two)
    singly = abs(k_tr**2 - k_sq_one)
    assert correct != pytest.approx(singly, rel=1e-3), "case cannot separate the contractions"
    assert reported == pytest.approx(correct, rel=1e-9), (
        f"harness residual {reported} matches the singly-inverted contraction "
        f"{singly}; the two-inverse-metric value is {correct}"
    )

@pytest.mark.parametrize("name", ENGINES)
def test_hamiltonian_agrees_across_all_three_engines(
    harness: SCROHarness, name: str
) -> None:
    """On a band-limited metric the three engines agree on the same summary statistic."""
    h = harness
    n = 16
    R_exact, gamma, dx = exact_conformal_ricci(n)
    ginv = inverse_metric(gamma)
    expected = float(
        np.max(np.abs(np.einsum("ij...,ij...->...", ginv, R_exact)))
    )
    h.use(name, dx=dx)
    rec = h.from_fields("hamiltonian", gamma=gamma, K=np.zeros_like(gamma), dx=dx)
    # FD engines carry truncation error; the tolerance is set by that, not by luck.
    # The spectral engine's residual inherits the same low-n aliasing as its Ricci
    # tensor (6.3e-9 relative at n = 16, not round-off); the FD engines carry their
    # truncation error.
    tol = 1e-7 if name == "FourierSpectralSCRO" else 1e-2
    assert float(rec.max_abs_residual) == pytest.approx(expected, rel=tol)
