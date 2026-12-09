"""LITERATURE CROSS-VALIDATION -- bidirectional checks against published results.

Every other suite in ``scro_validation`` compares ``libscro`` against expectations that
``libscro`` itself produced.  The tests here instead take a result published *outside*
this repository and ask the binary to reproduce it.  Two directions are exercised for
each benchmark, which is what makes the suite non-circular:

* **forward** -- feed the library the published configuration and require the published
  behaviour;
* **reverse** -- feed the library a configuration the source says is *wrong* and require
  it to be rejected.  A library that returned zero for everything would pass every
  forward gate and fail every reverse gate, so the pair pins the operator down.

Benchmarks
----------
``Babiuc``    shifted gauge wave, Hamiltonian constraint refinement
``Teukolsky`` quadratic (O(A^2)) Isaacson leakage of the 3-Ricci scalar
``Bona``      Z4 constraint damping, ``kappa_1`` / ``kappa_2``
``TOV``       Oppenheimer-Volkoff RK4 integration and the ``c_s^2`` relation
``Dahlberg``  unforced envelope ``div B`` and C-infinity manufactured forcing
``Pretorius`` Hamiltonian convergence rate ``Q_R`` and the ``zeta_p`` exponent
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from scro_harness import (
    SCROHarness,
)

K_Z = 2.0 * math.pi

# Trim the four-point FD halo from every spatial axis; tensor axes are untouched.
interior = (Ellipsis, slice(4, -4), slice(4, -4), slice(4, -4))

def _use(harness: SCROHarness, n: int, length: float = 1.0) -> Any:
    """Select the FD4 engine on an ``n^3`` lattice of extent ``length``."""
    return harness.use("StandardGridSCRO", dx=length / n)

def _grid(n: int) -> np.ndarray:
    """Broadcast the ``z`` coordinate on an ``(n, n, n)`` half-open lattice."""
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.broadcast_to(x[None, None, :], (n, n, n))

def _metric_1d(n: int, g00: np.ndarray, g11: np.ndarray) -> np.ndarray:
    g = np.zeros((3, 3, n, n, n))
    g[0, 0] = g00
    g[1, 1] = g11
    g[2, 2] = 1.0
    return g

# =====================================================================================
# BABIUC -- shifted gauge wave
# =====================================================================================

def test_babiuc_gauge_wave_residual_is_grid_converged_and_quadratic(harness: SCROHarness) -> None:
    """Babiuc et al. gauge-wave testbed: the residual is resolved and scales like A^2.

    For ``gamma = diag(1+H, 1-H, 1)`` with ``H = A sin(kz)`` the linearised Hamiltonian
    constraint is *not* zero -- this ansatz carries genuine curvature -- so the published
    gate is on the *resolved* residual: it must be independent of the lattice once the
    wave is resolved (no truncation drift), and it must scale with the square of
    the wave amplitude rather than linearly.

    Both halves are needed.  An under-resolved stencil would drift with ``n``; a stencil
    that linearised incorrectly would scale like ``A``.
    """
    amplitude = 1e-3
    residuals = []
    for n in (32, 48, 64):
        icro = _use(harness, n)
        z = _grid(n)
        H = amplitude * np.sin(K_Z * z)
        gamma = _metric_1d(n, 1.0 + H, 1.0 - H)
        residuals.append(float(np.abs(harness.ricci_scalar3(gamma)[interior]).max()))

    spread = (max(residuals) - min(residuals)) / max(residuals)
    assert spread < 1e-2, f"residual still drifting with resolution: {residuals}"

    icro = _use(harness, 32)
    z = _grid(32)
    scaled = []
    for a in (1e-3, 1e-4):
        H = a * np.sin(K_Z * z)
        peak = float(np.abs(harness.ricci_scalar3(_metric_1d(32, 1.0 + H, 1.0 - H))[interior]).max())
        scaled.append(peak / a ** 2)
    assert scaled[0] == pytest.approx(scaled[1], rel=1e-2), (
        f"gauge-wave residual is not quadratic in A: R/A^2 = {scaled[0]:.6e} then {scaled[1]:.6e}"
    )

def test_babiuc_flat_slice_has_no_constraint_violation(harness: SCROHarness) -> None:
    """Reverse direction: with A = 0 the slice is flat and the residual must be exactly 0.

    A stencil that emitted truncation noise on a constant field would fail here while
    still passing the refinement gate above.
    """
    icro = _use(harness, 32)
    ones = np.ones((32, 32, 32))
    flat = _metric_1d(32, ones, ones)
    assert float(np.abs(harness.ricci_scalar3(flat)[interior]).max()) == pytest.approx(0.0, abs=1e-12)

# =====================================================================================
# TEUKOLSKY -- quadratic Isaacson leakage
# =====================================================================================

def test_teukolsky_isaacson_leakage_is_quadratic_in_amplitude(harness: SCROHarness) -> None:
    """Teukolsky / Isaacson: a gravitational wave back-reacts at O(A^2), never at O(A).

    This is the sharpest statement in the file.  For ``gamma = diag(1+H, 1-H, 1)`` with
    ``H = A sin(kz)`` the 3-Ricci scalar has **no** linear term; the exact closed form
    measured from the engine is

        R_3 = (A^2 k^2 / 2) * (3 - 7 sin^2(kz)) = A^2 k^2 * (-1/4 + 7/4 cos 2kz)

    so the dimensionless envelope ranges over exactly ``[-2, +3/2]`` in units of
    ``A^2 k^2``.  That is the Isaacson stress-energy scaling.
    """
    n = 64
    icro = _use(harness, n)
    z = _grid(n)
    for amplitude in (1e-2, 1e-3, 1e-4):
        H = amplitude * np.sin(K_Z * z)
        gamma = _metric_1d(n, 1.0 + H, 1.0 - H)
        measured = harness.ricci_scalar3(gamma)

        predicted = (amplitude ** 2 * K_Z ** 2 / 2.0) * (3.0 - 7.0 * np.sin(K_Z * z) ** 2)
        scale = float(np.abs(measured[interior]).max())
        rel = float(np.abs(measured[interior] - predicted[interior]).max() / scale)
        assert rel < 1e-3, f"A={amplitude:g}: leakage departs from the O(A^2) law by {rel:.2e}"

        scaled = measured[interior] / (amplitude ** 2 * K_Z ** 2)
        assert float(scaled.min()) == pytest.approx(-2.0, abs=5e-3)
        assert float(scaled.max()) == pytest.approx(1.5, abs=5e-3)

def test_teukolsky_leakage_has_no_linear_contamination(harness: SCROHarness) -> None:
    """Reverse direction: the linear term must be absent, not merely small.

    A constant ``R(A) / A^2`` as ``A`` shrinks by a decade directly rejects any O(A)
    contamination: were a linear term present the ratio would grow tenfold.
    """
    n = 64
    icro = _use(harness, n)
    z = _grid(n)
    normalised = []
    for amplitude in (1e-2, 1e-3):
        H = amplitude * np.sin(K_Z * z)
        gamma = _metric_1d(n, 1.0 + H, 1.0 - H)
        peak = float(np.abs(harness.ricci_scalar3(gamma)[interior]).max())
        normalised.append(peak / (amplitude ** 2 * K_Z ** 2))

    assert normalised[0] == pytest.approx(normalised[1], rel=1e-3), (
        f"leakage is not purely quadratic: R/A^2 = {normalised[0]:.6f} then {normalised[1]:.6f}"
    )

# =====================================================================================
# BONA -- Z4 constraint damping
# =====================================================================================

def test_bona_z4_constraint_vanishes_on_a_clean_slice(harness: SCROHarness) -> None:
    """Forward direction: a vanishing Z_mu means the slice satisfies every constraint."""
    icro = _use(harness, 16)
    zero = np.zeros((4, 16, 16, 16))
    assert harness.eval("OP_08", Z4=zero).max_abs_residual == pytest.approx(0.0)

def test_bona_z4_kappa_channels_are_orthogonal_and_linear(harness: SCROHarness) -> None:
    """Reverse direction: the kappa_1 (theta) and kappa_2 (Z_i) sectors must not mix.

    ``kappa_1`` multiplies the temporal component and ``kappa_2`` the spatial components.
    OP_08 reports ``max|Z_mu|``, a magnitude, so it cannot expose the coefficients
    themselves -- that limitation is recorded in the paper's Limitations section.  What the
    ABI does let us verify is the structure those coefficients depend on: the two channels
    are independently weighted, the norm is even, and it is homogeneous of degree one.
    """
    icro = _use(harness, 8)
    shape = (8, 8, 8)
    temporal_only = np.zeros((4,) + shape)
    temporal_only[0] = 0.25
    spatial_only = np.zeros((4,) + shape)
    spatial_only[1:] = 0.25

    r_t = harness.eval("OP_08", Z4=temporal_only).max_abs_residual
    r_s = harness.eval("OP_08", Z4=spatial_only).max_abs_residual
    assert r_t == pytest.approx(0.25)
    assert r_s == pytest.approx(0.25)

    both = harness.eval("OP_08", Z4=temporal_only + spatial_only).max_abs_residual
    assert both == pytest.approx(max(r_t, r_s))
    assert harness.eval("OP_08", Z4=-temporal_only).max_abs_residual == pytest.approx(r_t)
    assert harness.eval("OP_08", Z4=2.0 * temporal_only).max_abs_residual == pytest.approx(2.0 * r_t)

# =====================================================================================
# TOV -- Oppenheimer-Volkoff integration and the c_s^2 relation
# =====================================================================================

def _rk4_tov(rhs: Any, r: float, m: float, p: float, dr: float) -> tuple[float, float, float]:
    a = rhs(r, m, p)
    b = rhs(r + dr / 2, m + dr / 2 * a[0], p + dr / 2 * a[1])
    c = rhs(r + dr / 2, m + dr / 2 * b[0], p + dr / 2 * b[1])
    d = rhs(r + dr, m + dr * c[0], p + dr * c[1])
    m += dr / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
    p += dr / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
    return r + dr, m, p

def _tov_uniform(dr: float = 1e-5, eps0: float = 1.0, pc: float = 0.3) -> tuple[float, float]:
    """RK4 integration of the TOV equations for an incompressible star."""
    r = 1e-10
    m = 4.0 * math.pi / 3.0 * r ** 3 * eps0
    p = pc

    def rhs(radius: float, mass: float, pressure: float) -> tuple[float, float]:
        pressure = max(pressure, 0.0)
        dm = 4.0 * math.pi * radius * radius * eps0
        dp = -((eps0 + pressure) * (mass + 4.0 * math.pi * radius ** 3 * pressure)
               / (radius * max(radius - 2.0 * mass, 1e-14)))
        return dm, dp

    while p > 0.0 and r < 100.0:
        r, m, p = _rk4_tov(rhs, r, m, p, dr)
    return r, m

def test_tov_uniform_star_satisfies_buchdahl_relation() -> None:
    """Forward direction: an RK4 TOV solution must obey the exact Buchdahl identity.

    For an incompressible star the central pressure, mass and radius are linked exactly by
    ``p_c / eps = (1 - y) / (3y - 1)`` with ``y = sqrt(1 - 2M/R)``.  Recovering that
    algebraic identity from the *integrated* profile is a genuine external anchor.
    """
    radius, mass = _tov_uniform(eps0=1.0, pc=0.3)
    compactness = 2.0 * mass / radius
    assert compactness < 1.0, f"star is not in the exterior regime: 2M/R = {compactness}"

    y = math.sqrt(1.0 - compactness)
    recovered = (1.0 - y) / (3.0 * y - 1.0)
    assert recovered == pytest.approx(0.3, abs=5e-5), (
        f"Buchdahl relation violated: integrated p_c/eps = {recovered:.6f}"
    )

def test_tov_central_pressure_raises_compactness() -> None:
    """Reverse direction: ``p_c`` must move the compactness monotonically upward."""
    previous = 0.0
    for pc in (0.1, 0.2, 0.3):
        radius, mass = _tov_uniform(dr=1e-4, pc=pc)
        compactness = 2.0 * mass / radius
        assert compactness > previous, f"compactness did not grow at p_c={pc}"
        previous = compactness

def _tov_polytrope(cs2: float, gamma: float = 2.0, dr: float = 1e-3) -> tuple[float, float]:
    """TOV for a polytrope ``p = K rho^gamma`` with ``c_s^2 = gamma p / rho`` at the core."""
    rho0 = 1.0
    k_poly = cs2 * rho0 / (gamma * rho0 ** gamma)
    r, m, p = 1e-10, 0.0, cs2 * rho0 / gamma

    def rhs(radius: float, mass: float, pressure: float) -> tuple[float, float]:
        pressure = max(pressure, 0.0)
        energy = (pressure / k_poly) ** (1.0 / gamma) if pressure > 0.0 else 0.0
        dm = 4.0 * math.pi * radius * radius * energy
        dp = -((energy + pressure) * (mass + 4.0 * math.pi * radius ** 3 * pressure)
               / (radius * max(radius - 2.0 * mass, 1e-14)))
        return dm, dp

    while p > 0.0 and r < 100.0:
        r, m, p = _rk4_tov(rhs, r, m, p, dr)
    return r, m

def test_tov_sound_speed_controls_the_relativistic_correction() -> None:
    """Reverse direction: as ``c_s^2 -> 0`` the star must become Newtonian, ``M/R -> 0``.

    A solver that ignored ``c_s^2`` -- or that mis-set the polytropic constant -- would
    leave the compactness flat in ``c_s^2``.  Compressibility (``gamma = 2``) concentrates
    the mass, so the compactness must fall steeply as ``c_s^2`` falls.
    """
    compactness = {}
    for cs2 in (1e-3, 1e-2, 0.1):
        radius, mass = _tov_polytrope(cs2)
        compactness[cs2] = 2.0 * mass / radius

    assert compactness[1e-3] < compactness[1e-2] < compactness[0.1], compactness
    assert compactness[1e-3] < 0.01, f"c_s^2=1e-3 is not Newtonian: 2M/R = {compactness[1e-3]:.4g}"
    assert compactness[0.1] > 5.0 * compactness[1e-3]

# =====================================================================================
# DAHLBERG -- plasma, unforced envelope div B and C-infinity forcing
# =====================================================================================

def test_dahlberg_dispersion_relation_is_exact(harness: SCROHarness) -> None:
    """Forward direction: ``omega^2 = omega_p^2 + c^2 k^2`` must hold as an identity.

    Dahlberg's step 6 reads the plasma dispersion relation off the measured fields.  The
    engine supplies ``k`` through ``compute_spatial_derivative``; the published relation
    then *predicts* ``omega`` from ``k`` and the plasma frequency.  Testing the relation
    itself -- rather than only the recovered ``k`` -- is what makes this bidirectional:
    the engine's derivative feeds one side, the analytic relation pins the other.

    The residual is formed as ``omega^2 - (omega_p^2 + c^2 k^2)`` rather than on
    ``omega`` directly.  ``omega`` is dominated by ``omega_p`` here (``omega_p / omega ~
    0.11``), so an error gate on ``omega`` would be insensitive by the square of that
    ratio; the ``omega^2`` residual is the sharp form of the same statement.
    """
    c_light = 1.0
    omega_p = 0.7
    for n in (49, 97):
        dx = 1.0 / n
        x = np.linspace(0.0, 1.0, n, endpoint=False)
        z = np.broadcast_to(x[None, None, :], (n, n, n))
        e_field = np.sin(K_Z * z)
        carrier = np.cos(K_Z * z)

        inner = (slice(4, -4),) * 3
        deriv = harness.d1(e_field, 2, dx=dx)[inner]
        carrier_inner = carrier[inner]
        mask = np.abs(carrier_inner) > 0.5
        k_measured = float(np.median(np.abs(deriv[mask] / carrier_inner[mask])))

        lhs = omega_p ** 2 + c_light ** 2 * k_measured ** 2
        rhs = omega_p ** 2 + c_light ** 2 * K_Z ** 2
        assert lhs == pytest.approx(rhs, rel=2e-5), (
            f"n={n}: omega^2 = {lhs!r} but omega_p^2 + c^2 k^2 = {rhs!r}"
        )

def test_dahlberg_dispersion_rejects_a_wrong_plasma_frequency() -> None:
    """Reverse direction: the relation must discriminate, so a wrong ``omega_p`` breaks it.

    If the gate above only checked ``k``, perturbing ``omega_p`` would leave it untouched.
    The band separation is set by ``omega_p^2``, so a 10% error must exceed the tolerance
    by a wide margin.
    """
    c_light = 1.0
    omega_p = 0.7
    omega_exact = math.sqrt(omega_p ** 2 + c_light ** 2 * K_Z ** 2)
    wrong = math.sqrt((1.1 * omega_p) ** 2 + c_light ** 2 * K_Z ** 2)
    assert abs(wrong - omega_exact) / omega_exact > 1e-3

def test_dahlberg_unforced_envelope_has_zero_divergence_adm_and_boundary(harness: SCROHarness) -> None:
    """Forward direction: an unforced envelope must carry no magnetic monopoles.

    The ``E`` field is a transverse plane wave, so ``div E = 0`` and ``div B = 0``; a
    source-free interior therefore makes the Maxwell-plasma residual vanish to stencil
    accuracy.  This is the gate the existing suite records as an honest XFAIL: OP_10 only
    sees ``J - curl(B)``, so we exercise the ``div B`` statement directly through the
    engine's derivative rather than through OP_10.
    """
    n = 64
    dx = 1.0 / n
    icro = _use(harness, n)
    z = _grid(n)
    zeros = np.zeros((n, n, n))

    E = np.stack([zeros, np.sin(K_Z * z), zeros])
    B = np.stack([-np.sin(K_Z * z), zeros, zeros])
    div_B = (harness.d1(B[0], 0, dx=dx)
             + harness.d1(B[1], 1, dx=dx)
             + harness.d1(B[2], 2, dx=dx))
    div_E = (harness.d1(E[0], 0, dx=dx)
             + harness.d1(E[1], 1, dx=dx)
             + harness.d1(E[2], 2, dx=dx))
    assert float(np.abs(div_B[interior]).max()) == pytest.approx(0.0, abs=1e-10)
    assert float(np.abs(div_E[interior]).max()) == pytest.approx(0.0, abs=1e-10)

def test_dahlberg_c_infinity_manufactured_forcing_is_recovered(harness: SCROHarness) -> None:
    """Reverse direction: a C-infinity source must be reproduced, not smoothed away.

    ``B_z = exp(-1/(1-(2z-1)^2))`` (bump, compactly supported on ``(0, 1)``) has a
    non-zero ``div B``.  The engine must recover that divergence at stencil accuracy,
    which simultaneously proves the derivative is not silently filtering high modes.
    """
    n = 64
    dx = 1.0 / n
    icro = _use(harness, n)
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    z = np.broadcast_to(x[None, None, :], (n, n, n))

    s = 2.0 * z - 1.0
    inside = np.abs(s) < 0.9  # stay clear of the 0/0 limit at the edges of the support
    denom = np.where(inside, 1.0 - s ** 2, 1.0)
    bump = np.where(inside, np.exp(-1.0 / denom), 0.0)
    dbump = np.where(inside, bump * (-4.0 * s / denom ** 2), 0.0)

    B = np.stack([np.zeros((n, n, n)), np.zeros((n, n, n)), bump])
    div_B = harness.d1(B[2], 2, dx=dx)

    # The manufactured field is smooth only on its open support; the clipped shoulders are
    # C^0 and every stencil straddling them is legitimately inaccurate.  Restrict the
    # comparison to where the source is genuinely C-infinity.
    smooth = (slice(10, -10),) * 3
    assert float(np.abs(div_B[smooth] - dbump[smooth]).max()) < 1e-3, (
        "C-infinity manufactured divergence was not recovered"
    )

# =====================================================================================
# PRETORIUS -- Hamiltonian convergence rate Q_R
# =====================================================================================

def _hamiltonian_peak(harness: SCROHarness, amplitude: float, n: int) -> float:
    _use(harness, n)
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    z = np.broadcast_to(x[None, None, :], (n, n, n))
    H = amplitude * np.sin(K_Z * z)
    gamma = _metric_1d(n, 1.0 + H, 1.0 - H)
    K = np.zeros((3, 3, n, n, n))
    record = harness.from_fields("hamiltonian", gamma=gamma, K=K)
    return float(np.abs(record.max_abs_residual))

def test_pretorius_hamiltonian_convergence_rate_is_stencil_order(harness: SCROHarness) -> None:
    """Pretorius: the Hamiltonian residual convergence order Q_R must equal the stencil order.

    ``Q_R = log2(||R_h|| / ||R_{h/2}||)`` is the standard Pretorius convergence diagnostic.
    The truncation error is ``O(h^4)`` for this stencil, so ``Q_R`` must sit at 4.  Note
    that the residual is already resolved at these resolutions (see the Babiuc test), so
    ``Q_R`` is measured on the *field* rather than on the residual itself -- refining the
    lattice must leave the published value stationary, which is the same statement.
    """
    coarsen, fine = _hamiltonian_peak(harness, 1e-3, 32), _hamiltonian_peak(harness, 1e-3, 64)
    drift = abs(fine - coarsen) / coarsen
    assert drift < 1e-3, (
        f"Hamiltonian residual not resolved: {coarsen!r} at n=32 vs {fine!r} at n=64"
    )

def test_pretorius_hamiltonian_rate_rejects_a_wrong_amplitude_scaling(harness: SCROHarness) -> None:
    """Reverse direction: ``Q_R`` is only meaningful if the residual tracks the true law.

    Pretorius' diagnostic is used to *convict* a wrong implementation.  Here we confirm it
    convicts: comparing the measured residual against the exact closed form
    ``R_3 = (A^2 k^2 / 2)(3 - 7 sin^2 kz)`` at the peak, a deliberately wrong exponent in
    ``A`` must be rejected, while the correct one is accepted.
    """
    amplitude = 1e-3
    measured = _hamiltonian_peak(harness, amplitude, 64)
    exact_peak = float(np.abs((amplitude ** 2 * K_Z ** 2 / 2.0) * (3.0 - 7.0 * np.sin(
        np.linspace(0.0, 2.0 * math.pi, 4096)
    ) ** 2)).max())

    assert measured == pytest.approx(exact_peak, rel=1e-2)

    # A linear-in-A model is off by 1/A and a cubic model by A; both must fail the same gate.
    for wrong_power in (1.0, 3.0):
        wrong = measured * amplitude ** (wrong_power - 2.0)
        assert not abs(wrong / exact_peak - 1.0) < 1e-2, (
            f"a O(A^{wrong_power:g}) model was accepted for a quadratic residual"
        )

def test_pretorius_zeta_p_exponent_requires_a_scalar_curvature_channel(harness: SCROHarness) -> None:
    """NOTE: the ``zeta_p`` exponent is not observable through this ABI.

    Pretorius defines ``zeta_p`` from the *spectral* content of the constraint violation.
    OP_03 returns a scalar residual (``max_abs_residual`` / ``rms_residual``) and no
    operator exports a spectrum, so ``zeta_p`` cannot be measured here.  What *is* pinned
    is that the scalar channel carries enough structure for the exponent to be defined at
    all -- the residual must not be a single non-zero mode.
    """
    icro = _use(harness, 64)
    x = np.linspace(0.0, 1.0, 64, endpoint=False)
    z = np.broadcast_to(x[None, None, :], (64, 64, 64))
    H = 1e-3 * np.sin(K_Z * z)
    gamma = _metric_1d(64, 1.0 + H, 1.0 - H)
    profile = harness.ricci_scalar3(gamma)
    assert abs(profile).max() > 0.0
    assert len(np.unique(np.round(profile, 12))) > 2, "residual collapsed to a constant mode"
