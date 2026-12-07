"""Isaacson O(A^2) curvature leakage: measured R_3 against the closed form.

Companion to ``test_teukolsky_leakage_has_no_linear_contamination``.  That test
asserts the leakage is purely quadratic; this script plots the same quantity so
the paper and README have a figure with a reproducible origin.

The ansatz is the one the validated literature test uses,

    gamma_ij = diag(1 + H, 1 - H, 1),    H = A sin(kz),

for which the exact three-dimensional Ricci scalar is

    R_3 = (A^2 k^2 / 2) (3 - 7 sin^2 kz)
        = A^2 k^2 (-1/4 + 7/4 cos 2kz).

Written in that second form the dimensionless envelope is exactly [-2, 3/2] and
there is no term linear in A, which is precisely the leakage structure the test
checks.  Nothing here computes a Weyl scalar: the codebase has no Weyl tensor,
no null tetrad, and no spin-weighted derivative, so Psi_4 is not evaluated.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scro_validation"))

import scro_harness as SCRO  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N = 64
LENGTH = 1.0
K_Z = 2.0 * np.pi
AMPLITUDE = 1e-2
INNER = slice(4, -4)
FIGDIR = REPO / "docs" / "figures"


def scalar_ricci(z: np.ndarray, h_z: np.ndarray, engine) -> np.ndarray:
    """R_3 = gamma^{ij} R_ij, exactly as ``evaluate_hamiltonian_from_fields`` builds it.

    ``z`` is the broadcast ``(n, n, n)`` lattice the validated literature test uses;
    ``h_z`` is the 1-D profile along the z axis.
    """
    n = z.shape[-1]
    gamma = np.zeros((3, 3, n, n, n), dtype=float)
    gamma[0, 0] = 1.0 + h_z
    gamma[1, 1] = 1.0 - h_z
    gamma[2, 2] = 1.0
    inv = SCRO._inverse_metric(gamma)
    return np.einsum("ij...,ij...->...", inv, engine.ricci_tensor(gamma, engine.get_grid_spacing()))


def main() -> int:
    # Half-open lattice and target_dim mirror ``_engine`` / ``_grid`` in the
    # literature cross-validation module so this figure reproduces that test.
    x = np.linspace(0.0, LENGTH, N, endpoint=False)
    z = np.broadcast_to(x[None, None, :], (N, N, N))
    h = AMPLITUDE * np.sin(K_Z * x)
    engine = SCRO.StandardGridSCRO(dx=LENGTH / N, target_dim=9, emit_self_check_warnings=False)
    measured = scalar_ricci(z, h, engine)[N // 2, N // 2, :]
    exact = (AMPLITUDE**2 * K_Z**2 / 2.0) * (3.0 - 7.0 * np.sin(K_Z * x) ** 2)

    scale = AMPLITUDE**2 * K_Z**2
    deviation = float(np.abs(measured - exact)[INNER].max())
    lo = float((measured / scale)[INNER].min())
    hi = float((measured / scale)[INNER].max())

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9.6, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    ax_top.plot(x, measured / scale, lw=2.4, label="SCRO OP_03 (measured)")
    ax_top.plot(x, exact / scale, "--", lw=1.5, label="exact closed form")
    ax_top.axhline(-2.0, color="0.6", ls=":", lw=1.0)
    ax_top.axhline(1.5, color="0.6", ls=":", lw=1.0)
    ax_top.set_ylabel(r"$R_3\,/\,(A^2 k^2)$")
    ax_top.set_title(
        "Isaacson $O(A^2)$ leakage: reconstructed $R_3$ vs closed form "
        r"($\gamma_{ij}=\mathrm{diag}(1+H,1-H,1)$, $H=A\sin kz$)",
        fontsize=11,
    )
    ax_top.legend(frameon=False, fontsize=9)
    ax_top.grid(alpha=0.25)

    ax_bot.semilogy(x, np.abs(measured - exact) + 1e-18, color="crimson", lw=1.6)
    ax_bot.set_ylabel("|measured $-$ exact|")
    ax_bot.set_xlabel("$z$")
    ax_bot.grid(alpha=0.25)
    ax_bot.set_title(
        f"max deviation {deviation:.2e}; envelope measured [{lo:.6f}, {hi:.6f}] "
        r"vs exact $[-2,\,3/2]$",
        fontsize=9,
    )

    fig.tight_layout()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    png = FIGDIR / "fig_teukolsky_leakage.png"
    fig.savefig(png, dpi=160)
    fig.savefig(FIGDIR / "fig_teukolsky_leakage.pdf")
    plt.close(fig)

    summary = {
        "ansatz": "gamma_ij = diag(1+H, 1-H, 1), H = A sin(kz)",
        "amplitude_A": AMPLITUDE,
        "wavenumber_k": K_Z,
        "grid_points": int(x.size),
        "interior_slice": [INNER.start, INNER.stop],
        "measured_min_over_A2k2": lo,
        "measured_max_over_A2k2": hi,
        "exact_envelope": [-2.0, 1.5],
        "max_abs_deviation": deviation,
        "figure_panels": ["R_3/(A^2k^2) measured vs exact", "pointwise deviation"],
        "scope": (
            "Second-order curvature leakage in the reconstructed ADM geometry. "
            "No Weyl tensor, null tetrad, or spin-weighted derivative is evaluated, "
            "so Psi_4 is not computed. OP_15 remains an xfail scalar alias of OP_09."
        ),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "figure_sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
    }
    out = Path(__file__).with_name("isaacson_leakage_result.json")
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
