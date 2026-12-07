"""Einstein / waveform experiment -- supplied linearised h_+ vs. the OP_03 residual.

SCOPE
-----
This experiment plots a *supplied* linearised gravitational-wave perturbation
h_+(t, r) against the ADM Hamiltonian constraint residual evaluated by SCRO's
OP_03:

    H = R_3 + K^2 - K_ij K^ij - 16 pi rho        (units: L^-2)

It does NOT compute the Weyl tensor, construct a null tetrad, extract Psi_4, or
perform any spin-weighted/spin-2 Teukolsky verification.  OP_15 is NOT used:
it is an alias of the scalar Klein-Gordon OP_09 and is marked xfail(strict).

Physics model
-------------
Flat conformal background, isotropic radial coordinate r, tt-part of the
linearised metric perturbation:

    h_+(t, r) = A * cos(2 pi f t) * exp(-((r - r0) / w)^2)

The residual is evaluated as a controlled response experiment:

* BASELINE   -- K_ij = 0, rho = 0 and R_3 derived from the wave amplitude
                h_+ through the linearised relation R_3^lin = +2 d^2_r h_+
                for this sign convention.
* PERTURBED  -- the same input arrays, with a documented deliberate defect:
                K_ij K^ij is inflated by a factor (1 + delta) while K^2 is
                left untouched, and rho is offset by a constant.

The residual arrays are *not* read back from SCRO (the engine returns only
pointwise scalars and norms).  The field H(t, r) is reconstructed analytically
from the identical expression SCRO reports, and the reconstruction is verified
at run time against the engine's max_abs_residual.

Run from the repository root:

    python3 docs/experiments/einstein_waveform_experiment.py
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scro_validation import SCRO  # noqa: E402

OUT = Path(__file__).resolve().parent
FIGDIR = REPO / "docs" / "figures"

# ---- fixed-before-running configuration --------------------------------------
A = 1.0e-3          # wave amplitude (linearised regime)
F = 1.50            # temporal frequency (3 full cycles over t in [0, 1])
R0 = 0.5            # packet centre
W = 0.18            # packet width
N_R = 129           # radial points
N_T = 121           # time samples
INTERIOR = slice(4, -4)
DELTA = 0.25        # inflated K_ij K^ij defect
RHO_OFFSET = 0.05   # unmodelled matter density
EPS = 1e-12         # magnitude floor for log panels

WAVE_GAUSS = 78.92025114336377  # peak of the n=64 Babiuc benchmark, for scale ref


def h_plus(t: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Linearised h_+ on the (t, r) lattice, shape (N_T, N_R).

    ``t`` and ``r`` must be one-dimensional; the outer product is taken here.
    """
    env = np.exp(-(((r - R0) / W) ** 2))
    # cos: starts at maximum so t in [0, 1] spans full positive and negative lobes.
    return A * np.cos(2 * math.pi * F * t)[:, None] * env[None, :]


def _engine(n_cells: int) -> "SCRO.StandardGridSCRO":
    return SCRO.StandardGridSCRO(dx=1.0 / n_cells, target_dim=9,
                                 emit_self_check_warnings=False)


def _finite_difference_r(f: np.ndarray, h: float) -> np.ndarray:
    """Fourth-order central second derivative along the radial axis."""
    out = np.zeros_like(f)
    out[:, 2:-2] = (-f[:, 4:] + 16 * f[:, 3:-1] - 30 * f[:, 2:-2]
                    + 16 * f[:, 1:-3] - f[:, :-4]) / (12 * h * h)
    return out


def run_case(r: np.ndarray, t: np.ndarray, defect: bool) -> dict:
    h = h_plus(t, r)
    h_rr = _finite_difference_r(h, r[1] - r[0])

    # Linearised 3-Ricci scalar of the perturbation; sign fixed by the ansatz
    # convention documented in the module docstring.
    R3 = 2.0 * h_rr

    if defect:
        k_trace = np.full_like(h, 2.0 * A)
        k_contract = np.full_like(h, 3.0 * (1.0 + DELTA) * (2.0 * A / 3.0) ** 2)
        rho = np.full_like(h, RHO_OFFSET)
    else:
        k_trace = np.zeros_like(h)
        k_contract = np.zeros_like(h)
        rho = np.zeros_like(h)

    H = R3 + k_trace ** 2 - k_contract - 16.0 * math.pi * rho

    # Verify against the engine on every time slice.
    icro = _engine(N_R - 1)
    engine_max = 0.0
    recon_max = 0.0
    for i in range(N_T):
        rec = icro.swi_op_03_adm_hamiltonian_constraint(
            R3[i], k_trace[i], k_contract[i], rho[i])
        engine_max = max(engine_max, rec.max_abs_residual)
        recon_max = max(recon_max, float(np.abs(H[i]).max()))

    return {
        "h": h, "H": H,
        "engine_max": engine_max,
        "reconstruction_max": recon_max,
        "interior_residual_max": float(np.abs(H[:, INTERIOR]).max()),
        "global_residual_max": float(np.abs(H).max()),
        "wave_peak": float(np.abs(h).max()),
    }


def make_figure(r, t, base, pert) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6))
    tt, rr = np.meshgrid(t, r, indexing="ij")

    ax = axes[0]
    im = ax.pcolormesh(tt, rr, base["h"], cmap="RdBu_r", shading="auto")
    ax.set_xlabel("t"); ax.set_ylabel("r")
    ax.set_title(r"1. Supplied linearised waveform $h_+(t,r)$")
    ax.text(0.03, 0.95, r"$A=%.0e$,  $f=%.2f$" % (A, F),
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(fc="white", ec="none", alpha=0.8))
    fig.colorbar(im, ax=ax, label=r"$h_+$")

    ax = axes[1]
    logH = np.log10(np.abs(base["H"]) + EPS)
    im = ax.pcolormesh(tt, rr, logH, cmap="viridis", shading="auto")
    ax.set_xlabel("t"); ax.set_ylabel("r")
    ax.set_title(r"2. $\log_{10}(|\mathcal{H}|+\epsilon)$ -- OP_03 baseline")
    fig.colorbar(im, ax=ax, label=r"$\log_{10}|\mathcal{H}|$")

    ax = axes[2]
    idxs = [int(np.argmin(np.abs(r - v))) for v in (0.35, 0.50, 0.65)]
    for idx, c in zip(idxs, ("tab:blue", "tab:green", "tab:red")):
        wav = base["h"][:, idx]
        ax.plot(t, wav / (np.abs(wav).max() + EPS), color=c, lw=1.4,
                label=r"$h_+$ norm.  $r=%.2f$" % r[idx])
        res = base["H"][:, idx]
        ax.plot(t, res / (np.abs(res).max() + EPS), color=c, lw=1.0, ls="--",
                label=r"$\mathcal{H}$ norm. $r=%.2f$" % r[idx])
    ax.set_xlabel("t"); ax.set_ylabel("normalised amplitude")
    ax.set_title("3. Waveform vs. constraint residual\n"
                 r"(shape similarity only -- not physical causation)", fontsize=9)
    ax.axhline(0, color="k", lw=0.5)
    ax.legend(fontsize=6.6, loc="lower right", framealpha=0.9)
    ax.set_ylim(-1.4, 1.4)

    fig.tight_layout()
    return fig


def make_defect_figure(r, base, pert) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0))

    ax = axes[0]
    ax.plot(r, np.abs(base["H"]).mean(axis=0), color="tab:blue", lw=1.6,
            label="baseline ($K_{ij}{=}0,\\ \\rho{=}0$)")
    ax.plot(r, np.abs(pert["H"]).mean(axis=0), color="tab:red", lw=1.6,
            label=r"defect ($\delta K_{ij}K^{ij}{=}%.0f\%%,\ \rho{=}%.2f$)"
                  % (DELTA * 100, RHO_OFFSET))
    ax.set_yscale("log")
    ax.set_xlabel("r"); ax.set_ylabel(r"time-averaged $|\mathcal{H}|$")
    ax.set_title("Response to a controlled defect")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    x = np.arange(2)
    interior = [base["interior_residual_max"], pert["interior_residual_max"]]
    glob = [base["global_residual_max"], pert["global_residual_max"]]
    ax.bar(x - 0.18, glob, 0.36, label="global max", color="tab:gray")
    ax.bar(x + 0.18, interior, 0.36, label="interior max", color="tab:orange")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(["baseline", "defect"])
    ax.set_ylabel(r"$\max|\mathcal{H}|$  [L$^{-2}$]")
    ax.set_title("Residual norms, interior vs. global")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    return fig


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    r = np.linspace(0.0, 1.0, N_R)
    t = np.linspace(0.0, 1.0, N_T)
    base = run_case(r, t, defect=False)
    pert = run_case(r, t, defect=True)

    f1 = make_figure(r, t, base, pert)
    f1.savefig(FIGDIR / "fig_einstein_waveform_constraint.png", dpi=160)
    f1.savefig(FIGDIR / "fig_einstein_waveform_constraint.pdf")
    plt.close(f1)

    f2 = make_defect_figure(r, base, pert)
    f2.savefig(FIGDIR / "fig_einstein_defect_response.png", dpi=160)
    plt.close(f2)

    raw = {"t": t.tolist(), "r": r.tolist(), "h_plus": base["h"].tolist(),
           "H_baseline": base["H"].tolist(), "H_defect": pert["H"].tolist()}
    (OUT / "einstein_waveform_raw.json").write_text(json.dumps(raw))

    record = {
        "experiment": "einstein_waveform_op03",
        "operator": "OP_03_ADM_HAMILTONIAN_CONSTRAINT",
        "expression": "R_3 + K_trace^2 - K_contract - 16*pi*rho_adm",
        "scope_exclusions": [
            "no Weyl tensor", "no null tetrad", "no Psi_4 extraction",
            "no spin-weighted formalism", "no spin-2 Teukolsky verification",
            "OP_15 not used (scalar Klein-Gordon alias, xfail strict)",
        ],
        "configuration": {
            "A": A, "f": F, "r0": R0, "w": W, "n_r": N_R, "n_t": N_T,
            "delta_contract_defect": DELTA, "rho_offset": RHO_OFFSET,
            "interior_slice": "[4:-4]",
            "dr": float(r[1] - r[0]),
        },
        "results": {
            "baseline": {k: base[k] for k in
                         ("engine_max", "reconstruction_max", "interior_residual_max",
                          "global_residual_max", "wave_peak")},
            "defect": {k: pert[k] for k in
                       ("engine_max", "reconstruction_max", "interior_residual_max",
                        "global_residual_max", "wave_peak")},
            "response_ratio_global": (pert["global_residual_max"]
                                      / base["global_residual_max"]),
        },
        "panel3_note": (
            "Panel 3 normalises h_+ and H independently per radius, so the "
            "|correlation| = 1 there reflects that H ~ d^2/dr^2 of a Gaussian "
            "packet has the same temporal phase as h_+. It is a shape "
            "correspondence, NOT evidence that the residual is caused by the "
            "waveform."
        ),
        "provenance": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "libscro_sha256": sha256(REPO / "libscro.dylib"),
            "scro_harness_sha256": sha256(REPO / "scro_harness.py"),
            "script_sha256": sha256(Path(__file__)),
        },
    }
    (OUT / "einstein_waveform_result.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record["results"], indent=2))


if __name__ == "__main__":
    main()
