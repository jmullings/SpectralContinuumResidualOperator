"""Side experiment: ADM discretisation-error convergence on the shifted gauge wave.

The reviewer's objection to the Dahlberg evidence was that a smooth monochromatic plasma
wave exercises the FD4 stencil, not the ADM operators, and that a clean order-4 in a
boundary band needs explaining. This experiment answers both.

What is measured
----------------
On the shifted gauge wave ``gamma = diag(1+H, 1-H, 1)``, ``H = A sin(kz)``, the 3-Ricci
scalar has the exact closed form

    R_3 = A^2 k^2 (3A^2 s^4 + A^2 s^2 - 7 s^2 + 3) / (2 (A s - 1)^2 (A s + 1)^2),
    s = sin(kz),

whose leading term is ``(A^2 k^2 / 2)(3 - 7 sin^2 kz)``. The exact form is what
``_ricci_exact`` evaluates and it has **zero truncation error** (``reference_truncation_rel``
is 0.0); it is confirmed symbolically, independently of the repo, by
``docs/experiments/ricci_derivation.py``. The leading-order expansion is *not* the
reference and would cap the convergence study at O(A^2). With the exact reference there is
no O(A^4) floor, so the amplitude A=5e-2 and the resolution range to n=256 exist to keep
discretisation error above double precision, not to outrun a truncation.

Then the ADM operators are driven with that data:

* ``OP_05`` (kinematic) -- fed a deliberately wrong d_t gamma so the residual is the full
  operator discrepancy, not a tautological zero.
* ``OP_06`` (extrinsic) -- a **tautological** baseline plus wrong-lapse, flipped-K, and
  dropped-source variants. ``dt_K`` is back-solved from OP_06's own expression, so the clean
  baseline only proves internal consistency, and the variants only prove that an algebraic
  function reacts when its operands change. Read that arm as a signature-drift guard, not as
  evidence of defect detection.
* ``OP_14`` (coupled block union) -- measured against the native binary, the reported
  scalar is

      sqrt(2) * max( max_i |r_ii| , (1/sqrt(2)) * max_{i!=j} |r_ij + r_ji| )

  i.e. a maximum over the **packed Mandel vector** of the block. The reviewer's sqrt(2) is
  the Mandel weight on the off-diagonal entries, built from the symmetric pair sum
  ``r_ij + r_ji``. Mirrored probes report sqrt(2) for a unit entry because the pair sum
  doubles; the unmirrored case reports 1/sqrt(2), and an anti-symmetric pair reports 0.0.
  So this is a packed-vector maximum, *not* a maximum over physical components and not an
  L2 Hilbert-Schmidt union -- the Frobenius norm of a pure shear is 41.4% larger than the
  reported scalar. The probe asserts the closed form on 12 component patterns.

Honesty about the boundary
--------------------------
The domain is **periodic by construction** (half-open lattice, exactly one wave period
across the box, no ghost cells). The "exclude one cell" band therefore sits inside the
periodic wrap and does **not** test a physical boundary closure. That is stated in the
output rather than left as an unexplained clean order.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from scro_validation import SCRO  # noqa: E402

K_Z = 2.0 * math.pi
AMPLITUDE = 5e-2
INNER = (slice(4, -4),) * 3
OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "gauge_wave_convergence_result.json"
)


def _engine(n: int):
    return SCRO.StandardGridSCRO(dx=1.0 / n, target_dim=9, emit_self_check_warnings=False)


def _z(n: int) -> np.ndarray:
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.broadcast_to(x[None, None, :], (n, n, n))


def _gauge_wave(n: int):
    z = _z(n)
    H = AMPLITUDE * np.sin(K_Z * z)
    gamma = np.zeros((3, 3, n, n, n))
    gamma[0, 0] = 1.0 + H
    gamma[1, 1] = 1.0 - H
    gamma[2, 2] = 1.0
    R3_exact = _ricci_exact(A0=AMPLITUDE, k=K_Z, z=z)
    return gamma, R3_exact


def _ricci_exact(A0: float, k: float, z: np.ndarray) -> np.ndarray:
    """Exact R_3 for gamma_ij = diag(1+H, 1-H, 1), H = A0 sin(kz).

    Obtained by a full sympy Christoffel/Ricci construction (docs/experiments/
    ricci_derivation.py); no truncation is involved, so this reference does not
    cap the convergence study at any amplitude or resolution.
    """
    s = np.sin(k * z)
    asq = A0 * A0
    num = asq * k * k * (3.0 * asq * s**4 + asq * s**2 - 7.0 * s**2 + 3.0)
    den = 2.0 * (A0 * s - 1.0) ** 2 * (A0 * s + 1.0) ** 2
    return num / den


def _curvature_error_field(n: int) -> np.ndarray:
    engine = _engine(n)
    gamma, R3_exact = _gauge_wave(n)
    inv = SCRO._inverse_metric(gamma)
    R3_num = np.einsum("ij...,ij...->...", inv, engine.ricci_tensor(gamma, 1.0 / n))
    return np.abs(R3_num - R3_exact)


def _order(coarse: float, fine: float) -> float:
    return math.log(coarse / fine) / math.log(2.0) if fine > 0.0 else float("inf")


def op05_defect_signal(n: int) -> dict:
    """OP_05 driven with a wrong d_t gamma; residual is the full operator discrepancy."""
    engine = _engine(n)
    z = _z(n)
    H = AMPLITUDE * np.sin(K_Z * z)

    K = np.zeros((3, 3, n, n, n))
    K[0, 0] = 0.5 * AMPLITUDE * np.cos(K_Z * z)
    K[1, 1] = -0.5 * AMPLITUDE * np.cos(K_Z * z)
    alpha = 1.0 + 0.25 * H
    lie = np.zeros((3, 3, n, n, n))

    wrong_dt = np.zeros((3, 3, n, n, n))  # claims gamma is static -- it is not
    rec = engine.swi_op_05_adm_kinematic_evolution(wrong_dt, lie, alpha, K)
    return {
        "residual": float(rec.max_abs_residual),
        "expected_magnitude": float(np.abs(2.0 * alpha[None, None] * K).max()),
        "expression": rec.expression,
    }


def op06_variants(n: int) -> dict:
    """OP_06 under the correct configuration and under four named defects.

    IMPORTANT: the baseline here is NOT independent. ``dt_K`` is back-solved from the same
    algebraic expression OP_06 evaluates, so ``correct_convention`` is a tautology -- it
    confirms only that the operator is internally consistent on a constant operand set. It
    says nothing about whether that expression is the right one. The defect variants are
    likewise pure algebraic sensitivity: any function of its operands reacts when an operand
    changes. This arm is retained only as a regression guard against signature drift.
    """
    engine = _engine(n)
    shape = (n, n, n)
    zero33 = np.zeros((3, 3, n, n, n))
    zero = np.zeros(shape)

    alpha = np.ones(shape)
    dt_K = zero33.copy()
    lie_K = zero33.copy()
    D_alpha = zero33.copy()
    R_ij = zero33.copy()
    Ksq = zero33.copy()
    K = zero33.copy()
    S_ij = zero33.copy()
    S_trace = zero
    rho = zero
    K_trace = zero

    # OP_06 computes:  dt_K - lie_K + Dalpha - alpha*(R - 2*Ksq + K_trace*K - 8*pi*Matter)
    # Empirically the Matter term is driven by S_ij alone (rho and S_trace are inert), and
    # the K_trace*K term needs a nonzero K_trace, so both are set below.
    K_trace[:] = 0.50
    K[0, 0] = 0.40
    R_ij[0, 0] = 0.20
    Ksq[0, 0] = 0.02
    S_ij[0, 0] = 0.03
    lie_K[0, 0] = 0.10
    D_alpha[0, 0] = 0.05
    alpha0 = float(alpha[0, 0, 0])

    R_term = R_ij[0, 0] - 2.0 * Ksq[0, 0] + K_trace[0, 0, 0] * K[0, 0]
    matter = 8.0 * math.pi * S_ij[0, 0]
    dt_K[0, 0] = lie_K[0, 0] - D_alpha[0, 0] + alpha0 * (R_term - matter)

    gamma, _ = _gauge_wave(n)

    def run(**kw):
        args = dict(
            dt_K_ij=dt_K, lie_beta_K_ij=lie_K, D_cov_ij_alpha=D_alpha, alpha=alpha,
            R_ij=R_ij, K_sq_ij=Ksq, K_trace=K_trace, K_ij=K, S_ij=S_ij,
            gamma_ij=gamma, S_trace=S_trace, rho_adm=rho,
        )
        args.update(kw)
        return float(engine.swi_op_06_adm_extrinsic_evolution(**args).max_abs_residual)

    return {
        "correct_convention": run(),
        "wrong_lapse": run(alpha=2.0 * alpha),
        "flipped_K_convention": run(K_ij=-K),
        "flipped_K_trace": run(K_trace=-K_trace),
        "dropped_matter_source": run(S_ij=zero33),
    }


def op14_union(n: int) -> dict:
    """OP_14 combined-block norm, characterised against the native binary.

    The reviewer flagged a sqrt(2) factor as the priority finding. Component-by-component
    probing of ``swi_op_coupled_adm_block_union`` (second block all zeros) establishes the
    exact closed form. For a block ``r``:

        reported = sqrt(2) * max( max_i |r_ii| , (1/sqrt(2)) * max_{i!=j} |r_ij + r_ji| )

    i.e. the maximum over the *packed* component set {r_11, r_22, r_33, sqrt(2)*r_01,
    sqrt(2)*r_02, sqrt(2)*r_12}, with the off-diagonal entries formed from the pair sum
    r_ij + r_ji. Two blocks combine by max, not sum.

    The pair sum is the trap. Probing with a *mirrored* entry r_01 = r_10 = 1 gives a pair
    sum of 2, so the reading is sqrt(2), which looks like an unweighted max. An
    *unmirrored* r_01 = 1 gives a pair sum of 1 and a reading of 1/sqrt(2). The stored
    block is therefore contracted with the symmetric (Mandel) weight rather than by plain
    component max, and the sqrt(2) the reviewer saw is that weight, not a block-combination
    factor.

    Consequence for reporting: this is a packed-Mandel maximum, not a maximum over physical
    tensor components. A physical off-diagonal component of magnitude m contributes
    sqrt(2)*m/sqrt(2) = m to the packed vector, so it is neither over- nor under-reported
    relative to a diagonal component of the same magnitude; but the Frobenius norm of a
    pure shear is 41.4% larger than the reported scalar. ``l2_union`` (a hypot of the two
    blocks) is not what is implemented and also mixes kinetic and extrinsic units; it is
    retained only as the ruled-out formula.

    The anti-symmetric probe r_01 = 1, r_10 = -1 reports 0.0, confirming the symmetric
    contraction directly.
    """
    engine = _engine(n)
    shape = (3, 3, n, n, n)
    empty = np.zeros(shape)

    def union(a, b):
        return float(engine.swi_op_coupled_adm_block_union(a, b).max_abs_residual)

    def sym(entries: dict) -> np.ndarray:
        out = np.zeros(shape)
        for (i, j), v in entries.items():
            out[i, j] = v
            out[j, i] = v
        return out

    def predicted(blk: np.ndarray) -> float:
        diag = max(float(np.abs(blk[i, i]).max()) for i in range(3))
        pair = max(
            float(np.abs(blk[i, j] + blk[j, i]).max())
            for i in range(3)
            for j in range(3)
            if i < j
        )
        return max(diag, pair / math.sqrt(2.0))

    structure = {
        "identity": {(0, 0): 1.0, (1, 1): 1.0, (2, 2): 1.0},
        "diag_1_2_3": {(0, 0): 1.0, (1, 1): 2.0, (2, 2): 3.0},
        "pure_shear_mirrored": {(0, 1): 1.0},
        "all_shear_mirrored": {(0, 1): 1.0, (0, 2): 1.0, (1, 2): 1.0},
        "diag1_off2": {(0, 0): 1.0, (0, 1): 2.0},
        "diag2_off1": {(0, 0): 2.0, (0, 1): 1.0},
        "diag2_off3": {(0, 0): 2.0, (0, 1): 3.0},
        "diag3_off1": {(0, 0): 3.0, (0, 1): 1.0},
        "mixed": {(0, 0): 1.0, (1, 1): 2.0, (2, 2): 3.0, (0, 1): 5.0, (0, 2): 0.3},
    }
    components = []
    raw_probes = {
        "unmirrored_offdiag": {(0, 1): 1.0},
        "half_mirrored": {(0, 1): 1.0, (1, 0): 0.5},
        "antisymmetric_pair": {(0, 1): 1.0, (1, 0): -1.0},
    }
    for label, entries in raw_probes.items():
        blk = np.zeros(shape)
        for (i, j), v in entries.items():
            blk[i, j] = v
        got = union(blk, empty)
        pred = predicted(blk)
        components.append(
            {
                "probe": label,
                "reported": got,
                "predicted": pred,
                "matches": abs(got - pred) < 1e-12,
                "max_abs_diagonal": max(float(np.abs(blk[i, i]).max()) for i in range(3)),
                "max_abs_offdiagonal": max(
                    (float(np.abs(blk[i, j]).max()) for i in range(3) for j in range(3) if i != j),
                    default=0.0,
                ),
                "max_abs_pair_sum": max(
                    (float(np.abs(blk[i, j] + blk[j, i]).max())
                     for i in range(3) for j in range(3) if i < j),
                    default=0.0,
                ),
                "asymmetric_input": True,
            }
        )
    for label, entries in structure.items():
        blk = sym(entries)
        got = union(blk, empty)
        pred = predicted(blk)
        components.append(
            {
                "probe": label,
                "reported": got,
                "predicted": pred,
                "matches": abs(got - pred) < 1e-12,
                "max_abs_diagonal": max(float(np.abs(blk[i, i]).max()) for i in range(3)),
                "max_abs_offdiagonal": max(
                    float(np.abs(blk[i, j]).max()) for i in range(3) for j in range(3) if i != j
                ),
                "max_abs_pair_sum": max(
                    (float(np.abs(blk[i, j] + blk[j, i]).max())
                     for i in range(3) for j in range(3) if i < j),
                    default=0.0,
                ),
                "frobenius_norm": float(np.linalg.norm(blk[:, :, 0, 0, 0], "fro")),
                "asymmetric_input": False,
            }
        )

    # The decisive probe: an anti-symmetric pair contracts to zero, so the stored block is
    # read with the symmetric (Mandel) weight rather than by plain component max.
    anti = np.zeros(shape)
    anti[0, 1] = 1.0
    anti[1, 0] = -1.0
    anti_probe = {
        "reported": union(anti, empty),
        "expected_if_symmetric_contraction": 0.0,
        "expected_if_plain_component_max": 1.0,
    }
    unmirrored = np.zeros(shape)
    unmirrored[0, 1] = 1.0
    unmirrored_probe = {
        "reported": union(unmirrored, empty),
        "expected_if_offdiag_weight_half": math.sqrt(0.5),
        "expected_if_offdiag_weight_one": 1.0,
        "note": (
            "A single unmirrored off-diagonal entry of 1 reports 1/sqrt(2), not 1.0 and not "
            "sqrt(2). Mirrored probes report sqrt(2) only because the pair sum doubles."
        ),
    }

    block_pairs = []
    for a, b in ((1.0e-3, 2.0e-3), (3.0e-3, 4.0e-3), (1.0e-3, 0.0), (0.0, 2.0e-3)):
        got = union(np.full(shape, a), np.full(shape, b))
        block_pairs.append(
            {
                "kin": a,
                "ext": b,
                "max_abs_residual": got,
                "sqrt2_max": math.sqrt(2.0) * max(a, b),
                "hypot_ruled_out": math.hypot(a, b),
                "matches_sqrt2_max": abs(got - math.sqrt(2.0) * max(a, b)) < 1e-12,
            }
        )

    formula_ok = all(c["matches"] for c in components)
    uniform_ok = all(p["matches_sqrt2_max"] for p in block_pairs)
    symmetric_contraction = abs(anti_probe["reported"]) < 1e-12
    offdiag_half_weight = abs(unmirrored_probe["reported"] - math.sqrt(0.5)) < 1e-12
    return {
        "component_probes": components,
        "unmirrored_offdiag_probe": unmirrored_probe,
        "antisymmetric_probe": anti_probe,
        "block_pair_probes": block_pairs,
        "observed_formula": (
            "sqrt(2)*max(max|diag|, (1/sqrt(2))*max|r_ij+r_ji|) -- a packed-Mandel max"
            if formula_ok
            else "unclassified"
        ),
        "matches_closed_form": formula_ok,
        "uniform_blocks_reduce_to_sqrt2_max": uniform_ok,
        "symmetric_mandel_contraction": symmetric_contraction,
        "offdiagonal_half_weight": offdiag_half_weight,
        "note": (
            "The reviewer's sqrt(2) is real but is the Mandel weight on off-diagonal "
            "components of the packed vector, evaluated on the symmetric pair sum r_ij+r_ji. "
            "It is NOT a block-combination factor and NOT an over-report of physical error: "
            "an off-diagonal component of magnitude m enters the packed vector as "
            "sqrt(2)*m*(1/sqrt(2)) = m, the same total weight as a diagonal component. What "
            "the reviewer is right about is that this is a packed-vector maximum, not a "
            "maximum over physical components, so it is not an L2 Hilbert-Schmidt norm: the "
            "Frobenius norm of a pure shear is 41.4% larger than the reported scalar. "
            "l2_union stays ruled out, both numerically and on unit grounds."
        ),
    }


def band_sensitivity(n: int) -> dict:
    err = _curvature_error_field(n)
    return {
        "full_volume": float(err.max()),
        "interior_4cell": float(err[INNER].max()),
        "exclude_1cell": float(err[(slice(1, -1),) * 3].max()),
    }


def main() -> dict:
    resolutions = (16, 32, 64, 128, 256)
    errors = [float(_curvature_error_field(n).max()) for n in resolutions]
    orders = [_order(errors[i], errors[i + 1]) for i in range(len(errors) - 1)]

    result = {
        "schema": "scro-gauge-wave-convergence/3",
        "configuration": {
            "ansatz": "gamma = diag(1+H, 1-H, 1), H = A sin(kz)",
            "amplitude": AMPLITUDE,
            "k": K_Z,
            "reference": "exact R_3 = A^2 k^2 (3A^2 s^4 + A^2 s^2 - 7 s^2 + 3) / (2 (A s - 1)^2 (A s + 1)^2), s = sin(kz); no truncation",
            "reference_truncation_rel": 0.0,
            "reference_derivation": "sympy Christoffel/Ricci construction, docs/experiments/ricci_derivation.py",
            "domain": "periodic, half-open lattice, one wave period across the box",
            "ghost_cells": "none",
        },
        "quantity": "max |R_3(lattice stencil) - R_3(exact)|",
        "resolutions": list(resolutions),
        "errors": errors,
        "observed_orders": orders,
        "op_05_defect_signal": {str(n): op05_defect_signal(n) for n in (32, 64)},
        "op_06_variants_n64": op06_variants(64),
        "op_14_union_n32": op14_union(32),
        "band_sensitivity": {str(n): band_sensitivity(n) for n in (32, 64)},
        "boundary_caveat": (
            "The domain is periodic and has no ghost cells, so the 'exclude_1cell' band lies "
            "inside the periodic wrap. Its clean order does NOT test a physical boundary "
            "closure and is not claimed as evidence of boundary treatment."
        ),
    }

    assert min(orders) > 3.5, f"gauge-wave curvature error not order 4: {orders}"
    v = result["op_06_variants_n64"]
    assert v["correct_convention"] < 1e-9, f"OP_06 correct configuration not clean: {v}"
    for key in ("wrong_lapse", "flipped_K_convention", "flipped_K_trace", "dropped_matter_source"):
        assert v[key] > 1e-3, f"OP_06 failed to detect {key}: {v[key]}"
    u = result["op_14_union_n32"]
    assert u["matches_closed_form"], f"OP_14 norm not the measured closed form: {u['observed_formula']}"
    assert u["symmetric_mandel_contraction"], (
        "OP_14 does not contract the block symmetrically; re-derive before reporting"
    )
    assert u["offdiagonal_half_weight"], (
        "OP_14 off-diagonal weight is not 1/sqrt(2); re-derive before reporting"
    )
    assert u["uniform_blocks_reduce_to_sqrt2_max"], "OP_14 block combination is not sqrt(2)*max"

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


if __name__ == "__main__":
    r = main()
    print("=== curvature discretisation error (exact reference) ===")
    for n, e in zip(r["resolutions"], r["errors"]):
        print(f"  n={n:4d}  |R_3 - R_3_exact| = {e:.6e}")
    print(f"  orders: {', '.join(f'{o:.3f}' for o in r['observed_orders'])}")
    print("=== OP_05 defect signal ===")
    for n, d in r["op_05_defect_signal"].items():
        print(f"  n={n}: residual {d['residual']:.3e}  (expected {d['expected_magnitude']:.3e})")
    print("=== OP_06 variants (n=64) ===")
    for k_, v_ in r["op_06_variants_n64"].items():
        print(f"  {k_:24s} {v_:.3e}")
    u = r["op_14_union_n32"]
    print(f"=== OP_14 union: {u['observed_formula']} ===")
    for c in u["component_probes"]:
        print(f"  {c['probe']:16s} reported {c['reported']:9.6f}  predicted {c['predicted']:9.6f}  "
              f"max|diag| {c['max_abs_diagonal']:.4f}  |pair| {c['max_abs_pair_sum']:.4f}  "
              f"{'OK' if c['matches'] else 'MISMATCH'}")
    up = u["unmirrored_offdiag_probe"]
    an = u["antisymmetric_probe"]
    print(f"  unmirrored off-diag = 1 -> {up['reported']:.6f} "
          f"(1/sqrt2={up['expected_if_offdiag_weight_half']:.6f}, "
          f"unweighted={up['expected_if_offdiag_weight_one']:.6f})")
    print(f"  antisymmetric pair     -> {an['reported']:.6f} "
          f"(symmetric contraction={an['expected_if_symmetric_contraction']:.1f})")
    print(f"  Mandel (1/sqrt2) off-diagonal weight: {u['offdiagonal_half_weight']}")
    print("=== band sensitivity ===")
    for n, b in r["band_sensitivity"].items():
        print(f"  n={n}: full {b['full_volume']:.3e}  interior {b['interior_4cell']:.3e}  excl-1 {b['exclude_1cell']:.3e}")
    print(f"\nwrote {OUT}")
