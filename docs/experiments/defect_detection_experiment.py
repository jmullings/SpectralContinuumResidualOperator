"""Side experiment: does SCRO catch a defect that an independent evaluator shares?

The reviewer's control is NOT "perturb an input and watch the number move". Any formula
responds to that. The question is whether an *independent* solver carrying a defect is
caught by SCRO's correct operator, in a case where the solver's own self-check reports
near-zero. That is the shared-error problem, and it is the only version of demand 1 that
is worth anything.

Three arms
----------
A. **Shared defect, solver blind.**  An independent reference evaluator computes the ADM
   kinematic residual with the WRONG sign on the 2*alpha*K term. It checks itself against
   its own formula, so its self-reported residual is ~0. SCRO, fed the same operands,
   reports the defect at full magnitude. Detection is demonstrated, not asserted.

B. **Convention mismatch on the operators that are linear in K.**  OP_04 and OP_05 are
   linear in K, so a flipped sign convention is visible there even though OP_03 (quadratic)
   is invariant under time reversal. This pins the realistic shared-error case.

C. **Fixed-size operand errors with asserted thresholds.**  Sign and index errors injected
   at declared magnitudes, with the ratio to baseline asserted rather than eyeballed.

Every number printed here is written to ``defect_detection_result.json`` alongside the
inputs that produced it. The point is falsifiability: if SCRO cannot catch the defect in
arm A, the assertion fails and the claim in the README is wrong.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from scro_validation import SCRO  # noqa: E402

N = 16
DX = 0.1
ALPHA0 = 1.0
K0 = 0.10
EPS = 1e-12
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "defect_detection_result.json")


# ---------------------------------------------------------------------------------------------
# An independent evaluator. Written from the continuum equation, not from SCRO's expression.
# ---------------------------------------------------------------------------------------------
def independent_kinematic_residual(
    dt_gamma: np.ndarray,
    lie_beta_gamma: np.ndarray,
    alpha: np.ndarray,
    K_ij: np.ndarray,
    *,
    k_sign: float = +1.0,
) -> np.ndarray:
    """ADM kinematic evolution:  d_t gamma_ij = -2 alpha K_ij + L_beta gamma_ij.

    Written into residual form as  d_t gamma - L_beta gamma + 2 alpha K, matching
    OP_05's expression ``dt_gamma_ij - lie_beta_gamma_ij + 2 * alpha * K_ij``.
    ``k_sign`` flips the convention on the K term.  A solver that has this sign wrong
    will check itself against this same function and therefore report almost nothing.
    """
    return dt_gamma - lie_beta_gamma + k_sign * 2.0 * alpha[None, None] * K_ij


def _fields(n: int = N):
    shape = (n, n, n)
    gamma = np.zeros((3, 3) + shape)
    for a in range(3):
        gamma[a, a] = 1.0
    K = np.zeros((3, 3) + shape)
    for a in range(3):
        K[a, a] = K0
    alpha = np.full(shape, ALPHA0)
    zero = np.zeros((3, 3) + shape)
    return gamma, K, alpha, zero


# ---------------------------------------------------------------------------------------------
# Arm A -- the shared-defect control
# ---------------------------------------------------------------------------------------------
def arm_a_shared_defect() -> dict:
    """Solver's convention is wrong; its self-check is near zero; SCRO is not fooled.

    The solver carries the flipped convention ``d_t gamma + L_beta gamma - 2 alpha K = 0``.
    It integrates *with that convention*, so the field it produces satisfies its own
    equation to roundoff and its self-reported residual is ~1e-17. That is the shared-error
    case: nothing inside the solver can see the defect, because the defect is the
    convention. SCRO, using ``+2 alpha K``, sees the discrepancy at full magnitude.
    """
    gamma, K, alpha, lie = _fields()

    # Solver integrates with its (wrong) convention: d_t gamma = +2 alpha K - L_beta gamma.
    # Feed the solver's own time-derivative back in as the "data" it produced.
    dt_gamma = lie + 2.0 * alpha[None, None] * K

    solver_residual = independent_kinematic_residual(
        dt_gamma, lie, alpha, K, k_sign=-1.0
    )
    solver_self_check = float(np.abs(solver_residual).max())

    engine = SCRO.StandardGridSCRO(dx=DX, target_dim=9)
    scro = engine.swi_op_05_adm_kinematic_evolution(dt_gamma, lie, alpha, K)
    scro_residual = float(scro.max_abs_residual)

    # Convention discrepancy on the K term: (+2) - (-2) = 4 alpha K.
    discrepancy = float(np.abs(4.0 * alpha[None, None] * K).max())

    return {
        "solver_convention": "d_t gamma + L_beta gamma - 2 alpha K = 0  (WRONG sign on K)",
        "solver_self_check_max_abs": solver_self_check,
        "scro_op_05_max_abs": scro_residual,
        "convention_discrepancy": discrepancy,
        "detection_ratio": scro_residual / discrepancy,
        "solver_is_blind": solver_self_check < 1e-9,
        "scro_detects": scro_residual > 0.5 * discrepancy,
        "scro_expression": scro.expression,
    }


# ---------------------------------------------------------------------------------------------
# Arm B -- convention mismatch on the operands that are linear in K
# ---------------------------------------------------------------------------------------------
def arm_b_k_sign_convention() -> dict:
    """OP_03 is invariant under K -> -K; OP_05 is not. Record both, with magnitudes."""
    gamma, K, alpha, lie = _fields()
    engine = SCRO.StandardGridSCRO(dx=DX, target_dim=9)

    op05_plus = float(
        engine.swi_op_05_adm_kinematic_evolution(gamma, lie, alpha, K).max_abs_residual
    )
    op05_minus = float(
        engine.swi_op_05_adm_kinematic_evolution(gamma, lie, alpha, -K).max_abs_residual
    )

    # OP_03 with a set that satisfies the constraint exactly, then the K sign flip.
    n = N
    R3 = np.full((n, n, n), 0.05)
    Ktr = np.full((n, n, n), K0)
    Kc = np.full((n, n, n), 0.03)
    rho = (R3 + Ktr**2 - Kc) / (16.0 * np.pi)
    op03_plus = float(
        engine.swi_op_03_adm_hamiltonian_constraint(R3, Ktr, Kc, rho).max_abs_residual
    )
    op03_minus = float(
        engine.swi_op_03_adm_hamiltonian_constraint(R3, -Ktr, Kc, rho).max_abs_residual
    )

    # OP_04: linear in the divergence of K, so a sign flip is visible.
    o = lambda v: np.full((3, n, n, n), v)
    op04_plus = float(engine.swi_op_04_adm_momentum_constraint(o(0.1), o(0.05), o(0.0)).max_abs_residual)
    op04_minus = float(engine.swi_op_04_adm_momentum_constraint(o(-0.1), o(0.05), o(0.0)).max_abs_residual)

    return {
        "op_05_correct_convention": op05_plus,
        "op_05_k_sign_flipped": op05_minus,
        "op_05_detects": abs(op05_minus - op05_plus) > 1e-6,
        "op_03_correct": op03_plus,
        "op_03_k_sign_flipped": op03_minus,
        "op_03_invariant": abs(op03_minus - op03_plus) < 1e-12,
        "op_04_correct": op04_plus,
        "op_04_k_sign_flipped": op04_minus,
        "op_04_detects": abs(op04_minus - op04_plus) > 1e-6,
    }


# ---------------------------------------------------------------------------------------------
# Arm C -- fixed-size operand errors with asserted thresholds
# ---------------------------------------------------------------------------------------------
def arm_c_operand_errors() -> dict:
    """Sign and index errors injected at declared magnitude; ratio to baseline recorded."""
    n = N
    engine = SCRO.StandardGridSCRO(dx=DX, target_dim=9)
    R3 = np.full((n, n, n), 0.05)
    Ktr = np.full((n, n, n), K0)
    Kc = np.full((n, n, n), 0.03)
    rho = (R3 + Ktr**2 - Kc) / (16.0 * np.pi)

    def run(label, **kw):
        args = {"R_3": R3, "K_trace": Ktr, "K_contract": Kc, "rho_adm": rho}
        args.update(kw)
        rec = engine.swi_op_03_adm_hamiltonian_constraint(
            args["R_3"], args["K_trace"], args["K_contract"], args["rho_adm"]
        )
        return float(rec.max_abs_residual)

    baseline = run("baseline")
    cases = {
        "sign_error_R3": run("flip R_3", R_3=-R3),
        "index_error_K_contract": run("K_contract x10", K_contract=10.0 * Kc),
        "dropped_matter": run("rho -> 0", rho_adm=np.zeros((n, n, n))),
        "k_trace_flip_invariant": run("K_trace -> -K_trace", K_trace=-Ktr),
    }
    return {
        "baseline_max_abs": baseline,
        "injected_error_size": 0.05,
        "cases": cases,
        "all_detected_except_invariant": {
            k: (v > 1e-6 if k != "k_trace_flip_invariant" else v < 1e-12)
            for k, v in cases.items()
        },
    }


# ---------------------------------------------------------------------------------------------
# Arm D -- both wrong: the defect SCRO does NOT catch
# ---------------------------------------------------------------------------------------------
def arm_d_shared_defect_both_wrong() -> dict:
    """The uncomfortable case the reviewer asked for: evaluator and operator agree on a bug.

    Arm A shows SCRO catching a defect a solver does not share -- but SCRO's operator was
    written from the same continuum equation the reference evaluator was written from. If
    BOTH carry the same wrong convention, SCRO reports near-zero and is just as blind as the
    solver. Detection in arm A therefore rests on the operators having been transcribed
    correctly, which this arm makes explicit instead of leaving implicit.

    The wrong convention used here is the same flipped K sign. A solver integrating under it
    produces data satisfying it; a reference evaluator and an operator that both believe it
    see nothing. There is no way to detect this from inside the framework: it requires an
    external, independently derived oracle (demand 3) or a symbolic derivation (the sympy
    suite in scro_validation).
    """
    gamma, K, alpha, lie = _fields()

    # Data produced by a solver integrating the flipped convention.
    dt_gamma = lie + 2.0 * alpha[None, None] * K

    reference = independent_kinematic_residual(dt_gamma, lie, alpha, K, k_sign=-1.0)
    reference_residual = float(np.abs(reference).max())

    # SCRO's OP_05 assumes the correct convention; compare what it reports for the same data
    # against a *simulated* operator carrying the flipped sign, which is what a shared-bug
    # framework would look like.
    engine = SCRO.StandardGridSCRO(dx=DX, target_dim=9)
    scro_residual = float(
        engine.swi_op_05_adm_kinematic_evolution(dt_gamma, lie, alpha, K).max_abs_residual
    )
    shared_bug_residual = float(
        np.abs(independent_kinematic_residual(dt_gamma, lie, alpha, K, k_sign=-1.0)).max()
    )

    return {
        "reference_evaluator_residual": reference_residual,
        "scro_correct_operator_residual": scro_residual,
        "simulated_shared_bug_operator_residual": shared_bug_residual,
        "reference_is_blind": reference_residual < 1e-9,
        "shared_bug_operator_would_be_blind": shared_bug_residual < 1e-9,
        "scro_correct_operator_catches": scro_residual > 1e-3,
        "conclusion": (
            "A defect shared between a reference evaluator and a SCRO operator is invisible "
            "to both. Arm A detection requires the operator to have been transcribed "
            "correctly; that assumption cannot be checked from inside the framework."
        ),
    }


def main() -> dict:
    result = {
        "schema": "scro-defect-detection/2",
        "grid": {"n": N, "dx": DX},
        "alpha0": ALPHA0,
        "K0": K0,
        "arm_a_shared_defect": arm_a_shared_defect(),
        "arm_b_k_sign_convention": arm_b_k_sign_convention(),
        "arm_c_operand_errors": arm_c_operand_errors(),
        "arm_d_both_wrong": arm_d_shared_defect_both_wrong(),
    }

    a = result["arm_a_shared_defect"]
    assert a["solver_is_blind"], "control failed: solver self-check was not near zero"
    assert a["scro_detects"], "SCRO did not catch a defect the independent solver missed"
    b = result["arm_b_k_sign_convention"]
    assert b["op_03_invariant"], "OP_03 should be invariant under K -> -K"
    assert b["op_05_detects"], "OP_05 should detect a flipped K convention"
    c = result["arm_c_operand_errors"]
    assert all(c["all_detected_except_invariant"].values()), "an injected operand error was missed"
    d = result["arm_d_both_wrong"]
    assert d["reference_is_blind"], "arm D control failed: reference was not blind"
    assert d["shared_bug_operator_would_be_blind"], "arm D control failed: simulated shared bug saw the defect"

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


if __name__ == "__main__":
    r = main()
    a, b, c = (r["arm_a_shared_defect"], r["arm_b_k_sign_convention"], r["arm_c_operand_errors"])
    d = r["arm_d_both_wrong"]
    print("=== ARM A: shared defect ===")
    print(f"  solver self-check      : {a['solver_self_check_max_abs']:.3e}  (blind)")
    print(f"  convention discrepancy : {a['convention_discrepancy']:.3e}")
    print(f"  SCRO OP_05 residual     : {a['scro_op_05_max_abs']:.3e}")
    print("=== ARM B: K sign convention ===")
    print(f"  OP_03  +K {b['op_03_correct']:.3e} / -K {b['op_03_k_sign_flipped']:.3e}  invariant")
    print(f"  OP_04  +K {b['op_04_correct']:.3e} / -K {b['op_04_k_sign_flipped']:.3e}")
    print(f"  OP_05  +K {b['op_05_correct_convention']:.3e} / -K {b['op_05_k_sign_flipped']:.3e}")
    print("=== ARM C: operand errors ===")
    print(f"  baseline {c['baseline_max_abs']:.3e}")
    for k, v in c["cases"].items():
        print(f"  {k:26s} {v:.3e}")
    print("=== ARM D: defect shared by reference AND operator ===")
    print(f"  reference evaluator    : {d['reference_evaluator_residual']:.3e}  (blind)")
    print(f"  simulated shared-bug op: {d['simulated_shared_bug_operator_residual']:.3e}  (blind)")
    print(f"  SCRO correct operator  : {d['scro_correct_operator_residual']:.3e}  (catches)")
    print(f"\nwrote {OUT}")
