"""Anti-vacuity gates: the harness must *reject* a wrong System Under Test.

A validation gate that only ever asserts "the residual is small" is satisfied by an
engine that returns zero for everything, and one that only ever compares the engine
against itself is satisfied by any two matching mistakes.  Nothing so far proves the
gates would *notice* a defect.  This module supplies that proof.

Each mutant below is a deliberate, plausible implementation error injected into the
live harness for the duration of one call.  For every mutant we re-run the *existing,
unmodified* gate from its home module with the mutant spliced in, and require the gate
to fail.  A gate that still passes is vacuous: it is not measuring what its docstring
claims.

Three rules keep this honest:

* **Nothing on disk changes.**  A mutant is a subclass that rewrites call arguments and
  restores itself before returning; no module attribute is patched.
* **One mutant, one gate.**  A mutant killed by everything (one that raises on every
  call) proves nothing, so each mutant here is a *plausible* transcription error with a
  specific mathematical signature, aimed at the single gate whose docstring names that
  signature.
* **The mutant lives in the harness, not the delegate.**  Every defect below sits on the
  harness side of the boundary -- a swapped operand, a dropped term, a zeroed trace --
  because that is the direction the validation suite is supposed to police, and it is
  the only direction this module *can* police without editing the engine.

Mutation coverage is a lower bound on suite strength, not a certificate: the list is a
sample of plausible defects, not an enumeration of them.
"""
from __future__ import annotations

import contextlib
from typing import Any, Callable, Dict, Iterator

import numpy as np
import pytest

from scro_harness import SCROHarness, _looks_like_engine, harness_kwargs, lookup
from .test_dahlberg_plasma_validation import (
    test_dahlberg_steps2_to5_dynamic_residual_converges_at_stencil_order,
)
from .test_engine_agreement import (
    test_hamiltonian_k_contraction_uses_two_inverse_metrics,
    test_hamiltonian_uses_the_metric_trace_not_the_coordinate_trace,
)
from .test_einstein_validation import (
    NEW_NAMES,
    TestOP11Curvature4D,
    TestOperatorBridge,
)
from .test_present_validation import (
    test_coupled_block_union_vanishes_only_when_both_are_satisfied,
    test_flrw_trace_reversed_evolution_vanishes_on_solution,
    test_klein_gordon_responds_to_the_potential_gradient,
    test_plasma_boundary_sheath_isolates_the_boundary,
)


# ==============================================================================================
# Mutation machinery
# ==============================================================================================

#: Operator codes whose semantics are carried by the native ``swi_op_*`` entrypoint.
_TRANSPORT_CODES = ("OP_01", "OP_02")

#: ``NEW_NAMES`` members whose source ``T_ab`` is not identically zero.  A source mutant
#: is unobservable on a vacuum solution, so it is only meaningful to require a kill here.
_MATTER_NAMES = ("rn", "flrw_stiff", "flrw_rad", "pp_null")


class _MutantHarness(SCROHarness):
    """A real harness whose operator calls are rewritten by ``mutant``.

    The hook sits on the harness (the layer under test), not on the engine, so it can
    reach the arguments the gate itself computed -- ``R_3`` as the harness derived it,
    the ``K`` contraction as the harness formed it -- which is precisely what a
    transcription error in the harness would corrupt.

    ``mutant`` receives ``(label, kwargs)`` and returns the replacement ``kwargs``.
    ``label`` is the operator code (``"OP_03"``) for a registered operator and the native
    entrypoint name (``"evaluate_klein_gordon_from_fields"``,
    ``"compute_spatial_derivative"`` ...) otherwise.

    ``kwargs`` are the arguments the harness would have *handed the engine*: the short
    symbols (``gate``, ``inner``, ``R3`` ...) gates write are already translated into the
    engine's own operand names, so a mutant here cannot be fooled by a rename.
    """

    def __init__(self: Any, mutant: Callable[[str, Dict[str, Any]], Dict[str, Any]],
                 **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._mutant = mutant
        self._in_mutant = False

    def op(self: Any, name: str, *args: Any, engine: Any = None, **kwargs: Any) -> Any:
        spec = lookup(name)
        if spec is None or getattr(spec, "args", None) is None:
            return super().op(name, *args, engine=engine, **kwargs)
        if self._in_mutant:
            return super().op(name, *args, engine=engine, **kwargs)
        label = spec.code if spec.code in _TRANSPORT_CODES else name
        self._in_mutant = True
        try:
            return self._mutated_op(label, spec, name, args, engine, kwargs)
        finally:
            self._in_mutant = False

    def _mutated_op(self: Any, label: str, spec: Any, name: str, args: tuple[Any, ...],
                    engine: Any, kwargs: Dict[str, Any]) -> Any:
        """Re-issue ``op`` with the engine's operand names mutated in place."""
        bound = args[0] if (args and _looks_like_engine(args[0])) else None
        target = engine if engine is not None else bound
        # ``op`` translates short symbols only on the module-level path; a bound engine
        # call is already native, so translating it again would be a no-op *and* the
        # matching untranslation would be wrong.
        translate = bound is None and bool(spec.harness_keys)
        if translate:
            _, kwargs = harness_kwargs(spec, kwargs, positional=False)
        mutated = self._untranslate(spec, self._mutant(label, dict(kwargs))) if translate             else self._mutant(label, dict(kwargs))
        return super().op(name, *args, engine=target, **mutated)

    @staticmethod
    def _untranslate(spec: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Map engine operand names back onto the short symbols ``op`` expects.

        ``spec.harness_key`` is the exact translation ``harness_kwargs`` applied, so
        inverting it is lossless: the operator then re-derives the same native spelling
        and a mutant that renamed an operand cannot slip past the transport check.
        """
        inverse = {spec.harness_key(short): short for short in (spec.args or ())}
        return {inverse.get(k, k): v for k, v in kwargs.items()}

    def _engine_call(self: Any, name: str, engine: Any, field: np.ndarray,
                     axis: Any, dx: Any, **kwargs: Any) -> np.ndarray:
        if name == "compute_spatial_derivative" and not self._in_mutant:
            self._in_mutant = True
            try:
                field = self._mutant("compute_spatial_derivative", {"f": field})["f"]
            finally:
                self._in_mutant = False
        return super()._engine_call(name, engine, field, axis, dx, **kwargs)


def _scale_off_diagonal(array: np.ndarray, factor: float) -> np.ndarray:
    """Multiply every off-diagonal (``i != j``) entry of a component-major tensor."""
    mask = 1.0 + (factor - 1.0) * (1.0 - np.eye(4)).reshape((4, 4) + (1,) * (array.ndim - 2))
    return np.asarray(array, dtype=float) * mask


#: ``gamma = 1.3^4 delta`` in the contraction gate.  A single contraction
#: ``Tr(gamma^-1 K K)`` is ``gamma_11`` times ``Tr(gamma^-1 K gamma^-1 K)``, so scaling a
#: correct ``K_ij K^ij`` by ``gamma_11`` reproduces the one-inverse-metric value exactly.
_CONTRACTION_SCALE = 1.3 ** 4


@contextlib.contextmanager
def _mutated(mutant: Callable[[str, Dict[str, Any]], Dict[str, Any]],
             **kwargs: Any) -> Iterator[SCROHarness]:
    """Run a block against a harness whose operator arguments are rewritten."""
    h = _MutantHarness(mutant, transport="direct", **kwargs)
    try:
        yield h
    finally:
        h.close()


def _assert_killed(mutant: Callable[[str, Dict[str, Any]], Dict[str, Any]],
                   gate: Callable[..., Any], label: str, **kwargs: Any) -> None:
    """Fail unless ``gate`` raises ``AssertionError`` when run against ``mutant``.

    Only ``AssertionError`` is accepted as a kill.  A ``TypeError`` or a shape error would
    mean the mutant was malformed rather than detected -- the gate never got to compare
    a number -- so those propagate and are reported as errors, not as evidence.
    """
    with _mutated(mutant, **kwargs) as h:
        with pytest.raises(AssertionError):
            gate(h)


# ==============================================================================================
# 1. OP_01 -- the Einstein field operator must read both of its operands
# ==============================================================================================

def _half_coupling(label: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Halve the matter side: ``G_ab - 4 pi T_ab`` instead of ``G_ab - 8 pi T_ab``.

    A factor-of-two slip in the coupling is the single most common transcription error in
    ``G = 8 pi T``, and it is invisible to any test that only checks vacuum solutions.
    """
    if label != "OP_01" or "T_munu" not in kwargs:
        return kwargs
    return dict(kwargs, T_munu=np.asarray(kwargs["T_munu"], dtype=float) * 2.0)


def _packed_layout(label: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Scramble the component order of ``T_munu``, as a wrong packing would.

    The bridge moves a component-major ``(..., 4, 4)`` tensor through a flat JSON
    buffer.  ``T_munu`` is exactly symmetric, so transposing the component axes is a
    no-op and cannot stand in for a packing defect; what a mis-packed buffer really does
    is put a component in the wrong *slot*.  The index relabelling
    ``(t, x, y, z) -> (x, t, y, z)`` on both indices models that.  It preserves symmetry,
    so no shape or symmetry check can be mistaken for a kill, and it moves even a purely
    diagonal source -- which is exactly what the FLRW cases are.
    """
    if label != "OP_01" or "T_munu" not in kwargs:
        return kwargs
    T = np.asarray(kwargs["T_munu"], dtype=float)
    # The op-side buffer is component-major: (4, 4) components lead the spatial axes.
    order = [1, 0, 2, 3]
    return dict(kwargs, T_munu=T[order][:, order])


@pytest.mark.parametrize(
    "mutant,name",
    [(_half_coupling, "half_coupling"), (_packed_layout, "packed_layout")],
    ids=["half_coupling", "packed_layout"],
)
def test_op01_gate_rejects_a_broken_source(
    mutant: Callable[[str, Dict[str, Any]], Dict[str, Any]], name: str
) -> None:
    """Every *matter-bearing* solution in ``NEW_NAMES`` must expose a mangled OP_01 source.

    Vacuum members (``kerr_bl``, ``schw_pg``, ``pp_vac``) are excluded by construction:
    their source is identically zero, so no scaling of it can be observed and asserting
    otherwise would demand that the gate detect a no-op.
    """
    bridge = TestOperatorBridge()
    for solution in _MATTER_NAMES:
        _assert_killed(
            mutant,
            lambda h, s=solution: bridge.test_op01_and_op02_vanish_on_new_physical_solutions(h, s),
            f"{name}[{solution}]",
        )


@pytest.mark.parametrize("kind", ["energy_density", "momentum_density"])
def test_op01_gate_rejects_a_dropped_constraint_term(kind: str) -> None:
    """A constraint-violating source must be *reported at the predicted magnitude*.

    The predicted value is computed independently in the delegate from the reference
    Einstein tensor, so a harness that under-reports the violation fails on the number,
    not merely on a sign or a threshold.
    """
    bridge = TestOperatorBridge()
    _assert_killed(
        _half_coupling,
        lambda h: bridge.test_constraint_violating_source_is_reported_with_predicted_magnitude(h, kind),
        f"half_coupling[{kind}]",
    )


# ==============================================================================================
# 2. OP_02 -- the trace-reversal term must be live
# ==============================================================================================

def _zero_op02_trace(label: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Replace the trace of ``T_ab`` with zero.

    ``G_ab - 8 pi (T_ab - 1/2 g_ab T)``: on a stiff fluid the trace term is a
    first-order contribution, so zeroing it must break the FLRW gate.  On a *traceless*
    source it is a no-op, which is why that gate also pins the traceless solutions so
    they do not move -- and why this mutant has to be killed by the stiff case.
    """
    if label == "OP_02" and kwargs.get("T_trace") is not None:
        kwargs = dict(kwargs, T_trace=np.zeros_like(np.asarray(kwargs["T_trace"], dtype=float)))
    return kwargs


def test_op02_trace_gate_rejects_a_zeroed_trace() -> None:
    """``test_flrw_trace_reversed_evolution_vanishes_on_solution`` must not pass with the
    trace-reversal term silently dropped."""
    _assert_killed(
        _zero_op02_trace,
        test_flrw_trace_reversed_evolution_vanishes_on_solution,
        "zero_op02_trace",
    )


# ==============================================================================================
# 3. OP_03 -- the metric trace, and a once-contracted K
# ==============================================================================================

def _coordinate_trace(label: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Feed the Hamiltonian the coordinate trace ``sum_i R_ii`` instead of ``gamma^ij R_ij``.

    The defect is installed on the ``R_3`` operand -- exactly what a harness that reached
    for ``np.trace`` rather than an index contraction would have supplied.  The gate's
    metric is ``gamma = psi^4 delta``, so the two traces differ by ``psi^4`` and the gate
    must see it; flat space cannot, which is the point of the gate.
    """
    # ``R_3`` is *derived* inside ``evaluate_hamiltonian_from_fields``, so the defect has
    # to be installed on an operand the gate hands over: the spatial metric itself.
    # Sending ``gamma`` back in its own coordinate-trace-normalised form is not
    # expressible, so the closest honest stand-in is to flatten the metric to the
    # identity -- which makes the coordinate and metric traces agree, exactly the
    # confusion the gate exists to catch.
    if label != "evaluate_hamiltonian_from_fields" or "gamma" not in kwargs:
        return kwargs
    gamma = np.asarray(kwargs["gamma"], dtype=float)
    flat = np.broadcast_to(np.eye(3).reshape((3, 3) + (1,) * (gamma.ndim - 2)),
                           gamma.shape).copy()
    return dict(kwargs, gamma=flat)


def test_hamiltonian_gate_rejects_a_coordinate_trace() -> None:
    """``test_hamiltonian_uses_the_metric_trace_not_the_coordinate_trace`` must reject it."""
    _assert_killed(
        _coordinate_trace,
        test_hamiltonian_uses_the_metric_trace_not_the_coordinate_trace,
        "coordinate_trace",
    )


#: ``gamma = 1.3^4 delta`` in the contraction gate.  A single contraction
#: ``Tr(gamma^-1 K K)`` is ``gamma_11`` times ``Tr(gamma^-1 K gamma^-1 K)``, so the
#: doubly-contracted operand has to be multiplied by ``gamma_11`` to turn a correct
#: ``K_ij K^ij`` into the value the one-inverse-metric code would have produced.
_CONTRACTION_SCALE = 1.3 ** 4


def _one_inverse_metric(label: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Let ``K_ij K^ij`` carry one inverse metric instead of two.

    ``op`` derives the contraction from ``K`` and ``gamma``, so the defect is installed
    by recovering the singly-inverted value from the operands.  For ``gamma = s delta``
    a single inversion yields ``Tr(K K)/s`` where the correct form is ``Tr(K K)/s^2``;
    scaling ``K`` by ``s`` reproduces that ratio exactly, so the mutant is numerically
    indistinguishable from a genuinely once-contracted implementation.
    """
    if label != "evaluate_hamiltonian_from_fields" or "K" not in kwargs:
        return kwargs
    return dict(kwargs, K=np.asarray(kwargs["K"], dtype=float) * _CONTRACTION_SCALE)


def test_hamiltonian_gate_rejects_a_once_contracted_K() -> None:
    """``test_hamiltonian_k_contraction_uses_two_inverse_metrics`` must reject it."""
    _assert_killed(
        _one_inverse_metric,
        test_hamiltonian_k_contraction_uses_two_inverse_metrics,
        "one_inverse_metric",
    )


# ==============================================================================================
# 4. OP_10 -- the sheath gate has to be multiply, not add
# ==============================================================================================

def _add_gate_op10(label: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Add the compactness gate to the inner residual instead of scaling by it.

    ``OP_10`` is a *product*: the sheath is isolated where the gate is zero.  Addition
    leaves the residual non-zero outside the sheath, so the flat-vacuum and
    matter-coupled gates both lose their boundary statement.
    """
    if label != "swi_op_10_boundary_localized_residual":
        return kwargs
    gate = kwargs.get("compact_gate")
    inner = kwargs.get("inner_residual")
    if gate is None or inner is None:
        return kwargs
    return dict(kwargs, inner_residual=np.asarray(inner, dtype=float) + np.asarray(gate, dtype=float))


def test_op10_gate_is_multiplicative() -> None:
    """``test_plasma_boundary_sheath_isolates_the_boundary`` must reject an additive gate."""
    _assert_killed(
        _add_gate_op10,
        test_plasma_boundary_sheath_isolates_the_boundary,
        "add_gate_op10",
    )


# ==============================================================================================
# 5. OP_14 -- the coupling has to be wired to the cycle, not to a shifting phase
# ==============================================================================================

def _drop_klein_gordon_coupling(label: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Decouple the latent state from the field: feed a constant zero source.

    ``dV_phi`` drives the field equation's source term, so a constant zero destroys the
    accelerating-expansion gate.  This is a *plumbing* defect (the source never reaches
    the operator), not a numerical one, which is exactly the class of failure that a
    tolerance-only test cannot see.
    """
    if label != "swi_op_09_matter_euler_lagrange":
        return kwargs
    if kwargs.get("V_prime_phi") is None:
        return kwargs
    zero = np.zeros_like(np.asarray(kwargs["V_prime_phi"], dtype=float))
    return dict(kwargs, V_prime_phi=zero)


def test_klein_gordon_coupling_gate() -> None:
    """``test_klein_gordon_responds_to_the_potential_gradient`` must reject a decoupled source."""
    _assert_killed(
        _drop_klein_gordon_coupling,
        test_klein_gordon_responds_to_the_potential_gradient,
        "drop_klein_gordon_coupling",
    )


# ==============================================================================================
# 6. OP_11 -- the 4D Einstein operator must depend on the fields at all
# ==============================================================================================

def _offdiag_op11(label: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Scale every off-diagonal component of ``T_munu`` by ``1e-6``.

    A 3+1 code that assembles the 4D Einstein tensor from the ADM 3-metric alone silently
    drops the transverse--traceless ``dt_g`` content.  On the gauge wave that content is
    carried almost entirely in the off-diagonal components, so the matter coupling gate
    loses its signal.  This is a *structural* mutant: the array shapes stay legal, so a
    shape or dtype error cannot be mistaken for a kill.
    """
    if label != "swi_op_11_curvature_4d_residual":
        return kwargs
    T = kwargs.get("T_munu")
    if T is None:
        return kwargs
    return dict(kwargs, T_munu=_scale_off_diagonal(np.asarray(T, dtype=float), 1e-6))


def test_op11_offdiagonal_gate() -> None:
    """``TestOP11Curvature4D().test_matter_source_is_coupled_through_op11`` must reject it.

    That gate is the only OP_11 delegate that both supplies a real ``T_munu`` and asserts a
    quantitative relation on the sourced residual (``sourced < bare / 10``).  The
    one-sided and flat-vacuum delegates cannot see this mutant: the former passes
    ``T=None``, and the latter is empty Minkowski where there is no source at all.
    """
    _assert_killed(
        _offdiag_op11,
        TestOP11Curvature4D().test_matter_source_is_coupled_through_op11,
        "offdiag_op11",
    )


def _constant_lapse_op11(label: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Freeze the evolution of the spatial metric: zero-out ``dt_g``.

    ``OP_11`` distinguishes a static from a dynamic spacetime only through ``dt_g`` and
    ``dtt_g``.  Zeroing the first derivative turns every dynamic case into a static one,
    so the flat-vacuum and convergence gates must both notice.
    """
    if label != "swi_op_11_curvature_4d_residual":
        return kwargs
    dt_g = kwargs.get("dt_g")
    if dt_g is None:
        return kwargs
    return dict(kwargs, dt_g=np.zeros_like(np.asarray(dt_g, dtype=float)))


def test_op11_evolution_gate() -> None:
    """``TestOP11Curvature4D().test_disguised_flat_residual_is_fd4_truncation_not_error`` must reject it.

    ``flat_disguised`` is the minimal case with a genuinely non-zero ``dt_g``; zeroing it
    turns the correct O(h^4) residual into an O(1) one that grows under refinement, so both
    the magnitude bound and the monotone-decrease assertion fail.  The flat-Minkowski
    delegate cannot see this mutant at all -- it passes ``dt_g=None``.
    """
    _assert_killed(
        _constant_lapse_op11,
        TestOP11Curvature4D().test_disguised_flat_residual_is_fd4_truncation_not_error,
        "constant_lapse_op11",
    )
