"""Unified SCRO harness: operator registry, array helpers and transport.

This is the single front door for every layer that talks to the System Under
Test -- ``scro_harness``, the flat interface (``server/scro_flat_interface.py``)
and the ``libscro`` image behind them.

Layout (one module, three sections, no internal imports):

1. **Array helpers** -- oracle-free NumPy utilities (``to_component_major``,
   ``inverse_metric``, ``observed_order``, ``pretorius_q``, ``interior_slice``).
2. **Operator registry** -- the declarative source of truth mapping a canonical
   operator code (``OP_01`` ... ``OP_14``) onto the native method name and the
   keys that method takes.  Plumbing only, no mathematics.
3. **Transport** -- ``SCROHarness`` (dual direct/flat transport plus a
   ``RequirementLedger``), ``Requirement``, ``RequirementLedger`` and the
   scheme-normalisation helpers.

Golden Architectural Rule
-------------------------
``SCROHarness`` wraps **only** the System Under Test.  No independent
mathematical derivation (SymPy ``Pipeline``, ``exact_conformal_ricci``, the RK4
TOV integrator, ``_dynamic_wave_residuals`` ...) may live here: those stay
local to the validation suite that owns them.

Two key conventions live side by side in the registry:

``args``
    Short physics symbols (``G``, ``T``, ``gamma``, ``K_tr`` ...).  This is the
    canonical spelling that new code should use.
``harness_keys``
    The historical ``scro_harness`` parameter names (``G_munu``, ``T_munu``,
    ``gamma_ij`` ...).  These remain accepted forever so that
    ``test_historical_validation.py`` never has to change.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# ``scro_harness`` may live next to this file (self-contained ScroGraphQL bundle) or
# at the package root one level above ``server/`` (repo layout).  Prefer the same dir.
_HERE_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_HERE_DIR)
_SCRO_DIR = _HERE_DIR if os.path.exists(os.path.join(_HERE_DIR, "scro_harness.py")) else _PARENT_DIR
if _SCRO_DIR not in sys.path:
    sys.path.insert(0, _SCRO_DIR)

import scro_harness as _H  # noqa: E402


# ==================================================================================================
# 1. Oracle-free array helpers
# ==================================================================================================

__all__ = [
    # array helpers
    "to_component_major",
    "inverse_metric",
    "contract",
    "observed_order",
    "pretorius_q",
    "interior_slice",
    # registry
    "OpSpec",
    "ANY_ENGINE",
    "OPERATOR_REGISTRY",
    "OPERATOR_NAMES",
    "FIELD_ENTRYPOINTS",
    "CLASSICAL_WRAPPERS",
    "OPERATION_SPECS",
    "KEY_ALIASES",
    "GRID_ALIASES",
    "SCHEME_ALIASES",
    "SCHEME_LABEL",
    "REQUIRED_OPERATORS",
    "REQUIRED_SCHEMES",
    "REQUIRED_BOUNDARIES",
    "canonical_code",
    "canonical_key",
    "canonical_kwargs",
    "harness_kwargs",
    "lookup",
    "resolve_name",
    "positional_specs",
    # transport
    "SCROHarness",
    "Requirement",
    "RequirementLedger",
    "FlatTransportUnsupported",
    "normalize_scheme",
]


def to_component_major(a: Any, dim: int = 4) -> np.ndarray:
    """Return a ``(d, d, *spatial)`` tensor from either axis convention.

    Accepts ``(d, d, *spatial)`` unchanged (a copy is *not* made) and flips a
    trailing ``(*spatial, d, d)`` layout, which is what the SymPy pipeline emits.

    Layout is decided by ``dim`` rather than by shape, because on a cubic grid
    ``(8, 8, 8, 4, 4)`` and ``(4, 4, 8, 8, 8)`` are equally square and shape alone
    cannot tell the tensor axes from the spatial ones.
    """
    arr = np.asarray(a, dtype=float)
    if arr.ndim < 2:
        raise ValueError(f"expected a rank-2+ tensor, got shape {arr.shape}")
    if arr.shape[-2:] == (dim, dim) and arr.shape[:2] != (dim, dim):
        return np.moveaxis(arr, (-2, -1), (0, 1))
    if arr.shape[:2] == (dim, dim):
        if arr.shape[-2:] == (dim, dim):
            raise ValueError(
                f"ambiguous tensor layout {arr.shape}: both leading and trailing axes are "
                f"({dim}, {dim})"
            )
        return arr
    raise ValueError(f"cannot infer tensor axes from shape {arr.shape}")


def inverse_metric(g: Any) -> np.ndarray:
    """Batched inverse of a component-major ``(d, d, *spatial)`` metric."""
    arr = np.asarray(g, dtype=float)
    # ``moveaxis`` is its own inverse, so the same permutation both puts the
    # tensor indices last (for ``linalg.inv``) and brings them back.
    perm = np.moveaxis(arr, (0, 1), (-2, -1))
    return np.moveaxis(np.linalg.inv(perm), (-2, -1), (0, 1))


def contract(g_inv: Any, t: Any) -> np.ndarray:
    """Fully contract ``g^{ij} T_{ij}`` down to the spatial grid."""
    gi = np.asarray(g_inv, dtype=float)
    tt = np.asarray(t, dtype=float)
    return np.einsum("ij...,ij...->...", gi, tt)


def observed_order(coarse: float, fine: float, ratio: float = 2.0) -> float:
    """Convergence order from a two-grid refinement by ``ratio``."""
    coarse = float(coarse)
    fine = float(fine)
    if fine <= 0.0 or coarse <= 0.0 or ratio <= 1.0:
        return float("nan")
    return float(np.log(coarse / fine) / np.log(ratio))


def pretorius_q(r_h: float, r_2h: float) -> float:
    """Pretorius convergence factor ``Q_R = log2(||R_2h|| / ||R_h||)``.

    Pretorius (2005) Eq. (63); approaches the formal order for a clean
    refinement sequence.  Non-positive residuals make the ratio meaningless.
    """
    r_h, r_2h = float(r_h), float(r_2h)
    if r_h <= 0.0 or r_2h <= 0.0:
        return float("nan")
    return float(np.log2(r_2h / r_h))


def interior_slice(
    arr: Any, edge: int | Sequence[int] = 4, spatial_axes: int = 3
) -> np.ndarray:
    """Trim ``edge`` points off the trailing ``spatial_axes`` axes only.

    Component axes (``(3, 3, ...)``, ``(4, 4, ...)``) are never touched, so a
    tensor can be passed straight in.  An axis too short to trim survives whole.
    """
    values = np.asarray(arr, dtype=float)
    if values.ndim < spatial_axes:
        raise ValueError(
            f"rank-{values.ndim} array cannot have {spatial_axes} trailing spatial axes"
        )
    edges = (edge,) * spatial_axes if isinstance(edge, int) else tuple(edge)
    if len(edges) != spatial_axes:
        raise ValueError(f"edge spec {edges} does not match {spatial_axes} spatial axes")
    start = values.ndim - spatial_axes
    slices = tuple(
        slice(int(e), -int(e))
        if int(e) > 0 and values.shape[start + i] > 2 * int(e)
        else slice(None)
        for i, e in enumerate(edges)
    )
    return values[(Ellipsis,) + slices]


# ==================================================================================================
# 2. Operator registry (single declarative source of truth)
# ==================================================================================================

#: Sentinel meaning "accept whatever positional/keyword arguments the operator takes".
ANY_ENGINE = ("*",)


@dataclass(frozen=True)
class OpSpec:
    """One row of the operator surface.

    ``code``
        Canonical short code, e.g. ``"OP_11"``.
    ``method``
        Native method name on the engine (``on_engine=True``) or on
        ``scro_harness`` (``on_engine=False``).
    ``args``
        Canonical short key names, in positional call order.
    ``harness_keys``
        Historical ``scro_harness`` parameter names, in positional call order.
        Must be the same length as ``args``.
    ``on_engine``
        ``True`` -> ``engine.<method>(...)``; ``False`` -> ``harness.<method>(engine, ...)``.
    ``wrapper``
        Optional classical alias exported by ``scro_harness``.
    ``required``
        Positional keys that must be supplied.  ``None`` means "all of ``args``"
        (or, when ``args`` is :data:`ANY_ENGINE`, no static requirement).
    ``optional``
        Extra keyword keys accepted after the positional ones.
    ``kind``
        ``"op"`` for the SWI operators, ``"field"`` for raw-field entrypoints,
        ``"wrapper"`` for the classical aliases.
    ``note``
        Free-form provenance note, surfaced in requirement reports.
    """

    code: str
    method: str
    args: Tuple[str, ...]
    harness_keys: Tuple[str, ...]
    on_engine: bool = True
    wrapper: Optional[str] = None
    required: Optional[Tuple[str, ...]] = None
    optional: Tuple[str, ...] = ()
    kind: str = "op"
    note: str = ""

    def __post_init__(self) -> None:
        if self.args == ANY_ENGINE:
            return
        if len(self.args) != len(self.harness_keys):
            raise ValueError(
                f"{self.code}: args ({len(self.args)}) and harness_keys "
                f"({len(self.harness_keys)}) must have equal length"
            )

    @property
    def positional(self) -> Tuple[str, ...]:
        """Positional keys in call order (``ANY_ENGINE`` when unconstrained)."""
        return self.args

    @property
    def mandatory(self) -> Tuple[str, ...]:
        if self.required is not None:
            return self.required
        return tuple(k for k in self.args if k != "*")

    def harness_key(self, short: str) -> str:
        """Historical harness key for one of *this spec's* short symbols.

        Resolution is per-spec because short symbols are not globally unique:
        ``g`` is ``g_munu`` in :data:`OP_11` but ``g_alphabeta`` in :data:`OP_02`.
        """
        pinned = _HARNESS_KEY_OVERRIDES.get((self.method, short))
        if pinned is not None:
            return pinned
        try:
            return self.harness_keys[self.args.index(short)]
        except ValueError:
            return short

    @property
    def flat_required(self) -> Tuple[str, ...]:
        """Historical harness keys that ``scro_flat_call`` insists on."""
        if self.args == ANY_ENGINE:
            return ()
        if self.required is not None:
            return tuple(self.harness_key(k) for k in self.required)
        return tuple(self.harness_keys)

    @property
    def flat_optional(self) -> Tuple[str, ...]:
        if self.optional:
            return self.optional
        common = ("engine", "engine_id", "scheme", "dx")
        if self.kind == "op":
            return common
        return _flat_optional(self)

    def spec_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "method": self.method,
            "args": list(self.args),
            "harness_keys": list(self.harness_keys),
            "on_engine": self.on_engine,
            "wrapper": self.wrapper,
            "required": None if self.required is None else list(self.required),
            "optional": list(self.optional),
            "kind": self.kind,
            "note": self.note,
        }


_ADM_EXT_ARGS = (
    "dt_K", "lie_K", "DD_alpha", "alpha", "Ric3", "K_sq",
    "K_tr", "K", "S", "gamma", "S_tr", "rho",
)
_ADM_EXT_KEYS = (
    "dt_K_ij", "lie_beta_K_ij", "D_cov_ij_alpha", "alpha", "R_ij", "K_sq_ij",
    "K_trace", "K_ij", "S_ij", "gamma_ij", "S_trace", "rho_adm",
)

_CURV4D_OPTIONAL = ("dt_g", "dtt_g", "boundary", "method", "spacings")

_OPERATORS: Tuple[OpSpec, ...] = (
    OpSpec("OP_01", "swi_op_01_einstein_field", ("G", "T"), ("G_munu", "T_munu"),
           wrapper="evaluate_einstein_matter_coupling"),
    OpSpec("OP_02", "swi_op_02_trace_reversed_ricci", ("Ric", "T", "g", "T_tr"),
           ("R_alphabeta", "T_alphabeta", "g_alphabeta", "T_trace"),
           wrapper="evaluate_flrw_trace_reversed_evolution"),
    OpSpec("OP_03", "swi_op_03_adm_hamiltonian_constraint",
           ("R3", "K_tr", "K_sq", "rho"), ("R_3", "K_trace", "K_contract", "rho_adm")),
    OpSpec("OP_04", "swi_op_04_adm_momentum_constraint",
           ("div_K", "grad_K", "j"), ("div_K_i", "grad_K_i", "j_adm_i")),
    OpSpec("OP_05", "swi_op_05_adm_kinematic_evolution",
           ("dt_gamma", "lie_gamma", "alpha", "K"),
           ("dt_gamma_ij", "lie_beta_gamma_ij", "alpha", "K_ij")),
    OpSpec("OP_06", "swi_op_06_adm_extrinsic_evolution", _ADM_EXT_ARGS, _ADM_EXT_KEYS),
    OpSpec("OP_07", "swi_op_07_stress_energy_conservation", ("div_T",), ("cov_div_T_nu",)),
    OpSpec("OP_08", "swi_op_08_z4_auxiliary_constraint", ("Z4",), ("Z4_vector",)),
    OpSpec("OP_09", "swi_op_09_matter_euler_lagrange", ("box_phi", "dV_phi"),
           ("box_phi", "V_prime_phi")),
    OpSpec("OP_10", "swi_op_10_boundary_localized_residual", ("gate", "inner"),
           ("compact_gate", "inner_residual")),
    OpSpec("OP_11", "swi_op_11_curvature_4d_residual", ("g", "T"), ("g_munu", "T_munu"),
           required=("g",), optional=_CURV4D_OPTIONAL,
           wrapper="evaluate_einstein_4d_from_metric",
           note="per-engine stencil dispatch is resolved natively inside libscro"),
    OpSpec("OP_14", "swi_op_coupled_adm_block_union", ("kin", "ext"),
           ("res_kinematic_sym", "res_extrinsic_sym")),
)

OPERATOR_REGISTRY: Dict[str, OpSpec] = {spec.code: spec for spec in _OPERATORS}

#: Differential / curvature tools and raw-field entrypoints.
#: ``args`` names the leading positional keys; ``optional`` names the tail.
_FIELDS: Tuple[OpSpec, ...] = (
    OpSpec("compute_spatial_derivative", "compute_spatial_derivative", ("f", "axis", "dx"),
           ("f", "axis", "dx"), required=("f",), optional=("axis", "dx", "op_dx")),
    OpSpec("compute_second_derivative", "compute_second_derivative", ("f", "axis", "dx"),
           ("f", "axis", "dx"), required=("f",), optional=("axis", "dx", "op_dx")),
    OpSpec("christoffel_symbols", "christoffel_symbols", ("gamma", "dx"), ("gamma_ij", "dx"),
           required=("gamma",), optional=("dx", "op_dx")),
    OpSpec("ricci_tensor", "ricci_tensor", ("gamma", "dx"), ("gamma_ij", "dx"),
           required=("gamma",), optional=("dx", "op_dx")),
    OpSpec("covariant_divergence_mixed", "covariant_divergence_mixed", ("T", "gamma", "dx"),
           ("T", "gamma_ij", "dx"), required=("T", "gamma"), optional=("dx", "op_dx")),
    OpSpec("lapse_hessian", "lapse_hessian", ("alpha", "gamma", "dx"), ("alpha", "gamma_ij", "dx"),
           required=("alpha", "gamma"), optional=("dx", "op_dx")),
    OpSpec("evaluate_hamiltonian_from_fields", "evaluate_hamiltonian_from_fields",
           ("gamma", "K", "rho"), ("gamma", "K", "rho_adm"),
           on_engine=False, required=("gamma", "K"), optional=("rho",), kind="field"),
    OpSpec("evaluate_momentum_from_fields", "evaluate_momentum_from_fields",
           ("gamma", "K", "j"), ("gamma", "K", "j_adm"),
           on_engine=False, required=("gamma", "K"), optional=("j",), kind="field"),
    OpSpec("evaluate_adm_system_from_fields", "evaluate_adm_system_from_fields",
           ("gamma", "K", "alpha", "rho"), ("gamma", "K", "alpha", "rho_adm"),
           on_engine=False, required=("gamma", "K", "alpha"), optional=("rho",), kind="field"),
    OpSpec("evaluate_klein_gordon_from_fields", "evaluate_klein_gordon_from_fields",
           ("phi",), ("phi",), on_engine=False,
           optional=("dV_phi", "gamma", "dt2_phi"), kind="field"),
    OpSpec("evaluate_maxwell_plasma_boundary_from_fields",
           "evaluate_maxwell_plasma_boundary_from_fields", ("E", "B", "J"), ("E", "B", "J"),
           on_engine=False, optional=("gate",), kind="field"),
    OpSpec("evaluate_einstein_4d_from_metric", "evaluate_einstein_4d_from_metric",
           ("g", "T"), ("g_munu", "T_munu"), on_engine=False,
           required=("g",), optional=_CURV4D_OPTIONAL, kind="field",
           note="classical wrapper around OP_11"),
    OpSpec("evaluate_schwarzschild_static_slice", "evaluate_schwarzschild_static_slice",
           ("R3", "M_source"), ("R_3_static", "M_source"), on_engine=False,
           required=("R3", "M_source"), kind="field"),
    OpSpec("evaluate_maxwell_plasma_stress_divergence",
           "evaluate_maxwell_plasma_stress_divergence", ("div_T",), ("lorentz_force_div",),
           on_engine=False, required=("div_T",), kind="field"),
    OpSpec("evaluate_teukolsky_linearized_gravitational_wave",
           "evaluate_teukolsky_linearized_gravitational_wave",
           ("box_phi", "dV_phi"), ("box_h_plus", "T_wave_source"), on_engine=False,
           required=("box_phi", "dV_phi"), kind="field"),
)

FIELD_ENTRYPOINTS: Dict[str, OpSpec] = {spec.code: spec for spec in _FIELDS}

#: Classical ``scro_harness`` wrappers that are *not* 1:1 with an operator code.
CLASSICAL_WRAPPERS: Dict[str, Tuple[str, ...]] = {
    "evaluate_einstein_vacuum_field": ("G_munu",),
    "evaluate_adm_vacuum_hamiltonian": ("R_3", "K_trace", "K_contract"),
    "evaluate_adm_matter_hamiltonian": ("R_3", "K_trace", "K_contract", "rho_adm"),
    "evaluate_adm_shift_momentum_constraint": ("div_K_i", "grad_K_i", "j_adm_i"),
    "evaluate_spatial_metric_kinematics": ("dt_gamma_ij", "lie_beta_gamma_ij", "alpha", "K_ij"),
    "evaluate_extrinsic_curvature_hyperbolic_step": _ADM_EXT_KEYS,
    "evaluate_relativistic_fluid_stress_conservation": ("cov_div_T_nu",),
    "evaluate_z4_hyperbolic_constraint_damping": ("Z4_vector",),
    "evaluate_scalar_inflaton_field": ("box_phi", "V_prime_phi"),
    "evaluate_plasma_boundary_sheath_consistency": ("compact_gate", "inner_residual"),
    "evaluate_schwarzschild_static_slice": ("R_3", "M_source"),
    "evaluate_coupled_adm_evolution_system": ("res_kinematic_sym", "res_extrinsic_sym"),
    "evaluate_teukolsky_linearized_gravitational_wave": ("box_phi", "V_prime_phi"),
    "evaluate_maxwell_plasma_stress_divergence": ("cov_div_T_nu",),
}

#: Complete positional specs, keyed by *native method name*.
#:
#: Each tuple holds the historical ``scro_harness`` parameter names in call order; the
#: flat layer re-spells them through :data:`KEY_ALIASES` so canonical keys work too.
OPERATOR_NAMES: Dict[str, Tuple[str, ...]] = {}
for _spec in tuple(_OPERATORS) + tuple(_FIELDS):
    if _spec.args != ANY_ENGINE:
        OPERATOR_NAMES[_spec.method] = _spec.harness_keys
OPERATOR_NAMES.update(CLASSICAL_WRAPPERS)
#: Extra curvature spellings accepted by the flat surface (all 4D metric driven).
_CURVATURE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "evaluate_einstein_from_metric": ("g_munu", "T_munu"),
    "einstein_from_metric": ("g_munu", "T_munu"),
    "evaluate_trace_reversed_from_metric": ("g_munu", "T_munu"),
    "christoffel_4d": ("g_munu",),
    "riemann_4d": ("g_munu",),
    "ricci_tensor_4d": ("g_munu",),
    "einstein_tensor": ("g_munu",),
    "curvature_4d": ("g_munu",),
}
OPERATOR_NAMES.update(_CURVATURE_ALIASES)


def _build_key_aliases() -> Dict[str, Tuple[str, ...]]:
    """Map each *canonical short key* onto every accepted spelling."""
    aliases: Dict[str, Tuple[str, ...]] = {
        # --- 4D spacetime ---
        "g": ("g", "g_munu", "g_alphabeta", "g_ab"),
        "G": ("G", "G_munu", "G_alphabeta", "G_ab"),
        "Ric": ("Ric", "R_alphabeta", "R_ab", "ricci", "ricci_ab"),
        "T": ("T", "T_munu", "T_alphabeta", "T_ab"),
        "T_tr": ("T_tr", "T_trace", "Ttrace", "trace_T"),
        # --- 3+1 ADM ---
        "gamma": ("gamma", "gamma_ij", "h_ij", "metric3"),
        "K": ("K", "K_ij", "extrinsic_curvature", "K_ext"),
        "alpha": ("alpha", "lapse"),
        "beta": ("beta", "shift", "beta_i"),
        "R3": ("R3", "R_3", "R_3_static", "ricci_scalar3"),
        "M_source": ("M_source", "mass", "M"),
        "Ric3": ("Ric3", "R_ij", "ricci3", "ricci_ij"),
        "K_tr": ("K_tr", "K_trace", "trK", "K_trace_scalar"),
        "K_sq": ("K_sq", "K_contract", "K_squared"),
        "rho": ("rho", "rho_adm"),
        "j": ("j", "j_adm", "j_adm_i", "j_i"),
        "S": ("S", "S_ij", "stress_ij"),
        "S_tr": ("S_tr", "S_trace"),
        "div_K": ("div_K", "div_K_i", "divK"),
        "grad_K": ("grad_K", "grad_K_i", "gradK"),
        "dt_gamma": ("dt_gamma", "dt_gamma_ij", "dtgamma"),
        "lie_gamma": ("lie_gamma", "lie_beta_gamma_ij", "dt_gamma_lie"),
        "dt_K": ("dt_K", "dt_K_ij", "dtK"),
        "lie_K": ("lie_K", "lie_beta_K_ij", "dt_K_lie"),
        "DD_alpha": ("DD_alpha", "D_cov_ij_alpha", "D_cov_alpha", "hess_alpha"),
        "K_sq_ij": ("K_sq_ij", "K_sq", "K_sq_tensor"),
        # --- matter / plasma / Z4 ---
        "phi": ("phi", "scalar_field"),
        "box_phi": ("box_phi", "box_h_plus", "box_phi_scalar"),
        "dV_phi": ("dV_phi", "V_prime_phi", "Vprime", "T_wave_source"),
        "E": ("E", "E_field", "E_i"),
        "B": ("B", "B_field", "B_i"),
        "J": ("J", "J_current", "J_i"),
        "gate": ("gate", "compact_gate", "radial_gate"),
        "inner": ("inner", "inner_residual", "plasma_dispersion_residual"),
        "Z4": ("Z4", "Z4_vector", "Z4_vec", "Z4_i"),
        "div_T": ("div_T", "cov_div_T_nu", "cov_div_T", "lorentz_force_div"),
        "M_source": ("M_source", "mass", "M"),
        "kin": ("kin", "res_kinematic_sym", "res_gamma_sym"),
        "ext": ("ext", "res_extrinsic_sym", "res_K_sym"),
    }
    return aliases


KEY_ALIASES: Dict[str, Tuple[str, ...]] = _build_key_aliases()

#: ``(method, short arg) -> live scro_harness keyword`` overrides.
#:
#: :meth:`OpSpec.harness_key` resolves through ``harness_keys`` positionally, which
#: is exactly right for the ``swi_op_*`` engine surface.  The raw-field entrypoints
#: are plain functions whose parameters do *not* follow the engine spelling
#: (``gamma`` / ``K`` / ``rho_adm``, not ``gamma_ij`` / ``K_ij``), so they are
#: pinned here rather than guessed.
_HARNESS_KEY_OVERRIDES: Dict[Tuple[str, str], str] = {
    # The bare-curvature aliases reuse the field spec of the residual they back,
    # so the matter tensor is only advertised where a residual actually consumes it.
    ("evaluate_hamiltonian_from_fields", "rho"): "rho_adm",
    ("evaluate_momentum_from_fields", "j"): "j_adm",
    ("evaluate_adm_system_from_fields", "rho"): "rho_adm",
    ("evaluate_klein_gordon_from_fields", "phi"): "phi",
    ("evaluate_klein_gordon_from_fields", "dV_phi"): "V_prime_phi",
    ("evaluate_einstein_4d_from_metric", "g"): "g_munu",
    ("evaluate_einstein_4d_from_metric", "T"): "T_munu",
    ("evaluate_schwarzschild_static_slice", "R3"): "R_3_static",
    ("evaluate_teukolsky_linearized_gravitational_wave", "box_phi"): "box_h_plus",
    ("evaluate_teukolsky_linearized_gravitational_wave", "dV_phi"): "T_wave_source",
}

#: ``spelling -> canonical short key`` (includes the canonical spelling itself).
#:
#: Keys are collected with ``setdefault`` in :data:`KEY_ALIASES` order, so when one
#: spelling appears in two groups the *earlier* canonical short symbol wins.  A
#: bare ``dict comprehension`` would let the later group win and silently swallow
#: scalars such as ``K_sq`` into ``K_sq_ij``.
_FROM_ALIAS: Dict[str, str] = {}
for _canonical, _spellings in KEY_ALIASES.items():
    for _spelling in _spellings:
        _FROM_ALIAS.setdefault(_spelling, _canonical)

#: ``spelling -> historical harness key`` for *unambiguous* short symbols only.
#:
#: ``g`` is ``g_munu`` in OP_11 and ``g_alphabeta`` in OP_02, so a global map would
#: silently pick a wrong name; ambiguous symbols are recorded as ``""`` and must be
#: resolved through :meth:`OpSpec.harness_key`, which is spec-scoped.
_CANDIDATE_HARNESS: Dict[str, set] = {}
for _spec in tuple(_OPERATORS) + tuple(_FIELDS):
    if _spec.args == ANY_ENGINE:
        continue
    for _short, _hist in zip(_spec.args, _spec.harness_keys):
        _CANDIDATE_HARNESS.setdefault(_short, set()).add(_hist)
        _FROM_ALIAS.setdefault(_hist, _short)
_TO_HARNESS: Dict[str, str] = {
    short: next(iter(names)) for short, names in _CANDIDATE_HARNESS.items() if len(names) == 1
}

#: Grid / configuration spellings, unified onto ``dx``.
GRID_ALIASES: Tuple[str, ...] = ("dx", "op_dx", "engine_dx", "spacings", "h")

#: Engine-kind spellings.
SCHEME_ALIASES: Dict[str, str] = {
    "fd4": "FD4",
    "standard": "FD4",
    "standardgridscro": "FD4",
    "standardgridicro": "FD4",
    "fd6": "FD6",
    "highorderfd6scro": "FD6",
    "highorderfd6icro": "FD6",
    "fft": "FFT",
    "fourier": "FFT",
    "fourierspectralscro": "FFT",
    "fourierspectralicro": "FFT",
    "spectral": "FFT",
}

#: Canonical scheme -> native engine class name.
SCHEME_LABEL: Dict[str, str] = {
    "FD4": "StandardGridSCRO",
    "FD6": "HighOrderFD6SCRO",
    "FFT": "FourierSpectralSCRO",
}

REQUIRED_OPERATORS = frozenset(OPERATOR_REGISTRY)
REQUIRED_SCHEMES = frozenset(SCHEME_LABEL)
REQUIRED_BOUNDARIES = frozenset({"periodic", "one_sided"})


_OP_CODE_RE = re.compile(r"^op[_\s-]*0*(\d{1,2})$", re.IGNORECASE)
_COUPLED_CODE_RE = re.compile(r"^op[_\s-]*coupled", re.IGNORECASE)


def canonical_code(name: str) -> str:
    """Normalise a code spelling to ``"OP_07"`` / ``"OP_14"`` form.

    Accepts ``"op7"``, ``"OP_07"``, ``"OP-7"``, ``" op 07 "`` and
    ``"op_coupled"``.  Unknown spellings are returned unchanged.
    """
    text = str(name).strip()
    if text in OPERATOR_REGISTRY:
        return text
    if _COUPLED_CODE_RE.match(text):
        return "OP_14"
    match = _OP_CODE_RE.match(text)
    if match:
        candidate = f"OP_{int(match.group(1)):02d}"
        if candidate in OPERATOR_REGISTRY:
            return candidate
    return text


def lookup(name: str) -> Optional[OpSpec]:
    """Resolve a code, native method name or classical wrapper to an :class:`OpSpec`."""
    text = str(name).strip()
    spec = OPERATOR_REGISTRY.get(text) or OPERATOR_REGISTRY.get(canonical_code(text))
    if spec is not None:
        return spec
    for spec in tuple(_OPERATORS) + tuple(_FIELDS):
        if spec.method == text or (spec.wrapper and spec.wrapper == text):
            return spec
    return None


def resolve_name(name: str) -> str:
    """Resolve any spelling of an operator to its canonical short code."""
    spec = lookup(name)
    return spec.code if spec is not None else str(name)


def positional_specs() -> Dict[str, Tuple[str, ...]]:
    """``method -> historical positional key order`` for the flat transport.

    Every entrypoint dispatched positionally by :class:`SCROHarness` is covered,
    including the differential tools and the classical wrappers.
    """
    specs: Dict[str, Tuple[str, ...]] = {}
    for spec in tuple(_OPERATORS) + tuple(_FIELDS):
        names = tuple(spec.harness_keys)
        if len(names) == len(spec.args):
            specs[spec.method] = names
    return specs


def canonical_key(key: str) -> str:
    """Map a key spelling (short or legacy) onto its canonical short symbol."""
    return _FROM_ALIAS.get(str(key), str(key))


def canonical_kwargs(kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """Rewrite a keyword mapping using canonical short symbols.

    Aliases are collapsed left-to-right; the first occurrence of a canonical key
    wins, matching Python's own "last binding wins" only when no alias is used.
    """
    out: Dict[str, Any] = {}
    for key, value in kwargs.items():
        out.setdefault(canonical_key(key), value)
    return out


def harness_kwargs(
    spec: OpSpec,
    kwargs: Mapping[str, Any],
    *,
    positional: bool = True,
) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    """Translate short-symbol ``kwargs`` into the historical harness call form.

    Returns ``(args, kwargs)`` where ``args`` follows ``spec.harness_keys`` order
    (a leading gap-closing run of supplied keys) and ``kwargs`` carries the rest.

    Historical keys are resolved per spec via :meth:`OpSpec.harness_key`, so a
    short symbol that collides across operators (``g``) keeps this spec's spelling.
    """
    if spec.args == ANY_ENGINE:
        return (), {canonical_key(k): v for k, v in kwargs.items()}
    short = canonical_kwargs(kwargs)
    args: list = []
    leading = True
    for short_name in spec.args:
        if leading and positional and short_name in short:
            args.append(short[short_name])
        else:
            leading = False
    tail: Dict[str, Any] = {}
    for short_name, value in short.items():
        if short_name in spec.args[: len(args)]:
            continue
        tail[spec.harness_key(short_name)] = value
    return tuple(args), tail


# ---------------------------------------------------------------------------------------------
# Derived flat-interface view
# ---------------------------------------------------------------------------------------------

#: Lifecycle / driver operations that are not part of the operator surface but
#: must survive in ``OPERATION_SPECS`` for ``server/scro_flat_interface.py``.
_FLAT_EXTRA: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "abi_version": {"required": (), "optional": ("harness_path",)},
    "find_library": {"required": (), "optional": ("harness_path",)},
    "published_symbols": {"required": (), "optional": ("harness_path",)},
    "licence_is_expired": {"required": (), "optional": ("today", "harness_path")},
    "create_engine": {"required": (), "optional": ("engine_id", "scheme", "dx", "engine_dx", "target_dim", "emit_self_check_warnings", "registry_max")},
    "clone_engine": {"required": (), "optional": ("engine", "engine_id")},
    "destroy_engine": {"required": ("engine_id",), "optional": ()},
    "get_grid_spacing": {"required": (), "optional": ("engine", "engine_id", "scheme", "dx", "engine_dx")},
    "compare_latent_states": {"required": ("token_a", "token_b"), "optional": ("engine", "engine_id")},
    "run_self_check": {"required": (), "optional": ("engine", "engine_id", "scheme", "dx", "engine_dx", "verbose")},
    "list_operations": {"required": (), "optional": ()},
    "audit_external_snapshot": {
        "required": (),
        "optional": ("gamma_ij", "K_ij", "alpha", "rho_adm", "g_munu", "T_munu", "dt_g",
                     "dtt_g", "dx", "spacings", "boundary", "interior_slice",
                     "solver_max_residual", "solver_id", "engine", "engine_id", "scheme"),
    },
    "main": {"required": (), "optional": ("harness_path",)},
    "discover_validation_suites": {"required": (), "optional": ("harness_path",)},
    "build_validation_certificate": {"required": (), "optional": ("timeout", "harness_path")},
    "verify_validation_certificate": {"required": ("cert_path",), "optional": ("harness_path",)},
    "run_self_test": {"required": (), "optional": ("out_path", "timeout", "verify_only", "harness_path")},
    "run_blackbox_audit": {"required": (), "optional": ("harness_path",)},
}

_GRID_CONFIG_KEYS = ("dx", "op_dx", "engine", "engine_id", "scheme")

#: ``spacings`` kept for the historical per-axis spelling of ``dx``.
_CURV_4D_OPTIONAL_BARE = (
    "dx", "op_dx", "spacings", "dt_g", "dtt_g", "boundary", "method", "engine", "engine_id", "scheme",
)
#: The three "Einstein from metric" spellings accept a matter tensor because the
#: residual they back is optional-matter: ``T_munu=None`` means pure vacuum.
_CURV_4D_OPTIONAL_MATTER = (
    "T_munu", "dx", "op_dx", "spacings", "dt_g", "dtt_g", "boundary", "method",
    "engine", "engine_id", "scheme",
)
_CURV_4D_OPTIONAL_FLAT = (
    "T_munu", "T", "dx", "op_dx", "spacings", "dt_g", "dtt_g", "boundary",
    "method", "engine", "engine_id", "scheme",
)


def _flat_optional(spec: OpSpec) -> Tuple[str, ...]:
    """Optional keys for one non-operator entrypoint, in the historical spelling.

    Every declared optional carries both its canonical short symbol and its
    ``scro_harness`` spelling so either may be passed to the flat surface.
    """
    ordered: list = [spec.harness_key(key) for key in spec.mandatory]
    ordered.extend(k for key in spec.mandatory for k in KEY_ALIASES.get(key, (key,)))
    if spec.code == "evaluate_einstein_4d_from_metric":
        ordered.extend(("T_munu", "T"))
    for key in spec.optional:
        if key in _GRID_CONFIG_KEYS or (key in GRID_ALIASES and key not in _AXIS_AWARE):
            continue
        if spec.kind == "field":
            ordered.extend(KEY_ALIASES.get(key, (key,)))
            ordered.append(spec.harness_key(key))
        else:
            ordered.append(spec.harness_key(key))
            ordered.append(key)
            if key in _CURV4D_OPTIONAL:
                ordered.append(key)
    if spec.code in _TAIL_ORDER:
        tail = _TAIL_ORDER[spec.code]
        if "spacings" in spec.optional:
            tail = tuple(tail) + ("spacings",)
    else:
        tail = _GRID_CONFIG_KEYS
    return tuple(dict.fromkeys(list(ordered) + list(tail)))

#: Tools that take a directional ``axis`` selector.
_AXIS_AWARE = frozenset({"compute_spatial_derivative", "compute_second_derivative"})

#: Suffix ordering of the optional tail once the explicit optionals are emitted.
#: ``spacings`` is the historical per-axis spelling of ``dx`` and is appended by
#: the tail itself below.
_TAIL_ORDER = {
    "evaluate_klein_gordon_from_fields": ("dx", "op_dx", "engine", "engine_id", "scheme"),
    "evaluate_einstein_4d_from_metric": ("dx", "op_dx", "engine", "engine_id", "scheme"),
    "compute_spatial_derivative": ("dx", "op_dx", "engine", "engine_id", "scheme"),
}

#: Required keys whose flat spelling is not this file's short symbol.
_LEGACY_OPTIONAL = {"T": "T_munu"}


_FLAT_OPERATOR_OPTIONAL = ("engine", "engine_id", "scheme", "dx")
_TOOL_OPTIONAL = ("dx", "op_dx", "engine", "engine_id", "scheme")
_TOOL_OPTIONAL_AXIS = ("axis",) + _TOOL_OPTIONAL

#: Differential tools, dispatched on the engine object and optionally ``dx``-driven.
_TOOLS = frozenset({
    "compute_spatial_derivative",
    "compute_second_derivative",
    "christoffel_symbols",
    "ricci_tensor",
    "covariant_divergence_mixed",
    "lapse_hessian",
})


def _build_operation_specs() -> Dict[str, Dict[str, Tuple[str, ...]]]:
    """Derive the flat dispatch table from :data:`OPERATOR_REGISTRY`.

    This is the single source of truth consumed by ``server/scro_flat_interface.py``;
    it is never hand-edited, so the flat surface cannot drift from the harness.
    """
    specs: Dict[str, Dict[str, Tuple[str, ...]]] = {}
    for spec in tuple(_OPERATORS) + tuple(_FIELDS):
        required = spec.flat_required
        if spec.method in _TOOLS:
            optional = _TOOL_OPTIONAL_AXIS if spec.method in _AXIS_AWARE else _TOOL_OPTIONAL
        elif spec.kind == "op":
            optional = _FLAT_OPERATOR_OPTIONAL
        else:
            optional = _flat_optional(spec)
        specs[spec.method] = {"required": required, "optional": optional}
    for spec in _OPERATORS:
        if spec.method == "swi_op_11_curvature_4d_residual":
            specs[spec.method] = {
                "required": tuple(spec.flat_required),
                "optional": tuple(dict.fromkeys(
                    (spec.args[0],) + _CURV_4D_OPTIONAL_FLAT
                    + tuple(k for k in spec.args if k != spec.args[0]))),
            }
            continue
        if spec.wrapper:
            optional = list(_FLAT_OPERATOR_OPTIONAL)
            if spec.wrapper == "evaluate_einstein_4d_from_metric":
                optional = list(dict.fromkeys(("T",) + _CURV_4D_OPTIONAL_FLAT))
            specs[spec.wrapper] = {"required": tuple(spec.flat_required), "optional": tuple(optional)}
    for name in CLASSICAL_WRAPPERS:
        spec = FIELD_ENTRYPOINTS.get(name)
        if spec is not None:
            # Already registered from its OpSpec above, with the correct `required`.
            specs[name] = {
                "required": spec.flat_required,
                "optional": _flat_optional(spec),
            }
        else:
            specs[name] = {
                "required": OPERATOR_NAMES[name],
                "optional": _FLAT_OPERATOR_OPTIONAL,
            }
    for name in _CURVATURE_ALIASES:
        names = OPERATOR_NAMES[name]
        # Every alias is 4D-metric driven: the metric is the only hard requirement,
        # the matter tensor is optional so pure-vacuum curvature calls work.
        required = (names[0],)
        # Only a residual needs the matter tensor; the bare curvature tools
        # (Christoffel, Riemann, Ricci, Einstein tensor) must not advertise it.
        extra = ("T_munu",) if names[0] == "g_munu" and len(names) > 1 else ()
        tail = _CURV_4D_OPTIONAL_MATTER if extra else _CURV_4D_OPTIONAL_BARE
        optional = tuple(k for k in tail if k not in required and k not in extra) + tuple(
            k for k in extra if k not in required
        )
        specs[name] = {"required": required, "optional": optional}
    specs.update({k: {"required": tuple(v["required"]), "optional": tuple(v["optional"])}
                  for k, v in _FLAT_EXTRA.items()})
    return specs



#: Complete flat-interface dispatch table, keyed by operation name.
OPERATION_SPECS: Dict[str, Dict[str, Tuple[str, ...]]] = _build_operation_specs()


# ==================================================================================================
# 3. Transport: harness, ledger and record validation
# ==================================================================================================

_FLAT_CANDIDATES = (
    os.path.join(_SCRO_DIR, "server", "scro_flat_interface.py"),
    os.path.join(_SCRO_DIR, "scro_flat_interface.py"),
)

# The registry spells engine *kinds* (``fd4`` -> ``FD4``); the harness resolves
# engine *names* (``StandardGridICRO`` -> ``StandardGridSCRO``).  Extend the
# registry table in place so both spellings resolve through one dict.
SCHEME_ALIASES.update({label.lower(): label for label in SCHEME_LABEL})
for _alias, _engine in SCHEME_LABEL.items():
    SCHEME_ALIASES.setdefault(_engine.lower(), _engine)

_SCHEME_LABEL: Dict[str, str] = dict(SCHEME_LABEL)


def _scheme_label(value: Any) -> str:
    """Normalise an engine, engine class, or scheme alias to ``FD4``/``FD6``/``FFT``."""
    if value is None:
        return "-"
    if isinstance(value, type):
        name = value.__name__
    elif isinstance(value, str):
        name = value
    else:
        name = type(value).__name__
    if name in _SCHEME_LABEL:
        return name
    for label, engine_name in _SCHEME_LABEL.items():
        if engine_name == name:
            return label
    try:
        canonical = normalize_scheme(name)
    except ValueError:  # noqa: PERF203 - unknown labels are reported verbatim
        return name
    return _SCHEME_LABEL.get(canonical, canonical)


_OP_CODE_RE = re.compile(r"^(OP_\d{2})\b|_?(OP_\d{2})_")

#: Complete positional specs for ``transport="flat"`` / ``"both"``, derived from
#: the registry above so it can never drift from the flat surface.
_POSITIONAL_SPECS: Dict[str, Tuple[str, ...]] = positional_specs()


#: ``short name -> raw-field entrypoint stem`` for :meth:`SCROHarness.from_fields`.
_FIELD_METHODS: Dict[str, str] = {
    spec.code: spec.method for spec in FIELD_ENTRYPOINTS.values()
}
_FIELD_METHODS.update({
    code.lower(): spec.method for code, spec in FIELD_ENTRYPOINTS.items()
})
# Physics-flavoured aliases so suites read ``from_fields("einstein_4d", g=g)``.
for _code, _spec in FIELD_ENTRYPOINTS.items():
    if not _spec.method.startswith("evaluate_"):
        continue
    _stem = _spec.method[len("evaluate_"):]
    if _stem.endswith("_from_fields"):
        _FIELD_METHODS[_stem[: -len("_from_fields")]] = _spec.method
    elif _stem.endswith("_from_metric"):
        _FIELD_METHODS[_stem[: -len("_from_metric")]] = _spec.method


class FlatTransportUnsupported(RuntimeError):
    """A call cannot be expressed through ``scro_flat_call``."""


def normalize_scheme(scheme: Any) -> str:
    """Map ``*ICRO``/``*SCRO``/short aliases onto the canonical class name."""
    if scheme is None:
        return SCHEME_LABEL["FD4"]
    if isinstance(scheme, type):
        scheme = scheme.__name__
    key = str(scheme).strip().lower()
    try:
        label = SCHEME_ALIASES[key]
    except KeyError:
        raise ValueError(
            f"unknown scheme {scheme!r}; expected one of {sorted(SCHEME_ALIASES)}"
        ) from None
    # ``SCHEME_ALIASES`` serves both spellings: labels (``FD4``) and class names.
    return SCHEME_LABEL.get(label, label)


def _canonical_op_code(raw_op_id: str) -> str:
    """Normalize ``OP_01_EINSTEIN_FIELD`` -> ``OP_01`` and ``HSO_ADM_COUPLED`` -> ``OP_14``."""
    if raw_op_id == "HSO_ADM_COUPLED" or "coupled_adm" in raw_op_id.lower():
        return "OP_14"
    m = _OP_CODE_RE.search(raw_op_id)
    if m:
        return m.group(1) or m.group(2)
    return raw_op_id


def _spec_is_plain_tool(spec: Any) -> bool:
    """True for differential/curvature tools, which are not operator residuals."""
    return not str(spec.code).upper().startswith("OP_")


def _looks_like_engine(obj: Any) -> bool:
    return isinstance(obj, _H.AbstractSCRO)


def _shape_of(arr: Any) -> Tuple[int, ...]:
    if arr is None or not hasattr(arr, "shape"):
        return ()
    return tuple(int(n) for n in arr.shape)


def _first_array_shape(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[int, ...]:
    for key in ("g_munu", "gamma_ij", "gamma", "G_munu", "R_alphabeta", "R_3", "f", "phi", "E"):
        val = kwargs.get(key)
        if val is not None and hasattr(val, "shape"):
            return _shape_of(val)
    for item in args:
        if not _looks_like_engine(item) and hasattr(item, "shape"):
            return _shape_of(item)
    return ()


def _uniform_spacing(dx: Any) -> Any:
    """Collapse a per-axis ``dx`` sequence to a scalar when all axes agree."""
    if isinstance(dx, (int, float)):
        return float(dx)
    spacings = tuple(float(d) for d in dx)
    if not spacings:
        raise ValueError("dx must be a positive number or a non-empty sequence")
    if any(d <= 0.0 for d in spacings):
        raise ValueError(f"dx values must be positive, got {spacings}")
    return spacings[0] if max(spacings) == min(spacings) else spacings


def _spacing_key(dx: Any) -> Any:
    """Hashable cache key for a scalar or per-axis spacing."""
    if isinstance(dx, (int, float)):
        return float(dx)
    return tuple(float(d) for d in dx)


def _kwargs_key(kwargs: Dict[str, Any]) -> Tuple[Any, ...]:
    """Hashable, order-independent cache key for engine keyword arguments."""
    try:
        return tuple(sorted((k, v) for k, v in kwargs.items()))
    except TypeError:  # unhashable values (arrays, dicts) fall back to identity
        return tuple(sorted((k, id(v)) for k, v in kwargs.items()))


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _assert_records_agree(name: str, direct: Any, flat: Any) -> None:
    """Fail loudly if the two transports disagree on a record's scalars."""
    if isinstance(direct, dict) or isinstance(flat, dict):
        if not isinstance(direct, dict) or not isinstance(flat, dict):
            raise AssertionError(f"{name}: transports disagree on container type")
        if set(direct) != set(flat):
            raise AssertionError(f"{name}: transports disagree on keys: {sorted(direct)} vs {sorted(flat)}")
        for key in direct:
            _assert_records_agree(f"{name}[{key}]", direct[key], flat[key])
        return
    for attr in ("operator_id", "status", "units"):
        a, b = getattr(direct, attr, None), getattr(flat, attr, None)
        if a != b:
            raise AssertionError(f"{name}: transports disagree on {attr}: {a!r} vs {b!r}")
    for attr in ("mean_abs_residual", "rms_residual", "max_abs_residual"):
        a = float(getattr(direct, attr))
        b = float(getattr(flat, attr))
        if not (np.isclose(a, b, rtol=1e-12, atol=0.0) or (np.isnan(a) and np.isnan(b))):
            raise AssertionError(f"{name}: transports disagree on {attr}: {a!r} vs {b!r}")


# ---------------------------------------------------------------------------------------------
# Requirement ledger
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Requirement:
    """One observed call in the traceability matrix."""

    op_id: str
    scheme: str
    boundary: str
    grid_shape: Tuple[int, ...]
    hso_dim: Optional[int]
    status: str
    finite_ok: bool
    transport: str = "-"
    raw_op_id: str = ""

    def __post_init__(self) -> None:
        if not self.raw_op_id:
            object.__setattr__(self, "raw_op_id", self.op_id)

    @property
    def display_id(self) -> str:
        """Ledger-facing identifier, e.g. ``OP_11_CURVATURE_4D_RESIDUAL``."""
        spec = lookup(self.op_id)
        if spec is None:
            return self.op_id
        code = str(spec.code).upper()
        if code.startswith("OP_"):
            detail = str(spec.method).upper()
            if detail.startswith("SWI_OP_"):
                # "swi_op_11_curvature_4d_residual" -> "OP_11_CURVATURE_4D_RESIDUAL"
                return detail[len("SWI_"):]
            return code
        return str(spec.method).upper()

    def as_tuple(self) -> Tuple[Any, ...]:
        return (
            self.display_id, self.scheme, self.boundary, self.grid_shape,
            self.hso_dim, self.status, self.finite_ok,
        )


@dataclass
class RequirementLedger:
    """Append-only coverage log maintained by :class:`SCROHarness`."""

    entries: List[Requirement] = field(default_factory=list)

    #: Operator codes that must be exercised for coverage to be complete.
    required_ops: Tuple[str, ...] = tuple(sorted(OPERATOR_REGISTRY))

    def record(self, req: Requirement) -> None:
        self.entries.append(req)

    def covered_ops(self) -> List[str]:
        """Every canonical operator code seen, whether or not it is in the registry.

        ``test_coverage_is_complete_once_every_required_axis_is_touched`` builds
        requirements directly, so completeness must be driven by what was
        recorded rather than by a fixed registry list.
        """
        seen = {e.op_id for e in self.entries}
        return sorted(seen)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def operators(self) -> frozenset:
        return frozenset(e.op_id for e in self.entries)

    @property
    def schemes(self) -> frozenset:
        return frozenset(e.scheme for e in self.entries)

    @property
    def boundaries(self) -> frozenset:
        return frozenset(e.boundary for e in self.entries)

    def summary(self) -> Dict[str, Any]:
        """Serialisable coverage report, including what was *not* exercised."""
        # Completeness is judged against the registry only: codes a caller
        # invented cannot make a run look more complete than it is.
        missing_ops = sorted(REQUIRED_OPERATORS - self.operators)
        # Self-consistent axis derivation: a suite may report an axis label
        # (e.g. ``"FD4"`` directly on a hand-built Requirement) that the
        # canonicaliser would otherwise case-fold past.
        schemes = self.schemes | {
            label for e in self.entries for label in _SCHEME_LABEL
            if str(e.scheme).lower() == label.lower()
            or _SCHEME_LABEL[label].lower() == str(e.scheme).lower()
        }
        boundaries = self.boundaries | {
            b for e in self.entries for b in REQUIRED_BOUNDARIES
            if b.lower() == str(e.boundary).lower()
        }
        missing_schemes = sorted(REQUIRED_SCHEMES - schemes)
        missing_boundaries = sorted(REQUIRED_BOUNDARIES - boundaries)
        per_op: Dict[str, Dict[str, Any]] = {}
        for e in self.entries:
            slot = per_op.setdefault(
                e.display_id,
                {"calls": 0, "raw_ids": set(), "schemes": set(), "boundaries": set(),
                 "statuses": set(), "non_finite": 0},
            )
            slot["calls"] += 1
            slot["raw_ids"].add(e.raw_op_id)
            slot["schemes"].add(e.scheme)
            slot["boundaries"].add(e.boundary)
            slot["statuses"].add(e.status)
            if not e.finite_ok:
                slot["non_finite"] += 1
        for slot in per_op.values():
            slot["raw_ids"] = sorted(slot["raw_ids"])
            slot["schemes"] = sorted(slot["schemes"])
            slot["boundaries"] = sorted(slot["boundaries"])
            slot["statuses"] = sorted(slot["statuses"])
        return {
            "calls": len(self.entries),
            "operators_covered": sorted({e.display_id for e in self.entries}),
            "operators_missing": missing_ops,
            "schemes_covered": sorted(schemes & REQUIRED_SCHEMES),
            "schemes_missing": missing_schemes,
            "boundaries_covered": sorted(boundaries & REQUIRED_BOUNDARIES),
            "boundaries_missing": missing_boundaries,
            "per_operator": per_op,
            "complete": not (missing_ops or missing_schemes or missing_boundaries),
        }

    def to_json(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.summary(), fh, indent=2, sort_keys=True)
            fh.write("\n")
        return path


# ---------------------------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------------------------

class SCROHarness:
    """Uniform front door to the SUT for direct, flat, or dual-verified transport."""

    def __init__(
        self,
        default_scheme: Any = "StandardGridSCRO",
        dx: float = 0.1,
        target_dim: int = 9,
        transport: str = "direct",
    ) -> None:
        if transport not in ("direct", "flat", "both"):
            raise ValueError(f"transport must be 'direct', 'flat' or 'both', got {transport!r}")
        self.H = _H
        self.default_scheme = normalize_scheme(default_scheme)
        self.default_dx = float(dx)
        self.default_target_dim = int(target_dim)
        self.transport = transport
        self.ledger = RequirementLedger()
        self._flat = None
        self._owned: List[Any] = []
        self._closed = False
        self._active: Optional[Any] = None
        self._default_cache: Dict[Tuple[str, float, int, int], Any] = {}

    def __enter__(self) -> "SCROHarness":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while self._owned:
            engine = self._owned.pop()
            try:
                engine.close()
            except Exception:
                pass

    def engine(self, scheme: Any = None, *, dx: Optional[float | Sequence[float]] = None,
               target_dim: Optional[int] = None, **kwargs: Any) -> Any:
        name = normalize_scheme(self.default_scheme if scheme is None else scheme)
        cls = getattr(self.H, name)
        eng = cls(
            dx=self.default_dx if dx is None else _uniform_spacing(dx),
            target_dim=self.default_target_dim if target_dim is None else int(target_dim),
            **kwargs,
        )
        self._owned.append(eng)
        return eng

    def default_engine(self) -> Any:
        return self.engine()

    @property
    def scheme(self) -> str:
        return self.default_scheme

    @property
    def flat(self) -> Any:
        if self._flat is None:
            import importlib.util

            flat_path = next((p for p in _FLAT_CANDIDATES if os.path.exists(p)), None)
            if flat_path is None:
                raise FlatTransportUnsupported(f"flat interface not found in {_FLAT_CANDIDATES}")
            # Adopt an already-loaded copy (the GraphQL server or the validation
            # conftest may have loaded one) so we share its engine pool.
            module = next(
                (
                    mod
                    for mod in list(sys.modules.values())
                    if getattr(mod, "__file__", None) == flat_path
                    and hasattr(mod, "scro_flat_call")
                ),
                None,
            )
            if module is None:
                name = "_scro_file_" + re.sub(r"\W", "_", os.path.abspath(flat_path))
                spec = importlib.util.spec_from_file_location(name, flat_path)
                if spec is None or spec.loader is None:
                    raise FlatTransportUnsupported(f"cannot load {flat_path}")
                module = sys.modules.get(name)
                if module is None:
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[name] = module
                    spec.loader.exec_module(module)
            self._flat = module
        return self._flat

    def _run_flat(self, op: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        req: Dict[str, Any] = {"op": op, "harness_path": self.H.__file__}
        req.update(payload)
        return self.flat.scro_flat_call(req)

    _RECORD_NAMES = (
        "operator_id", "sector", "expression", "mean_abs_residual",
        "rms_residual", "max_abs_residual", "units", "status",
        "latent_entropy_nats", "latent_hs_norm", "latent_operator_token",
    )

    @classmethod
    def _is_flat_record(cls, value: Any) -> bool:
        return isinstance(value, dict) and "operator_id" in value

    @classmethod
    def _record_from_flat(cls, res: Dict[str, Any]) -> Any:
        raw = res.get("record")
        if raw is not None:
            return raw
        if cls._is_flat_record(res):
            fields = {key: res[key] for key in cls._RECORD_NAMES if key in res}
            fields["metadata"] = dict(res.get("metadata") or {})
            return _H.SCROResidualRecord(**fields)
        nested = {k: v for k, v in res.items() if cls._is_flat_record(v)}
        if nested:
            return {k: cls._record_from_flat(v) for k, v in nested.items()}
        raise FlatTransportUnsupported(
            f"flat response for {res.get('op')!r} carries no residual record: {sorted(res)}"
        )

    def call(self, op: str, /, **kwargs: Any) -> Dict[str, Any]:
        res = self._run_flat(op, kwargs)
        raw_op = str(res.get("operator_id") or op)
        self.ledger.record(Requirement(
            op_id=_canonical_op_code(raw_op),
            raw_op_id=raw_op,
            scheme=_scheme_label(res.get("scheme")),
            boundary=str(kwargs.get("boundary") or "-"),
            grid_shape=_first_array_shape((), kwargs),
            hso_dim=None,
            status=str(res.get("status") or "-"),
            finite_ok=_finite(res.get("max_abs_residual")),
            transport="flat",
        ))
        return res

    # -- fluent surface ----------------------------------------------------------

    def use(self, scheme: Any = None, *, dx: Optional[float | Sequence[float]] = None,
            target_dim: Optional[int] = None, **kwargs: Any) -> Any:
        """Return a cached engine and make it the active default.

        Engines are cached by ``(scheme, dx, target_dim, len(kwargs))`` and closed
        by :meth:`close`, so suites do not need their own ``_engine(n)`` helpers.
        """
        name = normalize_scheme(self.default_scheme if scheme is None else scheme)
        key = (
            name,
            _spacing_key(self.default_dx if dx is None else dx),
            self.default_target_dim if target_dim is None else int(target_dim),
            _kwargs_key(kwargs),
        )
        eng = self._default_cache.get(key)
        if eng is None:
            eng = self.engine(name, dx=dx, target_dim=key[2], **kwargs)
            self._default_cache[key] = eng
        self._active = eng
        return eng

    def active(self) -> Any:
        """The engine selected by the last :meth:`use` (creating a default lazily)."""
        if self._active is None:
            self._active = self.use()
        return self._active

    def eval(self, code: str, /, *args: Any, engine: Any = None, **kwargs: Any) -> Any:
        """Evaluate any registered operator by short code, native name or wrapper.

        ``kwargs`` accept canonical short symbols (§2 of the interface) or their
        historical spellings; they are translated through
        :func:`harness_kwargs`.
        """
        spec = lookup(code)
        if spec is None:
            return self.op(code, *args, **kwargs)
        if engine is None and spec.on_engine:
            engine = self.active()
        target = engine if (engine is not None and spec.on_engine) else None
        if args:
            # The engine (:meth:`active` or ``engine=``) is injected by ``op`` once the
            # entrypoint's binding is known; passing it here would double it up.
            return self.op(spec.method, *args, engine=target, **kwargs)
        flat_args, flat_kwargs = harness_kwargs(spec, kwargs, positional=False)
        if target is not None:
            return self.op(spec.method, target, *flat_args, **flat_kwargs)
        try:
            engine = self.active()
        except Exception:  # pragma: no cover - engine construction is optional here
            engine = None
        return self.op(spec.method, *flat_args, engine=engine, **flat_kwargs)

    def op(self, name: str, *args: Any, engine: Any = None, **kwargs: Any) -> Any:
        # A leading engine is only *bound* when the engine exposes the name;
        # otherwise the op is a module-level entrypoint taking the engine as
        # its first argument (``evaluate_einstein_4d_from_metric(icro, ...)``).
        spec = lookup(name)
        lead = args[0] if (args and _looks_like_engine(args[0])) else None
        bound = lead if (lead is not None and callable(getattr(lead, name, None))) else None
        if bound is None and engine is not None and callable(getattr(self.H, name, None)):
            # Module-level entrypoints take the engine as their first positional.
            lead = args = (engine, *args)
        direct_fn = getattr(bound, name) if bound is not None else getattr(self.H, name, None)
        if bound is None and spec is not None and spec.harness_keys:
            # Harness entrypoints are keyword-strict: canonical short symbols must be
            # translated before they reach the native signature.
            _, kwargs = harness_kwargs(spec, kwargs, positional=False)
        if not callable(direct_fn):
            raise AttributeError(f"scro_harness has no entrypoint {name!r}")

        direct_args = args[1:] if bound is not None else args
        rec: Any = None
        if self.transport in ("direct", "both"):
            rec = direct_fn(*direct_args, **kwargs)
            self._note(name, rec, args, kwargs, transport="direct")
        if self.transport in ("flat", "both"):
            try:
                flat_kwargs = self._flat_kwargs(name, args, kwargs)
            except FlatTransportUnsupported:
                if self.transport == "flat":
                    raise
                return rec
            res = self._run_flat(name, flat_kwargs)
            flat_rec = self._record_from_flat(res)
            self._note(name, flat_rec, args, kwargs, transport="flat")
            if self.transport == "both":
                _assert_records_agree(name, rec, flat_rec)
            return flat_rec
        return rec

    def _flat_kwargs(self, name: str, args: Tuple[Any, ...],
                     kwargs: Dict[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(kwargs)
        if not args:
            return payload
        engine = args[0] if _looks_like_engine(args[0]) else None
        rest = args[1:] if engine is not None else args
        if engine is not None:
            payload["engine"] = engine
        if rest:
            spec = _POSITIONAL_SPECS.get(name)
            if spec is None:
                raise FlatTransportUnsupported(
                    f"No positional spec registered in _POSITIONAL_SPECS for {name!r}"
                )
            if len(rest) > len(spec):
                raise FlatTransportUnsupported(
                    f"{name!r} received {len(rest)} positional arguments; "
                    f"flat transport names at most {len(spec)}"
                )
            payload.update(zip(spec, rest))
        return payload

    def _field_op_code(self, name: str, args: Tuple[Any, ...],
                       kwargs: Dict[str, Any]) -> Optional[str]:
        """OP code for a raw-field entrypoint, derived from its returned record."""
        if not name.startswith("evaluate_") or not name.endswith("_from_fields"):
            return None
        pack = ("hamiltonian", "momentum", "extrinsic_evolution")
        member = next((k for k in pack if k in kwargs), None)
        if member is not None:
            method = _FIELD_METHODS.get(member)
            spec = lookup(method) if method else None
            return None if spec is None or _spec_is_plain_tool(spec) else str(spec.code)
        return None

    def _note(self, name: str, rec: Any, args: Tuple[Any, ...],
              kwargs: Dict[str, Any], transport: str) -> None:
        if isinstance(rec, dict):
            for sub in rec.values():
                self._note(name, sub, args, kwargs, transport)
            return
        raw_op = str(getattr(rec, "operator_id", "") or name)
        if not _OP_CODE_RE.search(raw_op):
            spec = lookup(name)
            if spec is not None and not _spec_is_plain_tool(spec):
                raw_op = spec.code
            else:
                raw_op = self._field_op_code(name, args, kwargs) or name
        engine = args[0] if args and _looks_like_engine(args[0]) else kwargs.get("engine")
        scheme = engine if engine is not None else self.default_scheme
        meta = getattr(rec, "metadata", None) or {}
        boundary = str(kwargs.get("boundary") or meta.get("boundary") or "-")
        shape = _first_array_shape(args, kwargs)
        hso_dim = meta.get("hso_dim")
        self.ledger.record(Requirement(
            op_id=_canonical_op_code(raw_op),
            raw_op_id=raw_op,
            scheme=_scheme_label(scheme),
            boundary=boundary,
            grid_shape=shape,
            hso_dim=int(hso_dim) if isinstance(hso_dim, (int, np.integer)) else None,
            status=str(getattr(rec, "status", "-") or "-"),
            finite_ok=_finite(getattr(rec, "max_abs_residual", None)),
            transport=transport,
        ))

    def requirements_summary(self) -> Dict[str, Any]:
        return self.ledger.summary()

    # -- typed shortcuts ---------------------------------------------------------

    def op11(self, engine: Any, g_munu: np.ndarray, T_munu: Optional[np.ndarray] = None,
             **kwargs: Any) -> Any:
        return self.op("evaluate_einstein_4d_from_metric", engine, g_munu, T_munu, **kwargs)

    def from_fields(self, name: Any, engine: Any = None, **kwargs: Any) -> Any:
        """Evaluate a raw-field entrypoint (``"hamiltonian"``, ``"adm_system"``, ...).

        Accepts both argument orders::

            h.from_fields("adm_system", engine, gamma=..., ...)
            h.from_fields(engine, "adm_system", gamma=..., ...)
        """
        if _looks_like_engine(name):
            name, engine = engine, name
        method = _FIELD_METHODS.get(canonical_key(name), str(name))
        if not method.startswith("evaluate_"):
            method = f"evaluate_{method}_from_fields"
        eng = self.active() if engine is None else engine
        if lookup(method) is not None:
            return self.eval(method, engine=eng, **kwargs)
        return self.op(method, eng, **kwargs)

    def diff(self, engine: Any, f: np.ndarray, axis: int = 0, *,
             order: int = 1, dx: Optional[float] = None, **kwargs: Any) -> np.ndarray:
        entry = "compute_spatial_derivative" if order == 1 else "compute_second_derivative"
        return self._engine_call(entry, engine, f, axis, dx, **kwargs)

    def curvature_tool(self, name: str, engine: Any, gamma: np.ndarray, *,
                       dx: Optional[float] = None, **kwargs: Any) -> np.ndarray:
        return self._engine_call(name, engine, gamma, None, dx, **kwargs)

    def _engine_call(self, name: str, engine: Any, field: np.ndarray,
                     axis: Optional[int], dx: Optional[float],
                     **kwargs: Any) -> np.ndarray:
        fn = getattr(engine, name, None)
        if not callable(fn):
            raise AttributeError(f"engine has no differential tool {name!r}")
        spacing = float(dx) if dx is not None else float(engine.get_grid_spacing())

        out: Optional[np.ndarray] = None
        if self.transport in ("direct", "both"):
            out = fn(field, spacing, **kwargs) if axis is None else fn(field, axis, spacing, **kwargs)

        if self.transport in ("flat", "both"):
            flat_req: Dict[str, Any] = {"engine": engine, "dx": spacing, **kwargs}
            if axis is None:
                flat_req["gamma_ij"] = field
            else:
                flat_req["f"] = field
                flat_req["axis"] = axis
            flat_out = np.asarray(self._run_flat(name, flat_req)["array"], dtype=float)
            if self.transport == "both" and out is not None:
                if not np.allclose(out, flat_out, rtol=1e-12, atol=1e-14, equal_nan=True):
                    raise AssertionError(f"{name}: direct vs flat array mismatch")
            out = flat_out

        assert out is not None
        self.ledger.record(Requirement(
            op_id=name,
            raw_op_id=name,
            scheme=_scheme_label(engine),
            boundary="-",
            grid_shape=_shape_of(field),
            hso_dim=None,
            status="DERIVED",
            finite_ok=bool(np.all(np.isfinite(out))),
            transport=self.transport,
        ))
        return out

    def ricci_tensor(self, engine: Any, gamma: np.ndarray, *,
                     dx: Optional[float] = None) -> np.ndarray:
        """3-Ricci tensor R_{ij} of shape ``(3, 3, *spatial)``."""
        return self.curvature_tool("ricci_tensor", engine, gamma, dx=dx)

    def ricci_tensor3(self, gamma: np.ndarray, *, engine: Any = None,
                      dx: Optional[float] = None) -> np.ndarray:
        """3-Ricci tensor ``(3, 3, *spatial)`` of an optional engine."""
        eng = self.active() if engine is None else engine
        return self.ricci_tensor(eng, gamma, dx=dx if engine is not None else None)

    def d1(self, f: np.ndarray, axis: int = 0, *, engine: Any = None,
           dx: Optional[float] = None, **kwargs: Any) -> np.ndarray:
        """First spatial derivative of ``f`` along ``axis``."""
        if engine is None:
            scheme = normalize_scheme(kwargs.pop("scheme", self.default_scheme))
            engine = self.use(scheme, dx=dx)
            dx = None
        return self.diff(engine, f, axis, order=1, dx=dx, **kwargs)

    def d2(self, f: np.ndarray, axis: int = 0, *, engine: Any = None,
           dx: Optional[float] = None, **kwargs: Any) -> np.ndarray:
        """Second spatial derivative of ``f`` along ``axis``."""
        if engine is None:
            scheme = normalize_scheme(kwargs.pop("scheme", self.default_scheme))
            engine = self.use(scheme, dx=dx)
            dx = None
        return self.diff(engine, f, axis, order=2, dx=dx, **kwargs)

    def ricci3(self, gamma: np.ndarray, *, engine: Any = None,
               dx: Optional[float] = None) -> np.ndarray:
        """Alias of :meth:`ricci_tensor3`."""
        return self.ricci_tensor3(gamma, engine=engine, dx=dx)

    def ricci_scalar3(self, gamma: np.ndarray, *, engine: Any = None,
                      dx: Optional[float] = None) -> np.ndarray:
        """3-Ricci scalar of an optional engine (``engine=None`` -> the active one)."""
        R_ij = self.ricci_tensor3(gamma, engine=engine, dx=dx)
        return contract(inverse_metric(to_component_major(gamma, dim=3)), R_ij)

    def stat(self, rec: Any, field_name: str = "max_abs_residual") -> float:
        if isinstance(rec, dict):
            return float(rec[field_name])
        return float(getattr(rec, field_name))

    def trace_for_op02(self, g_ab: np.ndarray, T_ab: np.ndarray) -> np.ndarray:
        """Contract ``T_{ab}`` with ``g^{ab}``.

        Both arguments may use either axis convention; they are normalised to
        component-major ``(4, 4, *spatial)`` here so callers need not pre-flip.
        """
        return contract(inverse_metric(g_ab), to_component_major(T_ab))
