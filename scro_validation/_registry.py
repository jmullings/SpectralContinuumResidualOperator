"""Single declarative source of truth for the SCRO operator surface.

Every layer that used to carry its own operator table reads this module:

* :mod:`scro_validation.harness`      -- ``SCROHarness.op`` / ``eval`` / ``op11``
* ``server/scro_flat_interface.py``   -- the flat request dispatcher
* the validation suites              -- ``OP_01`` ... ``OP_14`` lookup

The registry is deliberately *plumbing only*: it maps a canonical operator code
onto the native method name and the keys that method takes.  It performs no
mathematics, so it respects the Golden Architectural Rule.

Two key conventions live side by side:

``args``
    Short physics symbols (``G``, ``T``, ``gamma``, ``K_tr`` ...).  This is the
    canonical spelling that new code should use.
``harness_keys``
    The historical ``scro_harness`` parameter names (``G_munu``, ``T_munu``,
    ``gamma_ij`` ...).  These remain accepted forever so that
    ``test_historical_validation.py`` never has to change.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = [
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
]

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
        "T_wave_source": ("T_wave_source",),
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


