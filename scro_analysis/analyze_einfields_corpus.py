#!/usr/bin/env python3
"""
SCRO EinFields Corpus Review (v2.0)
===================================

Dedicated analyzer for ``AndreiB137/EinFields_data`` (arXiv:2507.11589).  Strict config
normalization, closest-directory coordinate matching, full 4D C-order lattice
separability verification, metric symmetry & Lorentzian signature checks, sample
admissibility classification, and fail-closed OP_11/OP_19 gates.

v2.0 is a behaviour-preserving refactor of v1.4:

* every SCRO evaluation goes through the flat interface via ``scro_typed.ScroClient``;
* ``mypy --strict`` clean, no ``type: ignore`` comments, optional packages (huggingface_hub,
  yaml) sit behind ``importlib`` + ``Protocol``;
* CLI arguments are a frozen ``EinFieldsArgs`` dataclass; reports are ``TypedDict`` s.

``--safe-yaml`` is new and opt-in (see ``_load_config``).
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, TextIO, TypedDict

import numpy as np
from numpy.typing import NDArray

from scro_typed import (
    OP19_SECTORS,
    Boundary,
    CoordMode,
    EngineHandle,
    F64Array,
    JsonObject,
    JsonValue,
    Op19Sector,
    ResidualRecord,
    ScroClient,
    SelfCheckReport,
    StatSummary,
    StreamingStat,
    TimingAccumulator,
    TimingSummary,
    Verdict,
    as_float,
    as_mapping,
    as_str,
    dumps_line,
    evaluate_gates,
    hub_api,
    hub_download,
    jsonable,
    jsonable_object,
    now_utc_iso,
    peak_rss_mb,
    repo_item_path_size,
    write_json,
)

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent

DATASET_REPO = "AndreiB137/EinFields_data"
DEFAULT_SPACETIMES = ("Schwarzschild", "Kerr", "GW")
DEFAULT_COORDINATES = ("spherical", "kerr_schild_cartesian", "kerr_schild", "cartesian")

OP11_FD4_MIN_POINTS = 6
EXPECTED_OP11_GATES: frozenset[str] = frozenset({
    "metric_symmetry",
    "inverse_backward_err",
    "commutation",
    "trace_reversal",
})

# Upper-triangular row-major 10-component packing verified against EinFields_data
SYM10_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0), (0, 1), (0, 2), (0, 3),
    (1, 1), (1, 2), (1, 3),
    (2, 2), (2, 3),
    (3, 3),
)

# Dataset coordinate label -> OP_19 supported spatial basis (None = unsupported)
DATASET_TO_OP19_COORD_MODE: dict[str, CoordMode | None] = {
    "cartesian": "cartesian",
    "kerr_schild_cartesian": "cartesian",
    "spherical": None,
}

_ETA_CART: F64Array = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float64)

Packing = Literal["symmetric10", "flat16"]
Split = Literal["training", "validation"]
Admissibility = Literal["ADMISSIBLE", "ADMISSIBLE_OP11_ONLY", "REJECTED", "UNAVAILABLE_OFFLINE"]
InventoryStatus = Literal["PASS", "PARTIAL", "FAIL"]
RawArray = NDArray[np.generic]
Config = dict[str, object]
Configs = dict[str, Config]


# ==================================================================================================
# Report structures
# ==================================================================================================

class MetricStats(TypedDict):
    max_abs: float
    max_asymmetry: float
    min_eigenvalue: float
    max_eigenvalue: float
    min_neg_eigs_per_point: int
    max_neg_eigs_per_point: int
    min_pos_eigs_per_point: int
    max_zero_eigs_per_point: int
    lorentzian_signature_ok: bool
    max_abs_offdiag: float


class Op11GateInfo(TypedDict, total=False):
    status: str
    gate_verdict: Verdict
    max_abs_residual: float
    mean_abs_residual: float
    rms_residual: float
    gates: JsonObject
    missing_gates: list[str]
    failed_gates: JsonObject
    gates_ok: bool
    commutation_raw: JsonValue
    ricci_max_abs: JsonValue
    ricci_scalar_max_abs: JsonValue


class Op19SectorInfo(TypedDict):
    status: str
    residuals: dict[str, float]


class PreflightReport(TypedDict):
    licence_expired: bool
    self_check: JsonObject
    nan_propagation_verified: bool
    op11_minkowski: Op11GateInfo
    op11_schwarzschild: Op11GateInfo
    op11_linearised_gw: Op11GateInfo
    op19_cartesian_flat_smoke: dict[str, Op19SectorInfo]


class Catalogue(TypedDict):
    repo: str
    total_files_seen: int
    config_files: dict[str, str]
    derivative_files_skipped: int
    group_counts: dict[str, int]
    total_metric_candidates: int


class ProbeInfo(TypedDict, total=False):
    sample_id: str
    path: str
    size_bytes: int
    representation: str
    packing: str
    split: str
    companion_coords_path: str | None
    admissibility: Admissibility
    metric_error: str
    config_grid_shape: list[int] | None
    metric_raw_shape: list[int]
    metric_dtype: str
    coords_raw_shape: list[int]
    lattice_status: str
    lattice_spacings_4d: list[float] | None
    metric_shape: list[int]
    error: str


class MetricSampleRecord(TypedDict):
    admissibility: Admissibility
    sample_id: str
    spacetime: str
    coordinates_dataset_label: str
    op19_coord_mode: CoordMode | None
    representation: str
    packing: str
    split: str
    path: str
    metric_shape: list[int]
    grid_extent_min: int
    time_slice_index: int | None
    dx: list[float]
    dx_source: str
    K_source: str
    boundary: Boundary
    metric_stats: MetricStats
    op11: Op11GateInfo
    op19: JsonObject


class GroupStats(TypedDict):
    samples_attempted: int
    samples_ok: int
    samples_unavailable_offline: int
    samples_rejected: int
    bytes_processed: int


class StreamingReport(TypedDict):
    groups: dict[str, GroupStats]
    admissibility_counts: dict[str, int]
    bytes_processed: int
    samples_attempted: int
    samples_ok: int
    samples_unavailable_offline: int
    samples_rejected: int


class CheckpointAnalysis(TypedDict):
    total_samples: int
    by_group: dict[str, dict[str, StatSummary]]
    op11_verdicts: NotRequired[dict[str, int]]
    op11_gate_failures: NotRequired[dict[str, int]]


# ==================================================================================================
# Engines
# ==================================================================================================

@dataclass(frozen=True)
class ScroEngines:
    fd4: EngineHandle
    fd6: EngineHandle
    fft: EngineHandle
    fd4_metric: EngineHandle


def create_scro_engines(client: ScroClient, dx: float) -> ScroEngines:
    # fd4 and fd4_metric share (scheme, dx, target_dim) and therefore one pooled engine.
    return ScroEngines(
        fd4=client.engine("StandardGridSCRO", dx, 9),
        fd6=client.engine("HighOrderFD6SCRO", dx, 9),
        fft=client.engine("FourierSpectralSCRO", dx, 9),
        fd4_metric=client.engine("StandardGridSCRO", dx, 9),
    )


def _is_offline_cache_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    msg = str(exc).lower()
    return (
        "LocalEntryNotFoundError" in name
        or "local_files_only" in msg
        or "cannot find the requested files in the disk cache" in msg
    )


# ==================================================================================================
# Metric Validation & Fail-Closed Gate Inspection
# ==================================================================================================

def validate_metric_tensor(metric: F64Array, sym_rtol: float = 1e-10) -> MetricStats:
    if metric.ndim != 5 or metric.shape[:2] != (4, 4):
        raise ValueError(f"metric must be shaped (4, 4, nx, ny, nz), got {metric.shape}")
    if not np.all(np.isfinite(metric)):
        raise ValueError("metric contains non-finite entries")

    max_abs = float(np.max(np.abs(metric)))
    asymmetry = float(np.max(np.abs(metric - np.swapaxes(metric, 0, 1))))
    tol = sym_rtol * max(1.0, max_abs)
    if asymmetry > tol:
        raise ValueError(f"Metric is not symmetric: max |g - g^T|={asymmetry:.3e} > tol={tol:.3e}")

    eigvals = np.linalg.eigvalsh(np.moveaxis(metric, (0, 1), (-2, -1)))
    eps_eig = 1e-12 * max(1.0, max_abs)
    n_neg = np.sum(eigvals < -eps_eig, axis=-1)
    n_pos = np.sum(eigvals > eps_eig, axis=-1)
    n_zero = np.sum(np.abs(eigvals) <= eps_eig, axis=-1)
    lorentzian_ok = bool(np.all((n_neg == 1) & (n_pos == 3) & (n_zero == 0)))

    offdiag_mask = (1.0 - np.eye(4)).reshape((4, 4, 1, 1, 1))
    return {
        "max_abs": max_abs,
        "max_asymmetry": asymmetry,
        "min_eigenvalue": float(np.min(eigvals)),
        "max_eigenvalue": float(np.max(eigvals)),
        "min_neg_eigs_per_point": int(np.min(n_neg)),
        "max_neg_eigs_per_point": int(np.max(n_neg)),
        "min_pos_eigs_per_point": int(np.min(n_pos)),
        "max_zero_eigs_per_point": int(np.max(n_zero)),
        "lorentzian_signature_ok": lorentzian_ok,
        "max_abs_offdiag": float(np.max(np.abs(metric * offdiag_mask))),
    }


def inspect_op11_gates(rec: ResidualRecord) -> Op11GateInfo:
    ev = evaluate_gates(rec.metadata, EXPECTED_OP11_GATES)
    return {
        "status": rec.status,
        "gate_verdict": ev.verdict,
        "max_abs_residual": rec.max_abs_residual,
        "mean_abs_residual": rec.mean_abs_residual,
        "rms_residual": rec.rms_residual,
        "gates": ev.gates,
        "missing_gates": ev.missing,
        "failed_gates": ev.failed,
        "gates_ok": ev.ok,
        "commutation_raw": jsonable(rec.metadata.get("commutation")),
        "ricci_max_abs": jsonable(rec.metadata.get("ricci_max_abs")),
        "ricci_scalar_max_abs": jsonable(rec.metadata.get("ricci_scalar_max_abs")),
    }


# ==================================================================================================
# Stage 1: Fail-Closed Pre-Flight
# ==================================================================================================

def _build_minkowski(grid_shape: tuple[int, ...]) -> F64Array:
    g = np.zeros((4, 4) + grid_shape, dtype=np.float64)
    for i in range(4):
        g[i, i] = -1.0 if i == 0 else 1.0
    return g


def _build_schwarzschild(r: F64Array, theta: F64Array, phi: F64Array, M: float = 1.0) -> F64Array:
    R, TH, _ = np.meshgrid(r, theta, phi, indexing="ij")
    f = 1.0 - 2.0 * M / R
    if np.any(f <= 0.0):
        raise ValueError("Schwarzschild preflight grid crosses horizon; start r > 2M")
    g = np.zeros((4, 4) + R.shape, dtype=np.float64)
    g[0, 0] = -f
    g[1, 1] = 1.0 / f
    g[2, 2] = R * R
    g[3, 3] = (R * np.sin(TH)) ** 2
    return g


def _build_linearised_gw(
    t: float, x: F64Array, y: F64Array, z: F64Array,
    A: float = 1e-4, k: float = 2.0 * math.pi,
) -> tuple[F64Array, F64Array, F64Array]:
    _, _, Z = np.meshgrid(x, y, z, indexing="ij")
    phase = k * (Z - t)
    h_val = A * np.cos(phase)
    dt_val = A * k * np.sin(phase)
    dtt_val = -A * (k ** 2) * np.cos(phase)

    shape = (4, 4) + Z.shape
    g = np.broadcast_to(_ETA_CART.reshape((4, 4, 1, 1, 1)), shape).copy()
    g[1, 1] += h_val
    g[2, 2] -= h_val

    dt_g = np.zeros(shape, dtype=np.float64)
    dt_g[1, 1] = dt_val
    dt_g[2, 2] = -dt_val

    dtt_g = np.zeros(shape, dtype=np.float64)
    dtt_g[1, 1] = dtt_val
    dtt_g[2, 2] = -dtt_val
    return g, dt_g, dtt_g


def run_preflight_controls(client: ScroClient) -> PreflightReport:
    client.ensure_licence_valid()

    dx = 0.1
    engines = create_scro_engines(client, dx)
    self_check: SelfCheckReport = client.self_check(engines.fd4, verbose=False)
    if self_check.warnings_count != 0:
        raise RuntimeError(f"SCRO self-check emitted warnings: {self_check.raw}")
    if self_check.max_trace_error >= 1e-12:
        raise RuntimeError(f"SCRO self-check trace error too high: {self_check.raw}")

    nan_field = np.zeros((4, 4, 4, 4), dtype=np.float64)
    nan_field[0, 0, 0, 0] = np.nan
    nan_rec = client.op07(engines.fd4, cov_div_T_nu=nan_field)
    if math.isfinite(nan_rec.max_abs_residual):
        raise AssertionError("SCRO silently zeroed a NaN residual during pre-flight check")

    # 1. Minkowski OP_11
    minkowski = _build_minkowski((16, 16, 16))
    rec_flat = client.op11(
        engines.fd4_metric, g_munu=minkowski, dx=dx, boundary="periodic", method="direct",
    )
    flat_info = inspect_op11_gates(rec_flat)
    if not flat_info["gates_ok"] or flat_info["max_abs_residual"] > 1e-10:
        raise AssertionError(f"OP_11 Minkowski preflight failed: {flat_info}")

    # 2. 3D Schwarzschild OP_11
    r = np.linspace(4.0, 10.0, 16)
    theta = np.linspace(0.5, 2.5, 12)
    phi = np.linspace(0.2, 2.2, 12)
    dx_schw = [float(r[1] - r[0]), float(theta[1] - theta[0]), float(phi[1] - phi[0])]
    schwarz = _build_schwarzschild(r, theta, phi, M=1.0)
    rec_schw = client.op11(
        engines.fd4_metric, g_munu=schwarz, dx=dx_schw, boundary="one_sided", method="direct",
    )
    schw_info = inspect_op11_gates(rec_schw)
    schw_res = schw_info["max_abs_residual"]
    if not schw_info["gates_ok"] or not (math.isfinite(schw_res) and schw_res > 0.0):
        raise AssertionError(f"OP_11 Schwarzschild preflight failed: {schw_info}")

    # 3. 3D Linearised GW OP_11
    n_gw = 16
    h_gw = 1.0 / n_gw
    x = np.linspace(0.0, 1.0, n_gw, endpoint=False)
    gw, dt_gw, dtt_gw = _build_linearised_gw(t=0.0, x=x, y=x, z=x)
    rec_gw = client.op11(
        engines.fd4_metric, g_munu=gw, dt_g=dt_gw, dtt_g=dtt_gw,
        dx=[h_gw, h_gw, h_gw], boundary="periodic", method="direct",
    )
    gw_info = inspect_op11_gates(rec_gw)
    if not gw_info["gates_ok"] or not math.isfinite(gw_info["max_abs_residual"]):
        raise AssertionError(f"OP_11 linearised GW preflight failed: {gw_info}")

    # 4. OP_19 flat Cartesian smoke.
    #    ADM_31's combined_max_abs includes OP_14(gamma, K), which reports ||gamma||_inf = 1.0 on
    #    Minkowski (cf. test_ADM_validation.py), so for ADM_31 we assert H == 0 and M == 0 and for
    #    Z4 we assert combined_max_abs == 0.
    gamma_flat = np.ascontiguousarray(minkowski[1:4, 1:4])
    K_flat = np.zeros_like(gamma_flat)
    op19_results: dict[str, Op19SectorInfo] = {}
    sectors: tuple[Op19Sector, ...] = ("ADM_31", "Z4")
    for sector in sectors:
        r19 = client.op19(
            engines.fd4_metric, sector=sector, gamma_ij=gamma_flat, K_ij=K_flat,
            coord_mode="cartesian", boundary="periodic", dx=dx,
        )
        if r19.status != "PASS":
            raise AssertionError(f"OP_19 flat smoke {sector} status != PASS: {r19.status}")
        if sector == "ADM_31":
            if r19.residuals.get("hamiltonian_max_abs", 1.0) > 1e-12 or r19.residuals.get("momentum_max_abs", 1.0) > 1e-12:
                raise AssertionError(f"OP_19 ADM_31 flat H/M != 0: {dict(r19.residuals)}")
        elif r19.max_abs_residual > 1e-12:
            raise AssertionError(f"OP_19 Z4 flat != 0: {dict(r19.residuals)}")
        op19_results[sector] = {"status": r19.status, "residuals": dict(r19.residuals)}

    return {
        "licence_expired": False,
        "self_check": self_check.raw,
        "nan_propagation_verified": True,
        "op11_minkowski": flat_info,
        "op11_schwarzschild": schw_info,
        "op11_linearised_gw": gw_info,
        "op19_cartesian_flat_smoke": op19_results,
    }


# ==================================================================================================
# Stage 2: Catalogue Discovery & Strict Closest-Ancestor Coordinate Matching
# ==================================================================================================

@dataclass(frozen=True)
class SampleDescriptor:
    path: str
    size_bytes: int
    spacetime: str
    coordinates: str          # preserved dataset label (e.g. "kerr_schild_cartesian")
    representation: str       # "full_flatten" or "distortion"
    packing: Packing
    split: Split
    companion_coords_path: str | None
    coords_match_error: str | None
    config_path: str | None

    @property
    def sample_id(self) -> str:
        return f"{self.spacetime}/{self.coordinates}/{self.representation}/{self.packing}/{self.split}"


def _match_spacetime_coords(
    path: str, spacetimes: Sequence[str], coordinates: Sequence[str]
) -> tuple[str, str] | None:
    lower = path.lower()
    st = next((s for s in spacetimes if s.lower() in lower), None)
    # Longest coordinate match first so "kerr_schild_cartesian" beats "cartesian"
    ordered_coords = sorted(coordinates, key=len, reverse=True)
    co = next((c for c in ordered_coords if c.lower() in lower), None)
    if co is None and "kerrschild" in lower.replace("_", "").replace("-", ""):
        co = "kerr_schild_cartesian" if "kerr_schild_cartesian" in lower else "kerr_schild"
    if st is not None and co is not None:
        return st, co
    return None


def _pick_closest_coords(
    metric_path: str, coord_paths: Sequence[str], split: Split
) -> tuple[str | None, str | None]:
    """Find the unique coordinate file in the closest ancestor directory matching split."""
    split_tok = "train" if split == "training" else "val"

    for anc in Path(metric_path).parents:
        anc_str = str(anc)
        if anc_str == ".":
            continue
        in_subtree = [cp for cp in coord_paths if str(Path(cp).parent) == anc_str]
        if not in_subtree:
            continue
        matching_split = [cp for cp in in_subtree if split_tok in Path(cp).stem.lower()]
        if len(matching_split) == 1:
            return matching_split[0], None
        if len(matching_split) > 1:
            return None, f"ambiguous_coords_in_{anc_str}: {matching_split}"
        return None, f"no_{split_tok}_coords_in_{anc_str}: available={in_subtree}"
    return None, f"no_companion_coords_found_for_{metric_path}"


def discover_einfields_catalog(
    spacetimes: Sequence[str],
    coordinates: Sequence[str],
    include_distortion: bool = False,
) -> tuple[list[SampleDescriptor], Catalogue]:
    api = hub_api()
    all_files: list[tuple[str, int]] = []
    all_coord_paths: list[str] = []
    configs: dict[str, str] = {}

    for item in api.list_repo_tree(repo_id=DATASET_REPO, repo_type="dataset", recursive=True):
        path, size = repo_item_path_size(item)
        if not path or not size:
            continue
        all_files.append((path, size))
        p = Path(path)
        st_key = path.split("/")[0].lower()
        if p.name.lower() in ("config.yml", "config.yaml"):
            configs[st_key] = path
        elif p.suffix == ".npy" and p.stem.lower().startswith("coords"):
            all_coord_paths.append(path)

    groups: dict[tuple[str, str], list[SampleDescriptor]] = defaultdict(list)
    skipped_derivatives: list[str] = []

    for path, size in sorted(all_files):
        p = Path(path)
        if p.suffix != ".npy":
            continue
        if p.name.lower() != "metric.npy":
            if p.stem.lower() in ("hessian", "jacobian"):
                skipped_derivatives.append(path)
            continue
        match = _match_spacetime_coords(path, spacetimes, coordinates)
        if match is None:
            continue
        st, co = match
        parts = [pt.lower() for pt in p.parts]
        rep = "distortion" if "distortion" in parts else ("full_flatten" if "full_flatten" in parts else "unknown")
        if rep == "distortion" and not include_distortion:
            continue
        packing: Packing = "symmetric10" if "symmetric" in parts else "flat16"
        split: Split = "validation" if "validation" in parts else "training"
        st_key = path.split("/")[0].lower()

        comp_coords, coords_err = _pick_closest_coords(path, all_coord_paths, split)
        groups[(st, co)].append(SampleDescriptor(
            path=path,
            size_bytes=size,
            spacetime=st,
            coordinates=co,
            representation=rep,
            packing=packing,
            split=split,
            companion_coords_path=comp_coords,
            coords_match_error=coords_err,
            config_path=configs.get(st_key),
        ))

    samples: list[SampleDescriptor] = []
    for key in sorted(groups):
        groups[key].sort(key=lambda s: (0 if s.packing == "symmetric10" else 1, 0 if s.split == "training" else 1, s.path))
        samples.extend(groups[key])

    catalogue: Catalogue = {
        "repo": DATASET_REPO,
        "total_files_seen": len(all_files),
        "config_files": configs,
        "derivative_files_skipped": len(skipped_derivatives),
        "group_counts": {f"{st}/{co}": len(v) for (st, co), v in sorted(groups.items())},
        "total_metric_candidates": len(samples),
    }
    return samples, catalogue


# ==================================================================================================
# Stage 3 & 4: Config, Full Lattice Separability & Metric Unpacking
# ==================================================================================================

def _load_config(
    config_path: str | None, local_files_only: bool = False, *, safe_yaml: bool = False
) -> Config:
    """Load a spacetime ``config.yml``.

    NOTE: the default ``yaml.unsafe_load`` is preserved from v1.4 because the dataset configs
    may carry python-specific YAML tags.  It will execute constructors named in the file, so
    only use it on a repository you trust; pass ``safe_yaml=True`` (``--safe-yaml``) to use
    ``yaml.safe_load`` instead.  A config that safe_load cannot parse degrades to ``{"_raw":
    text}`` and every sample from that spacetime is then rejected (fail-closed).
    """
    if not config_path:
        return {}
    local = hub_download(DATASET_REPO, config_path, local_files_only=local_files_only)
    text = Path(local).read_text(encoding="utf-8")
    try:
        yaml = importlib.import_module("yaml")
        loaded: object = yaml.safe_load(text) if safe_yaml else yaml.unsafe_load(text)
        if not isinstance(loaded, Mapping):
            raise TypeError("config is not a mapping")
        return {str(k): v for k, v in loaded.items()}
    except Exception:  # noqa: BLE001
        return {"_raw": text}


def _grid_shape(cfg: Mapping[str, object]) -> tuple[int, ...] | None:
    """Validated ``grid_shape`` from a config, or ``None`` if absent/malformed."""
    raw = cfg.get("grid_shape")
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    dims: list[int] = []
    for v in raw:
        if isinstance(v, bool):
            return None
        if isinstance(v, (int, np.integer)):
            dims.append(int(v))
        elif isinstance(v, float) and v.is_integer():
            dims.append(int(v))
        else:
            return None
    return tuple(dims)


def _validate_point_metric_shape(m_arr: RawArray, grid_shape_4d: Sequence[int], packing: Packing) -> None:
    expected_n = int(np.prod(grid_shape_4d))
    if m_arr.ndim != 2:
        raise ValueError(f"Metric must be a 2D point-tensor array, got {m_arr.shape}")
    if m_arr.shape[0] != expected_n:
        raise ValueError(f"Metric point count {m_arr.shape[0]} != grid size {expected_n}")
    if m_arr.shape[1] not in (10, 16):
        raise ValueError(f"Expected 10 or 16 metric components, got {m_arr.shape[1]}")
    if packing == "symmetric10" and m_arr.shape[1] != 10:
        raise ValueError(f"Path packing symmetric10 conflicts with width {m_arr.shape[1]}")
    if packing == "flat16" and m_arr.shape[1] != 16:
        raise ValueError(f"Path packing flat16 conflicts with width {m_arr.shape[1]}")


def _unpack_einfields_points(flat_arr: RawArray, packing: Packing) -> F64Array:
    n = flat_arr.shape[0]
    if flat_arr.shape[1] == 16:
        return np.asarray(flat_arr, dtype=np.float64).reshape(n, 4, 4)
    out = np.empty((n, 4, 4), dtype=np.float64)
    for col_idx, (i, j) in enumerate(SYM10_PAIRS):
        out[:, i, j] = flat_arr[:, col_idx]
        if i != j:
            out[:, j, i] = flat_arr[:, col_idx]
    return out


def _verify_coords_lattice(
    coords_flat: RawArray, grid_shape_4d: Sequence[int]
) -> tuple[list[float] | None, str]:
    """Verify (N, 4) coords form a full separable uniform C-order 4D lattice."""
    if len(grid_shape_4d) != 4:
        return None, f"unexpected_grid_shape_{list(grid_shape_4d)}"
    expected_n = int(np.prod(grid_shape_4d))
    if coords_flat.shape != (expected_n, 4):
        return None, f"coords_shape_{list(coords_flat.shape)}_mismatch_{expected_n}"

    c4 = np.asarray(coords_flat, dtype=np.float64).reshape(tuple(grid_shape_4d) + (4,))
    spacings: list[float] = []
    for ax, dim in enumerate(grid_shape_4d):
        sl: list[int | slice] = [0, 0, 0, 0, ax]
        sl[ax] = slice(None)
        axis_1d = np.asarray(c4[tuple(sl)], dtype=np.float64)

        bshape = [1, 1, 1, 1]
        bshape[ax] = int(dim)
        # Full C-order tensor-product separability check across all N points
        if not np.allclose(c4[..., ax], axis_1d.reshape(bshape), rtol=1e-6, atol=1e-12):
            return None, f"non_separable_or_non_c_order_axis_{ax}"

        if dim <= 1:
            spacings.append(0.0)
            continue
        diffs = np.diff(axis_1d)
        if diffs.size == 0 or not np.all(diffs > 0.0):
            return None, f"non_monotonic_axis_{ax}"
        d0 = float(diffs[0])
        if np.max(np.abs(diffs - d0)) > 1e-5 * abs(d0):
            return None, f"non_uniform_axis_{ax}"
        spacings.append(d0)
    return spacings, "coords_separable_uniform_lattice_verified"


def _background_for_distortion(coords_4d: F64Array, coordinates: str) -> F64Array:
    grid = coords_4d.shape[:-1]
    bg = np.zeros((4, 4) + grid, dtype=np.float64)
    bg[0, 0] = -1.0
    bg[1, 1] = 1.0
    if coordinates.lower() == "spherical":
        r = coords_4d[..., 1]
        th = coords_4d[..., 2]
        bg[2, 2] = r * r
        bg[3, 3] = (r * np.sin(th)) ** 2
    else:
        bg[2, 2] = 1.0
        bg[3, 3] = 1.0
    return bg


def probe_sample_schema(
    sample: SampleDescriptor, configs: Mapping[str, Config], local_files_only: bool = False
) -> ProbeInfo:
    info: ProbeInfo = {
        "sample_id": sample.sample_id,
        "path": sample.path,
        "size_bytes": sample.size_bytes,
        "representation": sample.representation,
        "packing": sample.packing,
        "split": sample.split,
        "companion_coords_path": sample.companion_coords_path,
        "admissibility": "REJECTED",
    }
    if sample.coords_match_error:
        info["metric_error"] = sample.coords_match_error
        return info

    grid_shape = _grid_shape(configs.get(sample.spacetime.lower(), {}))
    info["config_grid_shape"] = list(grid_shape) if grid_shape is not None else None
    if not grid_shape:
        info["metric_error"] = f"missing config grid_shape for {sample.spacetime.lower()}"
        return info

    try:
        m_local = hub_download(DATASET_REPO, sample.path, local_files_only=local_files_only)
        m_arr: RawArray = np.load(m_local, mmap_mode="r")
        info["metric_raw_shape"] = list(m_arr.shape)
        info["metric_dtype"] = str(m_arr.dtype)
        _validate_point_metric_shape(m_arr, grid_shape, sample.packing)

        if sample.companion_coords_path is None:
            raise ValueError(f"Missing companion coords for {sample.sample_id}")
        c_local = hub_download(DATASET_REPO, sample.companion_coords_path, local_files_only=local_files_only)
        c_arr: RawArray = np.load(c_local, mmap_mode="r")
        info["coords_raw_shape"] = list(c_arr.shape)
        spacings, lattice_status = _verify_coords_lattice(c_arr, grid_shape)
        info["lattice_status"] = lattice_status
        info["lattice_spacings_4d"] = spacings
        if spacings is not None:
            info["metric_shape"] = [4, 4] + [int(d) for d in grid_shape if d > 1]
            info["admissibility"] = (
                "ADMISSIBLE"
                if DATASET_TO_OP19_COORD_MODE.get(sample.coordinates.lower()) is not None
                else "ADMISSIBLE_OP11_ONLY"
            )
    except Exception as exc:  # noqa: BLE001
        if _is_offline_cache_error(exc):
            info["admissibility"] = "UNAVAILABLE_OFFLINE"
        info["error"] = repr(exc)
    return info


@dataclass
class LoadedSample:
    sample: SampleDescriptor
    metric_3d: F64Array
    dt_g: F64Array | None
    dtt_g: F64Array | None
    gamma_3d: F64Array
    K_3d: F64Array | None
    K_source: str
    dx_3d: list[float]
    dx_source: str
    metric_stats: MetricStats
    time_slice_index: int | None


def load_and_normalise_sample(
    sample: SampleDescriptor,
    configs: Mapping[str, Config],
    grid_stride: int = 1,
    local_files_only: bool = False,
) -> LoadedSample:
    if sample.coords_match_error or not sample.companion_coords_path:
        raise ValueError(sample.coords_match_error or f"Missing companion coords for {sample.sample_id}")

    grid_shape_4d = _grid_shape(configs.get(sample.spacetime.lower(), {}))
    if not grid_shape_4d or len(grid_shape_4d) != 4:
        raise ValueError(f"Missing 4D grid_shape in config for {sample.spacetime.lower()}")

    c_local = hub_download(DATASET_REPO, sample.companion_coords_path, local_files_only=local_files_only)
    c_flat: RawArray = np.load(c_local, allow_pickle=False)
    spacings_4d, lattice_status = _verify_coords_lattice(c_flat, grid_shape_4d)
    if spacings_4d is None:
        raise ValueError(f"Cannot evaluate finite differences on {sample.sample_id}: {lattice_status}")

    m_local = hub_download(DATASET_REPO, sample.path, local_files_only=local_files_only)
    m_flat: RawArray = np.load(m_local, allow_pickle=False)
    _validate_point_metric_shape(m_flat, grid_shape_4d, sample.packing)
    g_pts = _unpack_einfields_points(m_flat, sample.packing)

    nt, nx, ny, nz = grid_shape_4d
    g_6d: F64Array = np.moveaxis(g_pts.reshape(nt, nx, ny, nz, 4, 4), (-2, -1), (0, 1))
    if sample.representation == "distortion":
        c_4d = np.asarray(c_flat, dtype=np.float64).reshape(nt, nx, ny, nz, 4)
        g_6d = g_6d + _background_for_distortion(c_4d, sample.coordinates)

    dt_g: F64Array | None = None
    dtt_g: F64Array | None = None
    t_idx: int | None = None
    if nt == 1:
        g_3d: F64Array = np.ascontiguousarray(g_6d[:, :, 0, :, :, :])
        if sample.spacetime.lower() in ("schwarzschild", "kerr"):
            dt_g = np.zeros_like(g_3d)
            dtt_g = np.zeros_like(g_3d)
    elif nt >= 5:
        t_idx = nt // 2
        dt_step = spacings_4d[0]
        g_3d = np.ascontiguousarray(g_6d[:, :, t_idx, :, :, :])
        g_m2, g_m1, g_p1, g_p2 = (
            g_6d[:, :, t_idx - 2, ...], g_6d[:, :, t_idx - 1, ...],
            g_6d[:, :, t_idx + 1, ...], g_6d[:, :, t_idx + 2, ...],
        )
        dt_g = np.ascontiguousarray((-g_p2 + 8.0 * g_p1 - 8.0 * g_m1 + g_m2) / (12.0 * dt_step))
        dtt_g = np.ascontiguousarray(
            (-g_p2 + 16.0 * g_p1 - 30.0 * g_3d + 16.0 * g_m1 - g_m2) / (12.0 * dt_step * dt_step)
        )
    else:
        raise ValueError(f"Unsupported temporal extent nt={nt} for {sample.sample_id}")

    strides = [grid_stride if (dim // grid_stride) >= OP11_FD4_MIN_POINTS else 1 for dim in (nx, ny, nz)]
    sl = (slice(None), slice(None), slice(None, None, strides[0]), slice(None, None, strides[1]), slice(None, None, strides[2]))
    g_3d = np.ascontiguousarray(g_3d[sl])
    if dt_g is not None:
        dt_g = np.ascontiguousarray(dt_g[sl])
    if dtt_g is not None:
        dtt_g = np.ascontiguousarray(dtt_g[sl])

    dx_3d = [spacings_4d[1] * strides[0], spacings_4d[2] * strides[1], spacings_4d[3] * strides[2]]
    metric_stats = validate_metric_tensor(g_3d)
    gamma_3d: F64Array = np.ascontiguousarray(g_3d[1:4, 1:4])

    K_3d: F64Array | None
    if sample.spacetime.lower() == "schwarzschild" and sample.coordinates.lower() == "spherical":
        K_3d = np.zeros_like(gamma_3d)
        K_source = "K_static_schwarzschild_zero"
    else:
        K_3d = None
        K_source = "K_not_supplied"

    return LoadedSample(
        sample=sample,
        metric_3d=g_3d,
        dt_g=dt_g,
        dtt_g=dtt_g,
        gamma_3d=gamma_3d,
        K_3d=K_3d,
        K_source=K_source,
        dx_3d=dx_3d,
        dx_source=f"{lattice_status}_strides={strides}",
        metric_stats=metric_stats,
        time_slice_index=t_idx,
    )


def evaluate_metric_sample(
    client: ScroClient,
    engines: ScroEngines,
    loaded: LoadedSample,
    *,
    boundary: Boundary,
    include_op11: bool,
    include_op19: bool,
    op19_sectors: Sequence[Op19Sector],
    timings: TimingAccumulator | None = None,
) -> MetricSampleRecord:
    op11_payload: Op11GateInfo = {}
    if include_op11:
        t0 = time.perf_counter()
        rec_op11 = client.op11(
            engines.fd4_metric, g_munu=loaded.metric_3d, dt_g=loaded.dt_g, dtt_g=loaded.dtt_g,
            dx=loaded.dx_3d, boundary=boundary, method="direct",
        )
        if timings:
            timings.record("op_11", time.perf_counter() - t0)
        op11_payload = inspect_op11_gates(rec_op11)

    op19_payload: JsonObject = {}
    op19_coord_mode = DATASET_TO_OP19_COORD_MODE.get(loaded.sample.coordinates.lower())
    op19_evaluated = False
    if include_op19:
        iso = all(abs(d - loaded.dx_3d[0]) <= 1e-9 * loaded.dx_3d[0] for d in loaded.dx_3d)
        if op19_coord_mode is None:
            op19_payload = {"status": "NOT_EVALUATED", "reason": f"op19_unsupported_dataset_coords:{loaded.sample.coordinates}"}
        elif loaded.K_3d is None:
            op19_payload = {"status": "NOT_EVALUATED", "reason": f"op19_extrinsic_curvature:{loaded.K_source}"}
        elif not iso:
            op19_payload = {"status": "NOT_EVALUATED", "reason": f"op19_requires_isotropic_dx:{loaded.dx_3d}"}
        else:
            op19_evaluated = True
            for sector in op19_sectors:
                t0 = time.perf_counter()
                r19 = client.op19(
                    engines.fd4_metric, sector=sector, gamma_ij=loaded.gamma_3d, K_ij=loaded.K_3d,
                    coord_mode=op19_coord_mode, boundary=boundary, dx=float(loaded.dx_3d[0]),
                )
                op19_payload[sector] = {
                    "status": r19.status,
                    "max_abs_residual": r19.max_abs_residual,
                    "residuals": dict(r19.residuals),
                }
                if timings:
                    timings.record(f"op_19_{sector}", time.perf_counter() - t0)

    admissibility: Admissibility = "ADMISSIBLE" if (not include_op19 or op19_evaluated) else "ADMISSIBLE_OP11_ONLY"
    return {
        "admissibility": admissibility,
        "sample_id": loaded.sample.sample_id,
        "spacetime": loaded.sample.spacetime,
        "coordinates_dataset_label": loaded.sample.coordinates,
        "op19_coord_mode": op19_coord_mode,
        "representation": loaded.sample.representation,
        "packing": loaded.sample.packing,
        "split": loaded.sample.split,
        "path": loaded.sample.path,
        "metric_shape": list(loaded.metric_3d.shape),
        "grid_extent_min": int(min(loaded.metric_3d.shape[2:])),
        "time_slice_index": loaded.time_slice_index,
        "dx": loaded.dx_3d,
        "dx_source": loaded.dx_source,
        "K_source": loaded.K_source,
        "boundary": boundary,
        "metric_stats": loaded.metric_stats,
        "op11": op11_payload,
        "op19": op19_payload,
    }


@dataclass(frozen=True)
class StreamConfig:
    grid_stride: int
    boundary: Boundary
    max_samples_per_group: int
    max_bytes_budget: int | None
    include_op11: bool
    include_op19: bool
    op19_sectors: Sequence[Op19Sector]
    local_files_only: bool


def _progress_line(idx: int, total: int, rec: MetricSampleRecord) -> str:
    head = f"  [{idx}/{total}] {rec['sample_id']}: {rec['admissibility']}"
    op11 = rec["op11"]
    if not op11:
        return f"{head} OP11=skip"
    return f"{head} OP11={op11['max_abs_residual']:.3e} ({op11['gate_verdict']})"


def stream_einfields_corpus(
    client: ScroClient,
    engines: ScroEngines,
    samples: Sequence[SampleDescriptor],
    configs: Mapping[str, Config],
    cfg: StreamConfig,
    *,
    checkpoint_fh: TextIO,
    timings: TimingAccumulator,
) -> tuple[StreamingReport, int]:
    by_group: dict[tuple[str, str], list[SampleDescriptor]] = defaultdict(list)
    for s in samples:
        by_group[(s.spacetime, s.coordinates)].append(s)

    selected: list[SampleDescriptor] = []
    bytes_planned = 0
    for key in sorted(by_group):
        for s in by_group[key][: cfg.max_samples_per_group]:
            if cfg.max_bytes_budget is not None and (bytes_planned + s.size_bytes) > cfg.max_bytes_budget:
                continue
            selected.append(s)
            bytes_planned += s.size_bytes

    print(f"  [stream] {len(selected)} samples selected ({bytes_planned / (1024**2):.1f} MB download budget planned)", flush=True)

    admissibility_counts: Counter[str] = Counter()
    group_stats: dict[str, GroupStats] = defaultdict(lambda: {
        "samples_attempted": 0, "samples_ok": 0, "samples_unavailable_offline": 0,
        "samples_rejected": 0, "bytes_processed": 0,
    })

    for idx, sample in enumerate(selected, start=1):
        gkey = f"{sample.spacetime}/{sample.coordinates}"
        group_stats[gkey]["samples_attempted"] += 1
        try:
            t0 = time.perf_counter()
            loaded = load_and_normalise_sample(
                sample, configs, grid_stride=cfg.grid_stride, local_files_only=cfg.local_files_only
            )
            timings.record("load_sample", time.perf_counter() - t0)

            rec = evaluate_metric_sample(
                client, engines, loaded,
                boundary=cfg.boundary,
                include_op11=cfg.include_op11,
                include_op19=cfg.include_op19,
                op19_sectors=cfg.op19_sectors,
                timings=timings,
            )
            checkpoint_fh.write(dumps_line(rec) + "\n")
            checkpoint_fh.flush()

            admissibility_counts[rec["admissibility"]] += 1
            group_stats[gkey]["samples_ok"] += 1
            group_stats[gkey]["bytes_processed"] += sample.size_bytes
            print(_progress_line(idx, len(selected), rec), flush=True)
        except Exception as exc:  # noqa: BLE001
            if _is_offline_cache_error(exc):
                admissibility_counts["UNAVAILABLE_OFFLINE"] += 1
                group_stats[gkey]["samples_unavailable_offline"] += 1
                status_tag = "UNAVAILABLE_OFFLINE"
            else:
                admissibility_counts["REJECTED"] += 1
                group_stats[gkey]["samples_rejected"] += 1
                status_tag = "REJECTED"
            print(f"  [{idx}/{len(selected)}] {sample.sample_id}: {status_tag} ({exc!r})", flush=True)

    return {
        "groups": dict(group_stats),
        "admissibility_counts": dict(admissibility_counts),
        "bytes_processed": sum(g["bytes_processed"] for g in group_stats.values()),
        "samples_attempted": sum(g["samples_attempted"] for g in group_stats.values()),
        "samples_ok": sum(g["samples_ok"] for g in group_stats.values()),
        "samples_unavailable_offline": sum(g["samples_unavailable_offline"] for g in group_stats.values()),
        "samples_rejected": sum(g["samples_rejected"] for g in group_stats.values()),
    }, bytes_planned


def aggregate_metric_checkpoint(checkpoint_path: Path) -> CheckpointAnalysis:
    if not checkpoint_path.exists():
        return {"total_samples": 0, "by_group": {}}

    by_group: dict[str, dict[str, StreamingStat]] = defaultdict(dict)

    def add(bucket: dict[str, StreamingStat], key: str, value: object) -> None:
        v = as_float(value)  # non-finite values are serialised as null and skipped
        if v is None:
            return
        st = bucket.get(key)
        if st is None:
            st = StreamingStat()
            bucket[key] = st
        st.add(v)

    total = 0
    verdict_counts: Counter[str] = Counter()
    gate_failures: Counter[str] = Counter()

    with open(checkpoint_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            parsed: object = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError(f"checkpoint line is not a JSON object: {line[:80]!r}")
            row = jsonable_object(parsed)
            total += 1
            key = f"{as_str(row.get('spacetime'))}/{as_str(row.get('coordinates_dataset_label'))}"
            bucket = by_group[key]
            stats = as_mapping(row.get("metric_stats"))
            add(bucket, "grid_extent_min", row.get("grid_extent_min"))
            add(bucket, "metric_min_eigenvalue", stats.get("min_eigenvalue"))
            add(bucket, "metric_max_eigenvalue", stats.get("max_eigenvalue"))
            op11 = as_mapping(row.get("op11"))
            if op11:
                verdict_counts[as_str(op11.get("gate_verdict")) or "NOT_EVALUATED"] += 1
                add(bucket, "op11_max_abs_residual", op11.get("max_abs_residual"))
                add(bucket, "op11_ricci_max_abs", op11.get("ricci_max_abs"))
                for gname in as_mapping(op11.get("failed_gates")):
                    gate_failures[gname] += 1

    return {
        "total_samples": total,
        "op11_verdicts": dict(verdict_counts),
        "op11_gate_failures": dict(gate_failures),
        "by_group": {k: {m: s.to_dict() for m, s in b.items()} for k, b in by_group.items()},
    }


# ==================================================================================================
# CLI
# ==================================================================================================

@dataclass(frozen=True)
class EinFieldsArgs:
    repo_root: Path
    output_dir: Path
    spacetimes: list[str]
    coordinates: list[str]
    include_distortion: bool
    max_gb: float
    max_samples_per_group: int
    grid_stride: int
    boundary: Boundary
    op19_sectors: list[Op19Sector]
    include_op11: bool
    include_op19: bool
    local_files_only: bool
    inventory_only: bool
    allow_partial_inventory: bool
    dry_run_synthetic: bool
    safe_yaml: bool


def parse_args(argv: Sequence[str] | None = None) -> EinFieldsArgs:
    p = argparse.ArgumentParser(description="SCRO analysis of AndreiB137/EinFields_data.")
    p.add_argument("--repo-root", type=Path, default=_DEFAULT_ROOT)
    p.add_argument("--output-dir", type=Path, default=Path("einfields_scro_results"))
    p.add_argument("--spacetimes", nargs="+", default=list(DEFAULT_SPACETIMES), choices=list(DEFAULT_SPACETIMES))
    p.add_argument("--coordinates", nargs="+", default=list(DEFAULT_COORDINATES), choices=list(DEFAULT_COORDINATES))
    p.add_argument("--include-distortion", action="store_true")
    p.add_argument("--max-gb", type=float, default=1.0, help="Download payload budget in GiB (0 = unlimited; does not cap RAM)")
    p.add_argument("--max-samples-per-group", type=int, default=2)
    p.add_argument("--grid-stride", type=int, default=2)
    p.add_argument("--boundary", choices=("one_sided", "periodic"), default="one_sided")
    p.add_argument("--op19-sectors", nargs="+", default=["ADM_31", "Z4"], choices=list(OP19_SECTORS))
    p.add_argument("--no-op11", dest="include_op11", action="store_false")
    p.add_argument("--no-op19", dest="include_op19", action="store_false")
    p.add_argument("--local-files-only", action="store_true", help="Only inspect locally cached HF files")
    p.add_argument("--inventory-only", action="store_true")
    p.add_argument("--allow-partial-inventory", action="store_true")
    p.add_argument("--dry-run-synthetic", action="store_true")
    p.add_argument("--safe-yaml", action="store_true",
                   help="Parse dataset config.yml with yaml.safe_load instead of yaml.unsafe_load")
    ns = p.parse_args(argv)

    boundary: Boundary = "periodic" if ns.boundary == "periodic" else "one_sided"
    sectors: list[Op19Sector] = [s for s in OP19_SECTORS if s in set(ns.op19_sectors)]
    args = EinFieldsArgs(
        repo_root=Path(ns.repo_root),
        output_dir=Path(ns.output_dir),
        spacetimes=[str(s) for s in ns.spacetimes],
        coordinates=[str(c) for c in ns.coordinates],
        include_distortion=bool(ns.include_distortion),
        max_gb=float(ns.max_gb),
        max_samples_per_group=int(ns.max_samples_per_group),
        grid_stride=int(ns.grid_stride),
        boundary=boundary,
        op19_sectors=sectors,
        include_op11=bool(ns.include_op11),
        include_op19=bool(ns.include_op19),
        local_files_only=bool(ns.local_files_only),
        inventory_only=bool(ns.inventory_only),
        allow_partial_inventory=bool(ns.allow_partial_inventory),
        dry_run_synthetic=bool(ns.dry_run_synthetic),
        safe_yaml=bool(ns.safe_yaml),
    )

    if args.grid_stride < 1:
        p.error("--grid-stride must be >= 1")
    if not math.isfinite(args.max_gb) or args.max_gb < 0.0:
        p.error("--max-gb must be a non-negative finite float")
    if args.max_samples_per_group < 1:
        p.error("--max-samples-per-group must be >= 1")
    return args


# ==================================================================================================
# Synthetic dry run
# ==================================================================================================

def run_synthetic_dry_run(client: ScroClient, args: EinFieldsArgs) -> int:
    print("[dry-run] Running fail-closed EinFields pre-flight...", flush=True)
    preflight = run_preflight_controls(client)
    print(
        f"[dry-run] Pre-flight PASS: OP11(flat)={preflight['op11_minkowski']['max_abs_residual']:.3e}, "
        f"OP11(Schwarzschild)={preflight['op11_schwarzschild']['max_abs_residual']:.3e}, "
        f"OP11(GW)={preflight['op11_linearised_gw']['max_abs_residual']:.3e}",
        flush=True,
    )

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    engines = create_scro_engines(client, 0.1)
    timings = TimingAccumulator()

    # Verify (N, 10) symmetric unpacking round-trip & full C-order separability check
    r = np.linspace(4.0, 10.0, 16)
    theta = np.linspace(0.5, 2.5, 12)
    phi = np.linspace(0.2, 2.2, 12)
    schwarz = _build_schwarzschild(r, theta, phi, M=1.0)
    s_pts = np.moveaxis(schwarz, (0, 1), (-2, -1)).reshape(-1, 4, 4)
    packed10 = np.stack([s_pts[:, i, j] for i, j in SYM10_PAIRS], axis=-1)
    unpacked = np.moveaxis(_unpack_einfields_points(packed10, "symmetric10").reshape(16, 12, 12, 4, 4), (-2, -1), (0, 1))
    assert np.allclose(unpacked, schwarz, atol=0.0, rtol=0.0)

    loaded_schw = LoadedSample(
        sample=SampleDescriptor(
            path="synth/metric.npy", size_bytes=0, spacetime="Schwarzschild", coordinates="spherical",
            representation="full_flatten", packing="symmetric10", split="training",
            companion_coords_path=None, coords_match_error=None, config_path=None,
        ),
        metric_3d=schwarz, dt_g=np.zeros_like(schwarz), dtt_g=np.zeros_like(schwarz),
        gamma_3d=np.ascontiguousarray(schwarz[1:4, 1:4]), K_3d=np.zeros((3, 3, 16, 12, 12), dtype=np.float64),
        K_source="K_static_schwarzschild_zero",
        dx_3d=[float(r[1] - r[0]), float(theta[1] - theta[0]), float(phi[1] - phi[0])],
        dx_source="analytic_spherical_grid",
        metric_stats=validate_metric_tensor(schwarz),
        time_slice_index=None,
    )
    rec_schw = evaluate_metric_sample(
        client, engines, loaded_schw, boundary="one_sided",
        include_op11=args.include_op11, include_op19=args.include_op19,
        op19_sectors=args.op19_sectors, timings=timings,
    )
    if args.include_op11:
        op11 = rec_schw["op11"]
        print(f"[dry-run] Schwarzschild OP_11: {op11['max_abs_residual']:.3e} ({op11['gate_verdict']})")
        assert op11["gates_ok"]
    else:
        print("[dry-run] Schwarzschild OP_11 disabled")

    write_json(out_dir / "einfields_dry_run.json", {
        "preflight": preflight,
        "schwarzschild_sample": rec_schw,
        "timings": timings.summary(),
        "peak_rss_mb": peak_rss_mb(),
        "requirements": client.requirements_summary(),
    })
    print(f"[dry-run] Report written to {out_dir / 'einfields_dry_run.json'}")
    return 0


# ==================================================================================================
# Main
# ==================================================================================================

def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes_budget: int | None = int(args.max_gb * (1024 ** 3)) if args.max_gb > 0 else None

    with ScroClient.open(args.repo_root, default_dx=0.1) as client:
        if args.dry_run_synthetic:
            return run_synthetic_dry_run(client, args)

        t_start = time.perf_counter()
        stage_timings: dict[str, float] = {}
        op_timings = TimingAccumulator()

        print("[1/5] Pre-flight (fail-closed analytic metric validation)...", flush=True)
        t = time.perf_counter()
        preflight = run_preflight_controls(client)
        stage_timings["preflight_s"] = round(time.perf_counter() - t, 4)

        print(f"[2/5] Discovering metric.npy candidates in {DATASET_REPO}...", flush=True)
        t = time.perf_counter()
        samples, catalogue = discover_einfields_catalog(
            args.spacetimes, args.coordinates, include_distortion=args.include_distortion
        )
        stage_timings["catalog_s"] = round(time.perf_counter() - t, 4)
        print(
            f"      {catalogue['total_metric_candidates']} metric.npy files across "
            f"{len(catalogue['group_counts'])} groups "
            f"(skipped {catalogue['derivative_files_skipped']} jacobian/hessian files)",
            flush=True,
        )

        configs: Configs = {}
        for st_key, cfg_p in catalogue["config_files"].items():
            try:
                configs[st_key.lower()] = _load_config(
                    cfg_p, local_files_only=args.local_files_only, safe_yaml=args.safe_yaml
                )
            except Exception as exc:  # noqa: BLE001
                print(f"      [config] {cfg_p}: {exc!r}", flush=True)

        print("[3/5] Inventory probing (verifying metric + separable coords lattice per group)...", flush=True)
        t = time.perf_counter()
        by_group: dict[tuple[str, str], list[SampleDescriptor]] = defaultdict(list)
        for s in samples:
            by_group[(s.spacetime, s.coordinates)].append(s)

        inventory: list[ProbeInfo] = []
        valid_groups: set[str] = set()
        for (st, co), cand_list in sorted(by_group.items()):
            gname = f"{st}/{co}"
            for cand in cand_list:
                entry = probe_sample_schema(cand, configs, local_files_only=args.local_files_only)
                inventory.append(entry)
                if entry["admissibility"] in ("ADMISSIBLE", "ADMISSIBLE_OP11_ONLY"):
                    valid_groups.add(gname)
                    print(
                        f"      {entry['sample_id']}: {entry['admissibility']} shape={entry.get('metric_shape')} "
                        f"dx={entry.get('lattice_spacings_4d')}",
                        flush=True,
                    )
                    break
                diag = entry.get("error") or entry.get("metric_error") or entry.get("lattice_status") or "unknown"
                print(f"      {entry['sample_id']}: {entry['admissibility']} {diag}", flush=True)
        stage_timings["inventory_s"] = round(time.perf_counter() - t, 4)

        expected_groups = set(catalogue["group_counts"].keys())
        inv_status: InventoryStatus = (
            "FAIL" if not valid_groups else ("PASS" if valid_groups == expected_groups else "PARTIAL")
        )

        write_json(out_dir / "einfields_inventory.json", {
            "inventory_status": inv_status,
            "valid_groups": sorted(valid_groups),
            "expected_groups": sorted(expected_groups),
            "configs": configs,
            "catalogue": catalogue,
            "inventory": inventory,
        })

        if args.inventory_only:
            client.write_requirements(out_dir / "einfields_requirements.json")
            stage_timings["total_wall_s"] = round(time.perf_counter() - t_start, 4)
            write_json(out_dir / "einfields_summary.json", {
                "mode": "inventory_only",
                "inventory_status": inv_status,
                "valid_groups": sorted(valid_groups),
                "expected_groups": sorted(expected_groups),
                "preflight": preflight,
                "catalogue": catalogue,
                "stage_timings_s": stage_timings,
                "peak_rss_mb": peak_rss_mb(),
            })
            print(f"[inventory] Status={inv_status} (valid={sorted(valid_groups)})", flush=True)
            return 0 if (inv_status == "PASS" or (inv_status == "PARTIAL" and args.allow_partial_inventory)) else 1

        if inv_status == "FAIL" or (inv_status == "PARTIAL" and not args.allow_partial_inventory):
            print(f"[abort] Inventory status={inv_status}; refusing to proceed.", file=sys.stderr)
            return 1

        budget_label = "unlimited" if max_bytes_budget is None else f"{args.max_gb:.2f} GB"
        print(f"[4/5] Streaming (download budget: {budget_label}, grid_stride={args.grid_stride})...", flush=True)
        t = time.perf_counter()
        engines = create_scro_engines(client, 0.1)
        checkpoint_path = out_dir / "einfields_samples.jsonl"
        stream_cfg = StreamConfig(
            grid_stride=args.grid_stride,
            boundary=args.boundary,
            max_samples_per_group=args.max_samples_per_group,
            max_bytes_budget=max_bytes_budget,
            include_op11=args.include_op11,
            include_op19=args.include_op19,
            op19_sectors=args.op19_sectors,
            local_files_only=args.local_files_only,
        )
        with open(checkpoint_path, "w", encoding="utf-8") as ckpt:
            streaming_report, bytes_planned = stream_einfields_corpus(
                client, engines, samples, configs, stream_cfg,
                checkpoint_fh=ckpt, timings=op_timings,
            )
        stage_timings["streaming_s"] = round(time.perf_counter() - t, 4)

        print("[5/5] Aggregating...", flush=True)
        t = time.perf_counter()
        window_summary = aggregate_metric_checkpoint(checkpoint_path)
        client.write_requirements(out_dir / "einfields_requirements.json")
        stage_timings["aggregation_s"] = round(time.perf_counter() - t, 4)
        stage_timings["total_wall_s"] = round(time.perf_counter() - t_start, 4)

        write_json(out_dir / "einfields_summary.json", {
            "generated_utc": now_utc_iso(),
            "dataset": DATASET_REPO,
            "inventory_status": inv_status,
            "grid_stride": args.grid_stride,
            "budget_note": "--max-gb caps compressed file download payload; peak RAM can exceed 1 GB.",
            "preflight": preflight,
            "catalogue": catalogue,
            "streaming": streaming_report,
            "bytes_planned_payload": bytes_planned,
            "analysis": window_summary,
            "stage_timings_s": stage_timings,
            "peak_rss_mb": peak_rss_mb(),
            "operator_timings": op_timings.summary(),
            "requirements_coverage": client.requirements_summary(),
        })
        print(
            f"[done] Reviewed {streaming_report['samples_ok']} samples "
            f"(unavailable_offline={streaming_report['samples_unavailable_offline']}, "
            f"rejected={streaming_report['samples_rejected']}). Peak RSS={peak_rss_mb()} MB.",
            flush=True,
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
