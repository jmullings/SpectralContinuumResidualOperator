#!/usr/bin/env python3
"""
SCRO Budgeted Corpus Review for ``astro-legacy-archive/gwosc-o1-strain`` (v3.0)
===============================================================================

v3.0 is a behaviour-preserving refactor of v2.3:

* every SCRO evaluation goes through the flat interface via ``scro_typed.ScroClient``
  (``scro_interface.scro_flat_call``) instead of calling engine methods directly;
* the module is ``mypy --strict`` clean with no ``Any`` in its own signatures and no
  ``type: ignore`` comments (optional third-party packages sit behind ``Protocol`` s);
* CLI arguments are parsed into a frozen ``GwoscArgs`` dataclass, and the report
  structures are ``TypedDict`` s, so a misspelled key is a type error.

The JSON written to disk keeps the v2.3 schema.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import importlib
import itertools
import json
import math
import re
import sys
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, Protocol, TextIO, TypedDict

import numpy as np
from numpy.typing import NDArray

from scro_typed import (
    EngineHandle,
    F64Array,
    JsonObject,
    JsonValue,
    ResidualRecord,
    ScroClient,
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
    jsonable,
    jsonable_object,
    now_utc_iso,
    peak_rss_mb,
    repo_item_path_size,
    write_json,
)
from scro_typed import hub_download as _hub_download

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent

DATASET_REPO = "astro-legacy-archive/gwosc-o1-strain"
SAMPLE_RATE_HZ = 16_384
C_GEOM = 1.0
METRIC_COORD_SCALE = 1000.0  # ms/s: coordinate scaling x' = S * x for OP_11/OP_19
PENCIL_TRANSVERSE = 12  # >= OP19_FD6_MIN_POINTS (12) so FD4, FD6, and FFT all apply

FILENAME_RE = re.compile(
    r"^(?P<detector>H1|L1)-(?P<gps_start>\d+)-(?P<gps_stop>\d+)-(?P<column>Strain|DQmask|Injmask)\.parquet$"
)

DQ_DATA_BIT = 1 << 0
DQ_CBC_ALL_MASK = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)
DQ_BURST_ALL_MASK = (1 << 0) | (1 << 4) | (1 << 5) | (1 << 6)

# Injmask bits 0..4: set bit => named hardware injection is ABSENT
INJ_BITS: dict[int, str] = {
    0: "NO_CBC_HW_INJ",
    1: "NO_BURST_HW_INJ",
    2: "NO_DETCHAR_HW_INJ",
    3: "NO_CW_HW_INJ",
    4: "NO_STOCH_HW_INJ",
}
INJ_ALL_ABSENT_MASK = 0b11111

O1_KNOWN_EVENTS: dict[str, int] = {
    "GW150914": 1126259462,
    "GW151012": 1128678900,
    "GW151226": 1135136350,
}

BudgetMode = Literal["strict", "masks-plus-strain"]
Category = Literal["NO_DATA", "DQ_FAILED", "HAS_HW_INJECTION", "CLEAN_SCIENCE"]
MaskArray = NDArray[np.uint8]
Mask32 = NDArray[np.uint32]
Pencil = tuple[int, int, int]


# ==================================================================================================
# Typed views of the optional third-party libraries (pyarrow / huggingface_hub)
# ==================================================================================================

class ParquetColumnMeta(Protocol):
    @property
    def total_compressed_size(self) -> int: ...


class ParquetRowGroupMeta(Protocol):
    @property
    def num_rows(self) -> int: ...
    @property
    def num_columns(self) -> int: ...
    def column(self, i: int) -> ParquetColumnMeta: ...


class ParquetFileMeta(Protocol):
    @property
    def num_rows(self) -> int: ...
    @property
    def metadata(self) -> Mapping[bytes, bytes] | None: ...
    def row_group(self, i: int) -> ParquetRowGroupMeta: ...


class ArrowSchema(Protocol):
    @property
    def metadata(self) -> Mapping[bytes, bytes] | None: ...


class ArrowColumn(Protocol):
    def to_numpy(self, zero_copy_only: bool = ...) -> NDArray[np.generic]: ...


class ArrowTable(Protocol):
    def column(self, name: str) -> ArrowColumn: ...


class ParquetFileLike(Protocol):
    @property
    def metadata(self) -> ParquetFileMeta: ...
    @property
    def schema_arrow(self) -> ArrowSchema: ...
    @property
    def num_row_groups(self) -> int: ...
    def read(self, columns: list[str]) -> ArrowTable: ...
    def read_row_group(self, i: int, columns: list[str]) -> ArrowTable: ...


class ClosableFile(Protocol):
    def close(self) -> None: ...


class HfFileSystemLike(Protocol):
    def open(self, path: str, mode: str) -> ClosableFile: ...


def _make_hf_filesystem() -> HfFileSystemLike:
    fs: HfFileSystemLike = importlib.import_module("huggingface_hub").HfFileSystem()
    return fs


def _parquet_file(source: ClosableFile | str) -> ParquetFileLike:
    pf: ParquetFileLike = importlib.import_module("pyarrow.parquet").ParquetFile(source)
    return pf


# ==================================================================================================
# Report structures
# ==================================================================================================

class Op11Inspection(TypedDict):
    status: str
    gate_verdict: Verdict
    residuals: dict[str, float]
    gates: JsonObject
    failed_gates: JsonObject
    gates_ok: bool
    commutation_raw: JsonValue
    metadata: JsonObject


class Op11Payload(TypedDict, total=False):
    coord_scale_ms_per_s: float
    dx_lt_ms: float
    travelling_max_abs_lt_ms_inv2: float
    static_max_abs_lt_ms_inv2: float
    travelling_max_abs: float
    static_max_abs: float
    isaacson_unscaled_estimate: float | None
    cancellation_ratio_stat_over_trav: float | None
    travelling_status: str
    static_status: str
    travelling_verdict: Verdict
    static_verdict: Verdict
    travelling_gates: JsonObject
    static_gates: JsonObject
    travelling_failed_gates: JsonObject
    static_failed_gates: JsonObject
    travelling_gates_ok: bool
    static_gates_ok: bool
    travelling_residuals: dict[str, float]
    static_residuals: dict[str, float]
    travelling_metadata: JsonObject
    static_metadata: JsonObject


class Op19Payload(TypedDict):
    status: str
    max_abs_residual: float
    residuals: dict[str, float]


class StencilDispersion(TypedDict):
    fd4_vs_fd6_d1_rel: float
    fd4_vs_fd6_d2_rel: float
    fd6_vs_fft_tapered_d1_rel: float


class DerivativeRelation(TypedDict):
    max_abs_dt_plus_c_dz: float
    max_abs_dt_minus_c_dz: float
    relative_dt_plus_c_dz: float
    relative_dt_minus_c_dz: float
    derivative_scale: float


class WindowRecord(TypedDict):
    detector: str
    span_id: str
    gps_sec: int
    sample_offset: int
    dqmask: int
    injmask: int
    category: Category
    tier2_evaluated: bool
    n_win: int
    strain_rms: float
    strain_peak_abs: float
    underflow_risk_unscaled_float64: bool
    metric_scale_lambda: float
    stencil_dispersion: StencilDispersion
    derivative_relation: DerivativeRelation
    op09_wave_residual_max_abs: float
    op05_same_scheme_residual_max_abs: float
    op05_cross_scheme_residual_max_abs: float
    op05_latent_bures_from_prev: float | None
    op05_latent_fidelity_from_prev: float | None
    op11: Op11Payload
    op19: dict[str, Op19Payload]


class PreflightReport(TypedDict):
    licence_expired: bool
    self_check: JsonObject
    nan_propagation_verified: bool
    op09_travelling_wave_residual: float
    op09_sign_defect_residual: float
    op05_clean_residual: float
    op05_sign_defect_residual: float
    op11_analytic_ms_test_ab: JsonObject


class CatalogSummary(TypedDict):
    repo: str
    total_parquet_files_listed: int
    unmatched_parquet_files: list[str]
    selected_detectors: list[str]
    span_counts: dict[str, int]
    total_spans: int
    incomplete_spans: list[str]
    missing_mask_sizes: int
    overlapping_spans: list[str]
    total_duration_seconds: dict[str, int]
    expected_strain_rows: dict[str, int]


class CoincidenceReport(TypedDict):
    coincident_clean_seconds: int
    coincident_segments: int
    sample_segments: list[tuple[int, int]]


class CbcPartition(TypedDict):
    CLEAN_SCIENCE: int
    HAS_HW_INJECTION: int
    DQ_FAILED: int
    NO_DATA: int


class QualityFlags(TypedDict):
    seconds_data_present: int
    seconds_clean_cbc_flag: int
    seconds_clean_burst_flag: int
    seconds_dq_failed_flag: int
    seconds_hw_injected_flag: int
    injection_type_seconds: dict[str, int]


class DetectorTotals(TypedDict):
    spans: int
    total_seconds: int
    mask_bytes_compressed: int
    mutually_exclusive_cbc_partition_s: CbcPartition
    overlapping_quality_flags_s: QualityFlags
    timestream_failures: list[str]


class EventDetectorCoverage(TypedDict):
    span_id: str
    dqmask: int
    injmask: int
    classification: Category


class EventCoverage(TypedDict):
    gps: int
    detectors: dict[str, EventDetectorCoverage]


class FailedSpan(TypedDict):
    span_id: str
    error: str


class CensusReport(TypedDict):
    mask_bytes_estimated_payload: int
    mask_budget_truncated: bool
    unprocessed_mask_spans: list[str]
    skipped_incomplete_spans: list[str]
    failed_mask_spans: list[FailedSpan]
    totals_by_detector: dict[str, DetectorTotals]
    coincidence: CoincidenceReport
    known_o1_event_coverage: dict[str, EventCoverage]


class SpanStreamStat(TypedDict):
    span_id: str
    detector: str
    timestream_verified: bool
    timestream_errors: list[str]
    num_row_groups_in_file: int
    data_row_groups_in_file: int
    row_groups_sampled: int
    strain_bytes_compressed_payload: int
    rows_read: int
    seconds_audited: int
    nonfinite_samples_total: int
    nan_samples_total: int
    inf_samples_total: int
    nonfinite_during_data_bit_seconds: int
    windows_evaluated: int
    tier2_windows_evaluated: int
    nan_propagation_observed: bool


class WindowAggregate(TypedDict):
    total_windows: int
    by_category: dict[str, dict[str, StatSummary]]
    tier2_windows: NotRequired[int]
    underflow_risk_unscaled_float64_windows: NotRequired[int]
    op11_travelling_verdicts: NotRequired[dict[str, int]]
    op11_static_verdicts: NotRequired[dict[str, int]]
    op11_travelling_failed_gate_counts: NotRequired[dict[str, int]]
    op11_static_failed_gate_counts: NotRequired[dict[str, int]]


# ==================================================================================================
# Engines and scratch buffers
# ==================================================================================================

@dataclass(frozen=True)
class ScroEngines:
    fd4: EngineHandle
    fd6: EngineHandle
    fft: EngineHandle
    fd4_metric: EngineHandle


def create_scro_engines(client: ScroClient, dz_s: float, dz_metric: float) -> ScroEngines:
    return ScroEngines(
        fd4=client.engine("StandardGridSCRO", dz_s, 9),
        fd6=client.engine("HighOrderFD6SCRO", dz_s, 9),
        fft=client.engine("FourierSpectralSCRO", dz_s, 9),
        fd4_metric=client.engine("StandardGridSCRO", dz_metric, 9),
    )


@dataclass
class WindowScratch:
    n_win: int
    pencil: Pencil
    zero_scalar: F64Array
    one_scalar: F64Array
    zero_tensor3: F64Array
    taper_1d: F64Array
    dt_gamma: F64Array
    K_same: F64Array
    K_cross: F64Array
    gamma3: F64Array
    K3: F64Array
    g4_trav: F64Array
    dt_g4: F64Array
    dtt_g4: F64Array
    g4_stat: F64Array

    @classmethod
    def create(cls, n_win: int) -> WindowScratch:
        pencil: Pencil = (PENCIL_TRANSVERSE, PENCIL_TRANSVERSE, n_win)
        z_s = np.zeros(pencil, dtype=np.float64)
        o_s = np.ones(pencil, dtype=np.float64)
        z_t3 = np.zeros((3, 3) + pencil, dtype=np.float64)
        taper = np.asarray(np.hanning(n_win), dtype=np.float64)
        for arr in (z_s, o_s, z_t3, taper):
            arr.setflags(write=False)

        return cls(
            n_win=n_win,
            pencil=pencil,
            zero_scalar=z_s,
            one_scalar=o_s,
            zero_tensor3=z_t3,
            taper_1d=taper,
            dt_gamma=np.zeros((3, 3) + pencil, dtype=np.float64),
            K_same=np.zeros((3, 3) + pencil, dtype=np.float64),
            K_cross=np.zeros((3, 3) + pencil, dtype=np.float64),
            gamma3=np.zeros((3, 3) + pencil, dtype=np.float64),
            K3=np.zeros((3, 3) + pencil, dtype=np.float64),
            g4_trav=np.zeros((4, 4) + pencil, dtype=np.float64),
            dt_g4=np.zeros((4, 4) + pencil, dtype=np.float64),
            dtt_g4=np.zeros((4, 4) + pencil, dtype=np.float64),
            g4_stat=np.zeros((4, 4) + pencil, dtype=np.float64),
        )


# ==================================================================================================
# Span descriptors
# ==================================================================================================

@dataclass(frozen=True)
class SpanDescriptor:
    detector: str
    gps_start: int
    gps_stop: int
    strain_file: str | None
    dqmask_file: str | None
    injmask_file: str | None
    strain_repo_bytes: int | None = None
    dqmask_repo_bytes: int | None = None
    injmask_repo_bytes: int | None = None

    @property
    def span_id(self) -> str:
        return f"{self.detector}-{self.gps_start}-{self.gps_stop}"

    @property
    def duration_s(self) -> int:
        return self.gps_stop - self.gps_start

    @property
    def is_complete(self) -> bool:
        return bool(self.strain_file and self.dqmask_file and self.injmask_file)

    @property
    def mask_repo_bytes(self) -> int | None:
        if self.dqmask_repo_bytes is None or self.injmask_repo_bytes is None:
            return None
        return self.dqmask_repo_bytes + self.injmask_repo_bytes


@dataclass
class SpanMaskSummary:
    span_id: str
    detector: str
    gps_start: int
    gps_stop: int
    duration_s: int
    mask_bytes_compressed: int = 0
    partition_clean_science_s: int = 0
    partition_has_hw_injection_s: int = 0
    partition_dq_failed_s: int = 0
    partition_no_data_s: int = 0
    seconds_data_present: int = 0
    seconds_clean_cbc_flag: int = 0
    seconds_clean_burst_flag: int = 0
    seconds_dq_failed_flag: int = 0
    seconds_hw_injected_flag: int = 0
    injection_type_seconds: dict[str, int] = dataclasses.field(default_factory=dict)
    timestream_verified: bool = False
    timestream_errors: list[str] = dataclasses.field(default_factory=list)


@dataclass(frozen=True)
class MaskCensus:
    summaries: list[SpanMaskSummary]
    report: CensusReport
    packed_masks: dict[str, MaskArray]
    mask_bytes: int
    truncated: bool


# ==================================================================================================
# Stage 1 & 2: Corpus Discovery & Batched Size Resolution
# ==================================================================================================

def _resolve_missing_sizes(file_sizes: dict[str, int], paths: Sequence[str]) -> None:
    missing = [p for p in paths if p not in file_sizes]
    if not missing:
        return
    api = hub_api()
    for i in range(0, len(missing), 500):
        chunk = missing[i : i + 500]
        for info in api.get_paths_info(repo_id=DATASET_REPO, repo_type="dataset", paths=chunk):
            p, sz = repo_item_path_size(info)
            if p and sz is not None:
                file_sizes[p] = sz


def discover_corpus_spans(detectors: Sequence[str]) -> tuple[list[SpanDescriptor], CatalogSummary]:
    api = hub_api()
    file_sizes: dict[str, int] = {}
    parquet_files: list[str] = []

    for item in api.list_repo_tree(repo_id=DATASET_REPO, repo_type="dataset", recursive=True):
        path, sz = repo_item_path_size(item)
        if path.endswith(".parquet"):
            parquet_files.append(path)
            if sz is not None:
                file_sizes[path] = sz
    parquet_files.sort()

    # Batch-resolve any mask file sizes that list_repo_tree omitted
    mask_paths = [p for p in parquet_files if p.endswith(("-DQmask.parquet", "-Injmask.parquet"))]
    _resolve_missing_sizes(file_sizes, mask_paths)

    grouped: dict[tuple[str, int, int], dict[str, str]] = defaultdict(dict)
    unmatched: list[str] = []

    for fname in parquet_files:
        base = fname.rsplit("/", 1)[-1]
        m = FILENAME_RE.match(base)
        if not m:
            unmatched.append(fname)
            continue
        det = m.group("detector")
        if det not in detectors:
            continue
        key = (det, int(m.group("gps_start")), int(m.group("gps_stop")))
        grouped[key][m.group("column")] = fname

    spans: list[SpanDescriptor] = []
    for det, start, stop in sorted(grouped):
        cols = grouped[(det, start, stop)]
        sf, df, inf = cols.get("Strain"), cols.get("DQmask"), cols.get("Injmask")
        spans.append(
            SpanDescriptor(
                detector=det,
                gps_start=start,
                gps_stop=stop,
                strain_file=sf,
                dqmask_file=df,
                injmask_file=inf,
                strain_repo_bytes=file_sizes.get(sf) if sf else None,
                dqmask_repo_bytes=file_sizes.get(df) if df else None,
                injmask_repo_bytes=file_sizes.get(inf) if inf else None,
            )
        )

    incomplete = [s.span_id for s in spans if not s.is_complete]
    missing_mask_sizes = sum(1 for s in spans if s.is_complete and s.mask_repo_bytes is None)
    by_det = Counter(s.detector for s in spans)
    dur_by_det: dict[str, int] = defaultdict(int)
    overlaps: list[str] = []

    prev_end: dict[str, int] = {}
    for s in spans:
        dur_by_det[s.detector] += s.duration_s
        if s.detector in prev_end and s.gps_start < prev_end[s.detector]:
            overlaps.append(f"{s.span_id} overlaps previous end {prev_end[s.detector]}")
        prev_end[s.detector] = max(prev_end.get(s.detector, 0), s.gps_stop)

    summary: CatalogSummary = {
        "repo": DATASET_REPO,
        "total_parquet_files_listed": len(parquet_files),
        "unmatched_parquet_files": unmatched,
        "selected_detectors": list(detectors),
        "span_counts": dict(by_det),
        "total_spans": len(spans),
        "incomplete_spans": incomplete,
        "missing_mask_sizes": missing_mask_sizes,
        "overlapping_spans": overlaps,
        "total_duration_seconds": dict(dur_by_det),
        "expected_strain_rows": {det: sec * SAMPLE_RATE_HZ for det, sec in dur_by_det.items()},
    }
    return spans, summary


def _open_parquet_stream(hf_fs: HfFileSystemLike, rel_path: str) -> tuple[ParquetFileLike, ClosableFile]:
    """Single-threaded streaming Parquet opener (used for large Strain files in Stage 4)."""
    uri = f"datasets/{DATASET_REPO}/{rel_path}"
    f = hf_fs.open(uri, "rb")
    return _parquet_file(f), f


def _open_parquet_cached(rel_path: str) -> ParquetFileLike:
    """Thread-safe, cache-backed Parquet opener for small mask files (Stage 3)."""
    return _parquet_file(_hub_download(DATASET_REPO, rel_path))


def _compressed_rg_bytes(pf: ParquetFileLike, rg_idx: int) -> int:
    rg = pf.metadata.row_group(rg_idx)
    return sum(rg.column(c).total_compressed_size for c in range(rg.num_columns))


def _compressed_file_bytes(pf: ParquetFileLike) -> int:
    return sum(_compressed_rg_bytes(pf, i) for i in range(pf.num_row_groups))


def _validate_timestream_metadata(
    pf: ParquetFileLike, expected_det: str, expected_start: int, expected_stop: int, expected_rate: int
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    raw_meta = pf.metadata.metadata or pf.schema_arrow.metadata or {}
    if b"timestream" not in raw_meta:
        return False, ["missing b'timestream' Parquet schema metadata"]

    try:
        parsed: object = json.loads(raw_meta[b"timestream"].decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, [f"invalid b'timestream' JSON: {exc}"]

    ts = as_mapping(parsed)
    sampling = as_mapping(ts.get("sampling"))
    exp_dur = expected_stop - expected_start
    exp_rows = exp_dur * expected_rate

    if sampling.get("gps_start") != expected_start:
        errors.append(f"gps_start {sampling.get('gps_start')} != {expected_start}")
    if sampling.get("duration_seconds") != exp_dur:
        errors.append(f"duration_seconds {sampling.get('duration_seconds')} != {exp_dur}")
    if sampling.get("sample_rate_hz") != expected_rate:
        errors.append(f"sample_rate_hz {sampling.get('sample_rate_hz')} != {expected_rate}")
    if sampling.get("sample_count") != exp_rows:
        errors.append(f"sample_count {sampling.get('sample_count')} != {exp_rows}")
    if pf.metadata.num_rows != exp_rows:
        errors.append(f"parquet num_rows {pf.metadata.num_rows} != {exp_rows}")

    det = ts.get("detector")
    if det is not None and det != expected_det:
        errors.append(f"detector {det!r} != {expected_det!r}")

    return len(errors) == 0, errors


def classify_second(dq: int, inj: int) -> Category:
    if (dq & DQ_DATA_BIT) == 0:
        return "NO_DATA"
    if (dq & DQ_CBC_ALL_MASK) != DQ_CBC_ALL_MASK:
        return "DQ_FAILED"
    if (inj & INJ_ALL_ABSENT_MASK) != INJ_ALL_ABSENT_MASK:
        return "HAS_HW_INJECTION"
    return "CLEAN_SCIENCE"


def _load_span_masks_cached(span: SpanDescriptor) -> tuple[SpanMaskSummary, Mask32, Mask32]:
    if not span.dqmask_file or not span.injmask_file:
        raise ValueError(f"Span {span.span_id} is missing mask files")

    pf_dq = _open_parquet_cached(span.dqmask_file)
    ok_dq, err_dq = _validate_timestream_metadata(pf_dq, span.detector, span.gps_start, span.gps_stop, 1)
    dq_bytes = span.dqmask_repo_bytes or _compressed_file_bytes(pf_dq)
    dq_arr = pf_dq.read(columns=["DQmask"]).column("DQmask").to_numpy(zero_copy_only=False)

    pf_inj = _open_parquet_cached(span.injmask_file)
    ok_inj, err_inj = _validate_timestream_metadata(pf_inj, span.detector, span.gps_start, span.gps_stop, 1)
    inj_bytes = span.injmask_repo_bytes or _compressed_file_bytes(pf_inj)
    inj_arr = pf_inj.read(columns=["Injmask"]).column("Injmask").to_numpy(zero_copy_only=False)

    dq_u: Mask32 = np.asarray(dq_arr, dtype=np.uint32)
    inj_u: Mask32 = np.asarray(inj_arr, dtype=np.uint32)

    data_ok = (dq_u & DQ_DATA_BIT) != 0
    cbc_ok = (dq_u & DQ_CBC_ALL_MASK) == DQ_CBC_ALL_MASK
    burst_ok = (dq_u & DQ_BURST_ALL_MASK) == DQ_BURST_ALL_MASK
    inj_absent = (inj_u & INJ_ALL_ABSENT_MASK) == INJ_ALL_ABSENT_MASK

    part_no_data = ~data_ok
    part_dq_fail = data_ok & ~cbc_ok
    part_hw_inj = data_ok & cbc_ok & ~inj_absent
    part_clean = data_ok & cbc_ok & inj_absent

    inj_counts: dict[str, int] = {}
    for bit, name in INJ_BITS.items():
        present = int(np.sum(data_ok & ((inj_u & (1 << bit)) == 0)))
        if present > 0:
            inj_counts[name.replace("NO_", "")] = present

    summary = SpanMaskSummary(
        span_id=span.span_id,
        detector=span.detector,
        gps_start=span.gps_start,
        gps_stop=span.gps_stop,
        duration_s=span.duration_s,
        mask_bytes_compressed=int(dq_bytes) + int(inj_bytes),
        partition_clean_science_s=int(np.sum(part_clean)),
        partition_has_hw_injection_s=int(np.sum(part_hw_inj)),
        partition_dq_failed_s=int(np.sum(part_dq_fail)),
        partition_no_data_s=int(np.sum(part_no_data)),
        seconds_data_present=int(np.sum(data_ok)),
        seconds_clean_cbc_flag=int(np.sum(data_ok & cbc_ok & inj_absent)),
        seconds_clean_burst_flag=int(np.sum(data_ok & burst_ok & inj_absent)),
        seconds_dq_failed_flag=int(np.sum(data_ok & ~cbc_ok)),
        seconds_hw_injected_flag=int(np.sum(data_ok & ~inj_absent)),
        injection_type_seconds=inj_counts,
        timestream_verified=bool(ok_dq and ok_inj),
        timestream_errors=list(err_dq) + list(err_inj),
    )
    return summary, dq_u, inj_u


def _extract_true_intervals(gps_start: int, mask_bool: NDArray[np.bool_]) -> list[tuple[int, int]]:
    if mask_bool.size == 0 or not np.any(mask_bool):
        return []
    padded = np.concatenate(([False], mask_bool, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1) + gps_start
    stops = np.flatnonzero(diffs == -1) + gps_start
    return [(int(a), int(b)) for a, b in zip(starts, stops)]


def compute_coincident_intervals(
    clean_intervals_by_det: Mapping[str, list[tuple[int, int]]]
) -> CoincidenceReport:
    h1 = sorted(clean_intervals_by_det.get("H1", []))
    l1 = sorted(clean_intervals_by_det.get("L1", []))
    if not h1 or not l1:
        return {"coincident_clean_seconds": 0, "coincident_segments": 0, "sample_segments": []}

    i = j = 0
    total_s = 0
    segments: list[tuple[int, int]] = []
    while i < len(h1) and j < len(l1):
        a0, a1 = h1[i]
        b0, b1 = l1[j]
        lo, hi = max(a0, b0), min(a1, b1)
        if lo < hi:
            total_s += hi - lo
            segments.append((lo, hi))
        if a1 < b1:
            i += 1
        else:
            j += 1

    return {
        "coincident_clean_seconds": total_s,
        "coincident_segments": len(segments),
        "sample_segments": segments[:25],
    }


def _detector_totals(sub: Sequence[SpanMaskSummary]) -> DetectorTotals:
    inj_agg: dict[str, int] = defaultdict(int)
    for s in sub:
        for k, v in s.injection_type_seconds.items():
            inj_agg[k] += v
    return {
        "spans": len(sub),
        "total_seconds": sum(s.duration_s for s in sub),
        "mask_bytes_compressed": sum(s.mask_bytes_compressed for s in sub),
        "mutually_exclusive_cbc_partition_s": {
            "CLEAN_SCIENCE": sum(s.partition_clean_science_s for s in sub),
            "HAS_HW_INJECTION": sum(s.partition_has_hw_injection_s for s in sub),
            "DQ_FAILED": sum(s.partition_dq_failed_s for s in sub),
            "NO_DATA": sum(s.partition_no_data_s for s in sub),
        },
        "overlapping_quality_flags_s": {
            "seconds_data_present": sum(s.seconds_data_present for s in sub),
            "seconds_clean_cbc_flag": sum(s.seconds_clean_cbc_flag for s in sub),
            "seconds_clean_burst_flag": sum(s.seconds_clean_burst_flag for s in sub),
            "seconds_dq_failed_flag": sum(s.seconds_dq_failed_flag for s in sub),
            "seconds_hw_injected_flag": sum(s.seconds_hw_injected_flag for s in sub),
            "injection_type_seconds": dict(inj_agg),
        },
        "timestream_failures": [s.span_id for s in sub if not s.timestream_verified],
    }


def run_full_mask_census(
    spans: Sequence[SpanDescriptor],
    workers: int = 8,
    max_mask_bytes: int | None = None,
    verbose: bool = False,
) -> MaskCensus:
    complete_spans = [s for s in spans if s.is_complete]
    skipped_incomplete = [s.span_id for s in spans if not s.is_complete]
    if skipped_incomplete:
        print(f"  [census] Skipping {len(skipped_incomplete)} incomplete spans: {skipped_incomplete[:5]}", flush=True)

    selected_spans: list[SpanDescriptor] = []
    unprocessed_spans: list[str] = []
    planned_bytes = 0
    budget_exhausted = False

    for sp in complete_spans:
        if budget_exhausted:
            unprocessed_spans.append(sp.span_id)
            continue
        sp_size = sp.mask_repo_bytes or 0
        if max_mask_bytes is not None and (planned_bytes + sp_size) > max_mask_bytes:
            budget_exhausted = True
            unprocessed_spans.append(sp.span_id)
            continue
        planned_bytes += sp_size
        selected_spans.append(sp)

    total_sel = len(selected_spans)
    print(
        f"  [census] Selected {total_sel} spans (budget cap = {max_mask_bytes or 'unlimited'} B, "
        f"planned = {planned_bytes / (1024**2):.1f} MB, workers = {workers})",
        flush=True,
    )

    summaries: list[SpanMaskSummary] = []
    failed_spans: list[FailedSpan] = []
    clean_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    packed_masks: dict[str, MaskArray] = {}
    total_mask_bytes = 0
    done_count = 0

    # thread-safe hf_hub_download + as_completed + per-task timeout & logging
    overall_timeout = max(300.0, total_sel * 10.0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_load_span_masks_cached, sp): sp for sp in selected_spans}
        for fut in concurrent.futures.as_completed(futures, timeout=overall_timeout):
            sp = futures[fut]
            done_count += 1
            try:
                summ, dq_u, inj_u = fut.result(timeout=60.0)
            except Exception as exc:  # noqa: BLE001
                failed_spans.append({"span_id": sp.span_id, "error": repr(exc)})
                print(f"  [census {done_count}/{total_sel}] {sp.span_id} FAILED: {exc!r}", flush=True)
                continue

            total_mask_bytes += summ.mask_bytes_compressed
            summaries.append(summ)

            clean_mask = (
                ((dq_u & DQ_DATA_BIT) != 0)
                & ((dq_u & DQ_CBC_ALL_MASK) == DQ_CBC_ALL_MASK)
                & ((inj_u & INJ_ALL_ABSENT_MASK) == INJ_ALL_ABSENT_MASK)
            )
            clean_intervals[sp.detector].extend(_extract_true_intervals(sp.gps_start, clean_mask))

            if np.any(dq_u > 255) or np.any(inj_u > 255):
                raise ValueError(f"{sp.span_id}: mask values exceed uint8 storage range")
            packed_masks[sp.span_id] = np.column_stack((dq_u.astype(np.uint8), inj_u.astype(np.uint8)))

            if verbose or done_count <= 5 or done_count % 25 == 0 or done_count == total_sel:
                print(
                    f"  [census {done_count}/{total_sel}] {sp.span_id} ok ({summ.mask_bytes_compressed} B)",
                    flush=True,
                )

    summaries.sort(key=lambda x: (x.detector, x.gps_start))

    totals_by_det: dict[str, DetectorTotals] = {}
    for det in sorted({s.detector for s in summaries}):
        totals_by_det[det] = _detector_totals([s for s in summaries if s.detector == det])

    coincidence = compute_coincident_intervals(clean_intervals)
    event_coverage: dict[str, EventCoverage] = {}
    for ev_name, ev_gps in O1_KNOWN_EVENTS.items():
        ev_info: EventCoverage = {"gps": ev_gps, "detectors": {}}
        for s in summaries:
            if s.gps_start <= ev_gps < s.gps_stop and s.span_id in packed_masks:
                m_arr = packed_masks[s.span_id]
                offset = ev_gps - s.gps_start
                dq_val = int(m_arr[offset, 0])
                inj_val = int(m_arr[offset, 1])
                ev_info["detectors"][s.detector] = {
                    "span_id": s.span_id,
                    "dqmask": dq_val,
                    "injmask": inj_val,
                    "classification": classify_second(dq_val, inj_val),
                }
        event_coverage[ev_name] = ev_info

    report: CensusReport = {
        "mask_bytes_estimated_payload": total_mask_bytes,
        "mask_budget_truncated": len(unprocessed_spans) > 0,
        "unprocessed_mask_spans": unprocessed_spans,
        "skipped_incomplete_spans": skipped_incomplete,
        "failed_mask_spans": failed_spans,
        "totals_by_detector": totals_by_det,
        "coincidence": coincidence,
        "known_o1_event_coverage": event_coverage,
    }
    return MaskCensus(
        summaries=summaries,
        report=report,
        packed_masks=packed_masks,
        mask_bytes=total_mask_bytes,
        truncated=len(unprocessed_spans) > 0,
    )


# ==================================================================================================
# Stage 3: Pre-Flight Controls & Millisecond-Scaled OP_11 Verification
# ==================================================================================================

def _build_tt_4d_metric(
    h_3d: F64Array,
    dt_h_3d: F64Array | None = None,
    dtt_h_3d: F64Array | None = None,
    *,
    g_out: F64Array | None = None,
    dt_out: F64Array | None = None,
    dtt_out: F64Array | None = None,
) -> tuple[F64Array, F64Array | None, F64Array | None]:
    grid = h_3d.shape
    if g_out is None:
        g = np.zeros((4, 4) + grid, dtype=np.float64)
    else:
        g = g_out
        g.fill(0.0)
    g[0, 0] = -1.0
    g[1, 1] = 1.0 + h_3d
    g[2, 2] = 1.0 - h_3d
    g[3, 3] = 1.0

    dt_g: F64Array | None = None
    if dt_h_3d is not None:
        if dt_out is None:
            dt_g = np.zeros_like(g)
        else:
            dt_g = dt_out
            dt_g.fill(0.0)
        dt_g[1, 1] = dt_h_3d
        dt_g[2, 2] = -dt_h_3d

    dtt_g: F64Array | None = None
    if dtt_h_3d is not None:
        if dtt_out is None:
            dtt_g = np.zeros_like(g)
        else:
            dtt_g = dtt_out
            dtt_g.fill(0.0)
        dtt_g[1, 1] = dtt_h_3d
        dtt_g[2, 2] = -dtt_h_3d

    return g, dt_g, dtt_g


def _inspect_op11_record(rec: ResidualRecord) -> Op11Inspection:
    ev = evaluate_gates(rec.metadata)
    return {
        "status": rec.status,
        "gate_verdict": ev.verdict,
        "residuals": rec.residuals(),
        "gates": ev.gates,
        "failed_gates": ev.failed,
        "gates_ok": ev.ok,
        "commutation_raw": jsonable(rec.metadata.get("commutation")),
        "metadata": jsonable_object(rec.metadata),
    }


_PREFLIGHT_OP11_KEYS = (
    "testA_forward_one_sided",
    "testA_backward_one_sided",
    "testA_forward_periodic",
    "testA_backward_periodic",
)


def run_op11_analytic_test_ab(
    client: ScroClient, probe_amplitude: float, n_win: int = 64
) -> dict[str, Op11Inspection]:
    """Analytic OP_11 tests A (travelling) and B (static) in lt-ms units, keyed ``testA_*``/``testB_*``."""
    dz_ms = (C_GEOM / SAMPLE_RATE_HZ) * METRIC_COORD_SCALE
    eng = client.engine("StandardGridSCRO", dz_ms, 9)
    pencil: Pencil = (PENCIL_TRANSVERSE, PENCIL_TRANSVERSE, n_win)
    k_wave = 2.0 * math.pi / (n_win * dz_ms)
    omega = C_GEOM * k_wave
    z_1d = np.arange(n_win, dtype=np.float64) * dz_ms
    h_3d = np.broadcast_to((probe_amplitude * np.sin(k_wave * z_1d))[None, None, :], pencil)
    dt_fwd = np.broadcast_to((-probe_amplitude * omega * np.cos(k_wave * z_1d))[None, None, :], pencil)
    dt_bwd = np.broadcast_to((+probe_amplitude * omega * np.cos(k_wave * z_1d))[None, None, :], pencil)
    dtt_3d = np.broadcast_to((-probe_amplitude * (omega ** 2) * np.sin(k_wave * z_1d))[None, None, :], pencil)

    out: dict[str, Op11Inspection] = {}
    for boundary in ("one_sided", "periodic"):
        g_s, _, _ = _build_tt_4d_metric(h_3d, None, None)
        rec_s = client.op11(eng, g_munu=g_s, dx=dz_ms, boundary=boundary, method="direct")
        out[f"testB_static_{boundary}"] = _inspect_op11_record(rec_s)

        for direction, dt_arr in (("forward", dt_fwd), ("backward", dt_bwd)):
            g_t, dt_g, dtt_g = _build_tt_4d_metric(h_3d, dt_arr, dtt_3d)
            rec_t = client.op11(
                eng, g_munu=g_t, dt_g=dt_g, dtt_g=dtt_g, dx=dz_ms, boundary=boundary, method="direct"
            )
            out[f"testA_{direction}_{boundary}"] = _inspect_op11_record(rec_t)
    return out


def run_preflight_controls(client: ScroClient, probe_amplitude: float) -> PreflightReport:
    client.ensure_licence_valid()

    dt_step = 1.0 / SAMPLE_RATE_HZ
    dz_s = C_GEOM * dt_step
    dz_ms = dz_s * METRIC_COORD_SCALE
    engines = create_scro_engines(client, dz_s, dz_ms)

    self_check = client.self_check(engines.fd4, verbose=False)
    if self_check.warnings_count != 0:
        raise RuntimeError(f"SCRO self-check emitted warnings: {self_check.raw}")
    if self_check.max_trace_error >= 1e-12:
        raise RuntimeError(f"SCRO self-check trace error too high: {self_check.raw}")

    nan_field = np.zeros((4, 4, 4, 4), dtype=np.float64)
    nan_field[0, 0, 0, 0] = np.nan
    nan_rec = client.op07(engines.fd4, cov_div_T_nu=nan_field)
    if math.isfinite(nan_rec.max_abs_residual):
        raise AssertionError("SCRO silently zeroed a NaN residual during pre-flight check")

    n_win = 64
    k_wave = 2.0 * math.pi / (n_win * dz_s)
    z_1d = np.arange(n_win, dtype=np.float64) * dz_s
    phase = k_wave * z_1d
    h_0 = probe_amplitude * np.sin(phase)
    dt_h = probe_amplitude * k_wave * np.cos(phase)
    dtt_h = -probe_amplitude * (k_wave ** 2) * np.sin(phase)

    pencil: Pencil = (PENCIL_TRANSVERSE, PENCIL_TRANSVERSE, n_win)
    h_3d = np.broadcast_to(h_0[None, None, :], pencil)
    dt_h_3d = np.broadcast_to(dt_h[None, None, :], pencil)
    dtt_h_3d = np.broadcast_to(dtt_h[None, None, :], pencil)

    d2_fd6 = client.d2(engines.fd6, h_3d, axis=2, dx=dz_s)
    zeros_scalar = np.zeros(pencil, dtype=np.float64)
    box_clean = -dtt_h_3d + d2_fd6
    op09_clean = client.op09(engines.fd6, box_phi=box_clean, V_prime_phi=zeros_scalar).max_abs_residual
    box_defect = +dtt_h_3d + d2_fd6
    op09_defect = client.op09(engines.fd6, box_phi=box_defect, V_prime_phi=zeros_scalar).max_abs_residual
    if op09_defect <= 100.0 * max(op09_clean, 1e-15):
        raise AssertionError(f"OP_09 pre-flight failed: clean={op09_clean}, defect={op09_defect}")

    dt_gam = np.zeros((3, 3) + pencil, dtype=np.float64)
    dt_gam[0, 0] = dt_h_3d
    dt_gam[1, 1] = -dt_h_3d
    K_good = -0.5 * dt_gam
    K_bad = +0.5 * dt_gam
    alpha = np.ones(pencil, dtype=np.float64)
    lie_zero = np.zeros_like(dt_gam)

    op05_clean = client.op05(
        engines.fd4, dt_gamma_ij=dt_gam, lie_beta_gamma_ij=lie_zero, alpha=alpha, K_ij=K_good
    ).max_abs_residual
    op05_defect = client.op05(
        engines.fd4, dt_gamma_ij=dt_gam, lie_beta_gamma_ij=lie_zero, alpha=alpha, K_ij=K_bad
    ).max_abs_residual
    if op05_clean > 1e-14 or op05_defect <= 1e-6:
        raise AssertionError(f"OP_05 pre-flight failed: clean={op05_clean}, defect={op05_defect}")

    op11_ab = run_op11_analytic_test_ab(client, probe_amplitude, n_win=64)
    for k in _PREFLIGHT_OP11_KEYS:
        if not op11_ab[k]["gates_ok"]:
            raise AssertionError(f"OP_11 pre-flight {k} failed: {op11_ab[k]['failed_gates']}")

    ab_json: JsonObject = {"dx_lt_ms": dz_ms, "coord_scale_ms_per_s": METRIC_COORD_SCALE}
    ab_json.update({k: jsonable(v) for k, v in op11_ab.items()})
    return {
        "licence_expired": False,
        "self_check": self_check.raw,
        "nan_propagation_verified": True,
        "op09_travelling_wave_residual": op09_clean,
        "op09_sign_defect_residual": op09_defect,
        "op05_clean_residual": op05_clean,
        "op05_sign_defect_residual": op05_defect,
        "op11_analytic_ms_test_ab": ab_json,
    }


# ==================================================================================================
# Stage 4: Window Evaluation & Streaming (DATA==1 Row Groups Only)
# ==================================================================================================

def _fd4_time_derivs(padded_slice: F64Array, dt_s: float) -> tuple[F64Array, F64Array]:
    f = padded_slice
    d1 = (-f[4:] + 8.0 * f[3:-1] - 8.0 * f[1:-3] + f[:-4]) / (12.0 * dt_s)
    d2 = (-f[4:] + 16.0 * f[3:-1] - 30.0 * f[2:-2] + 16.0 * f[1:-3] - f[:-4]) / (12.0 * dt_s * dt_s)
    return d1, d2


def _fd6_time_deriv1(padded_slice6: F64Array, dt_s: float) -> F64Array:
    f = padded_slice6
    return (
        45.0 * (f[4:-2] - f[2:-4]) - 9.0 * (f[5:-1] - f[1:-5]) + (f[6:] - f[:-6])
    ) / (60.0 * dt_s)


def derivative_relation_report(dt_h: F64Array, dz_h: F64Array, c: float) -> DerivativeRelation:
    scale = max(
        float(np.max(np.abs(dt_h))),
        float(abs(c) * np.max(np.abs(dz_h))),
        float(np.finfo(np.float64).tiny),
    )
    plus = float(np.max(np.abs(dt_h + c * dz_h)))
    minus = float(np.max(np.abs(dt_h - c * dz_h)))
    return {
        "max_abs_dt_plus_c_dz": plus,
        "max_abs_dt_minus_c_dz": minus,
        "relative_dt_plus_c_dz": plus / scale,
        "relative_dt_minus_c_dz": minus / scale,
        "derivative_scale": scale,
    }


def _broadcast(vec: F64Array, pencil: Pencil, *, copy: bool) -> F64Array:
    view = np.broadcast_to(vec[None, None, :], pencil)
    return view.copy() if copy else view


def evaluate_strain_window(
    client: ScroClient,
    engines: ScroEngines,
    scratch: WindowScratch,
    padded6: F64Array,
    *,
    detector: str,
    span_id: str,
    gps_sec: int,
    sample_offset: int,
    dq_val: int,
    inj_val: int,
    probe_amplitude: float,
    run_tier2: bool,
    include_op11: bool,
    include_op19: bool,
    compare_bures: bool,
    prev_op05_token: str | None,
    timings: TimingAccumulator | None = None,
    use_reusable_scratch: bool = True,
) -> tuple[WindowRecord, str | None]:
    n_win = len(padded6) - 6
    if n_win != scratch.n_win:
        raise ValueError(f"Window length {n_win} != scratch {scratch.n_win}")

    t_win_start = time.perf_counter()
    h_1d = padded6[3:-3]
    dt_step = 1.0 / SAMPLE_RATE_HZ
    dz_s = C_GEOM * dt_step
    dz_ms = dz_s * METRIC_COORD_SCALE

    dt_h_fd4, dtt_h_fd4 = _fd4_time_derivs(padded6[1:-1], dt_step)
    dt_h_fd6 = _fd6_time_deriv1(padded6, dt_step)

    pencil = scratch.pencil
    copy = not use_reusable_scratch
    h_3d = _broadcast(h_1d, pencil, copy=copy)
    dt_h_fd4_3d = _broadcast(dt_h_fd4, pencil, copy=copy)
    dt_h_fd6_3d = _broadcast(dt_h_fd6, pencil, copy=copy)
    dtt_h_fd4_3d = _broadcast(dtt_h_fd4, pencil, copy=copy)

    t0 = time.perf_counter()
    d1_fd4 = client.d1(engines.fd4, h_3d, axis=2, dx=dz_s)
    d2_fd4 = client.d2(engines.fd4, h_3d, axis=2, dx=dz_s)
    if timings:
        timings.record("op_fd4_d1_d2", time.perf_counter() - t0)

    t0 = time.perf_counter()
    d1_fd6 = client.d1(engines.fd6, h_3d, axis=2, dx=dz_s)
    d2_fd6 = client.d2(engines.fd6, h_3d, axis=2, dx=dz_s)
    if timings:
        timings.record("op_fd6_d1_d2", time.perf_counter() - t0)

    t0 = time.perf_counter()
    h_taper_1d = h_1d * scratch.taper_1d
    h_taper_3d = _broadcast(h_taper_1d, pencil, copy=copy)
    d1_tap_fd6 = client.d1(engines.fd6, h_taper_3d, axis=2, dx=dz_s)
    d1_tap_fft = client.d1(engines.fft, h_taper_3d, axis=2, dx=dz_s)
    if timings:
        timings.record("op_fft_tapered_d1", time.perf_counter() - t0)

    inner = (slice(None), slice(None), slice(6, -6))
    d1_scale = float(np.max(np.abs(d1_fd6[inner])))
    d2_scale = float(np.max(np.abs(d2_fd6[inner])))
    d1_tap_scale = float(np.max(np.abs(d1_tap_fft[inner])))

    fd4_fd6_d1_rel = float(np.max(np.abs(d1_fd4[inner] - d1_fd6[inner]))) / max(d1_scale, 1e-300)
    fd4_fd6_d2_rel = float(np.max(np.abs(d2_fd4[inner] - d2_fd6[inner]))) / max(d2_scale, 1e-300)
    fd6_fft_d1_rel = float(np.max(np.abs(d1_tap_fd6[inner] - d1_tap_fft[inner]))) / max(d1_tap_scale, 1e-300)

    deriv_rel = derivative_relation_report(dt_h_fd4_3d, d1_fd4, C_GEOM)

    t0 = time.perf_counter()
    box_res_3d = -dtt_h_fd4_3d + d2_fd6
    rec_op09 = client.op09(engines.fd6, box_phi=box_res_3d, V_prime_phi=scratch.zero_scalar)
    if timings:
        timings.record("op_09", time.perf_counter() - t0)

    t0 = time.perf_counter()
    if use_reusable_scratch:
        dt_gam = scratch.dt_gamma
        K_same = scratch.K_same
        K_cross = scratch.K_cross
        dt_gam.fill(0.0)
        K_same.fill(0.0)
        K_cross.fill(0.0)
    else:
        dt_gam = np.zeros((3, 3) + pencil, dtype=np.float64)
        K_same = np.zeros((3, 3) + pencil, dtype=np.float64)
        K_cross = np.zeros((3, 3) + pencil, dtype=np.float64)

    dt_gam[0, 0] = dt_h_fd4_3d
    dt_gam[1, 1] = -dt_h_fd4_3d
    K_same[0, 0] = -0.5 * dt_h_fd4_3d
    K_same[1, 1] = 0.5 * dt_h_fd4_3d
    K_cross[0, 0] = -0.5 * dt_h_fd6_3d
    K_cross[1, 1] = 0.5 * dt_h_fd6_3d

    rec_op05_same = client.op05(
        engines.fd4, dt_gamma_ij=dt_gam, lie_beta_gamma_ij=scratch.zero_tensor3,
        alpha=scratch.one_scalar, K_ij=K_same,
    )
    rec_op05_cross = client.op05(
        engines.fd4, dt_gamma_ij=dt_gam, lie_beta_gamma_ij=scratch.zero_tensor3,
        alpha=scratch.one_scalar, K_ij=K_cross,
    )
    if timings:
        timings.record("op_05_pair", time.perf_counter() - t0)

    op05_token = rec_op05_cross.latent_operator_token
    bures_from_prev: float | None = None
    fidelity_from_prev: float | None = None
    if compare_bures and prev_op05_token is not None:
        t0 = time.perf_counter()
        cmp_res = client.compare_latent(engines.fd4, prev_op05_token, op05_token)
        if cmp_res is not None:
            bures_from_prev = cmp_res.bures_distance
            fidelity_from_prev = cmp_res.uhlmann_fidelity
        if timings:
            timings.record("op_latent_bures", time.perf_counter() - t0)

    peak_abs = float(np.max(np.abs(h_1d)))
    rms_abs = float(np.sqrt(np.mean(h_1d * h_1d)))
    underflow_risk_unscaled = peak_abs < 1e-15
    scale_lambda = (probe_amplitude / peak_abs) if peak_abs > 0.0 else 1.0

    op11_payload: Op11Payload = {}
    if run_tier2 and include_op11:
        t0 = time.perf_counter()
        inv_s = 1.0 / METRIC_COORD_SCALE
        inv_s2 = inv_s * inv_s
        g4_t, dt_g4, dtt_g4 = _build_tt_4d_metric(
            scale_lambda * h_3d,
            (scale_lambda * inv_s) * dt_h_fd4_3d,
            (scale_lambda * inv_s2) * dtt_h_fd4_3d,
            g_out=scratch.g4_trav if use_reusable_scratch else None,
            dt_out=scratch.dt_g4 if use_reusable_scratch else None,
            dtt_out=scratch.dtt_g4 if use_reusable_scratch else None,
        )
        rec_op11_trav = client.op11(
            engines.fd4_metric, g_munu=g4_t, dt_g=dt_g4, dtt_g=dtt_g4,
            dx=dz_ms, boundary="one_sided", method="direct",
        )
        g4_s, _, _ = _build_tt_4d_metric(
            scale_lambda * h_3d, None, None,
            g_out=scratch.g4_stat if use_reusable_scratch else None,
        )
        rec_op11_stat = client.op11(
            engines.fd4_metric, g_munu=g4_s, dx=dz_ms, boundary="one_sided", method="direct",
        )
        if timings:
            timings.record("op_11_pair", time.perf_counter() - t0)

        s2 = METRIC_COORD_SCALE ** 2
        trav_max_ms = rec_op11_trav.max_abs_residual
        stat_max_ms = rec_op11_stat.max_abs_residual
        trav_max_s = trav_max_ms * s2
        stat_max_s = stat_max_ms * s2
        trav_info = _inspect_op11_record(rec_op11_trav)
        stat_info = _inspect_op11_record(rec_op11_stat)

        op11_payload = {
            "coord_scale_ms_per_s": METRIC_COORD_SCALE,
            "dx_lt_ms": dz_ms,
            "travelling_max_abs_lt_ms_inv2": trav_max_ms,
            "static_max_abs_lt_ms_inv2": stat_max_ms,
            "travelling_max_abs": trav_max_s,
            "static_max_abs": stat_max_s,
            "isaacson_unscaled_estimate": trav_max_s / (scale_lambda ** 2) if scale_lambda > 0 else None,
            "cancellation_ratio_stat_over_trav": (stat_max_ms / trav_max_ms) if trav_max_ms > 0 else None,
            "travelling_status": trav_info["status"],
            "static_status": stat_info["status"],
            "travelling_verdict": trav_info["gate_verdict"],
            "static_verdict": stat_info["gate_verdict"],
            "travelling_gates": trav_info["gates"],
            "static_gates": stat_info["gates"],
            "travelling_failed_gates": trav_info["failed_gates"],
            "static_failed_gates": stat_info["failed_gates"],
            "travelling_gates_ok": trav_info["gates_ok"],
            "static_gates_ok": stat_info["gates_ok"],
            "travelling_residuals": trav_info["residuals"],
            "static_residuals": stat_info["residuals"],
            "travelling_metadata": trav_info["metadata"],
            "static_metadata": stat_info["metadata"],
        }

    op19_payload: dict[str, Op19Payload] = {}
    if run_tier2 and include_op19:
        t0 = time.perf_counter()
        k_scale = scale_lambda / METRIC_COORD_SCALE
        if use_reusable_scratch:
            gamma3 = scratch.gamma3
            K3 = scratch.K3
            gamma3.fill(0.0)
            np.multiply(K_cross, k_scale, out=K3)
        else:
            gamma3 = np.zeros((3, 3) + pencil, dtype=np.float64)
            K3 = k_scale * K_cross
        gamma3[0, 0] = 1.0 + scale_lambda * h_3d
        gamma3[1, 1] = 1.0 - scale_lambda * h_3d
        gamma3[2, 2] = 1.0

        # One call per sector so the ledger records finite_ok & status cleanly
        for sector_name in ("ADM_31", "Z4"):
            r = client.op19(
                engines.fd4_metric, sector=sector_name, gamma_ij=gamma3, K_ij=K3,
                coord_mode="cartesian", boundary="one_sided", dx=dz_ms,
            )
            op19_payload[r.sector] = {
                "status": r.status,
                "max_abs_residual": r.max_abs_residual,
                "residuals": dict(r.residuals),
            }
        if timings:
            timings.record("op_19_pair", time.perf_counter() - t0)

    if timings:
        timings.record("window_total", time.perf_counter() - t_win_start)

    record: WindowRecord = {
        "detector": detector,
        "span_id": span_id,
        "gps_sec": gps_sec,
        "sample_offset": sample_offset,
        "dqmask": dq_val,
        "injmask": inj_val,
        "category": classify_second(dq_val, inj_val),
        "tier2_evaluated": run_tier2,
        "n_win": n_win,
        "strain_rms": rms_abs,
        "strain_peak_abs": peak_abs,
        "underflow_risk_unscaled_float64": underflow_risk_unscaled,
        "metric_scale_lambda": scale_lambda,
        "stencil_dispersion": {
            "fd4_vs_fd6_d1_rel": fd4_fd6_d1_rel,
            "fd4_vs_fd6_d2_rel": fd4_fd6_d2_rel,
            "fd6_vs_fft_tapered_d1_rel": fd6_fft_d1_rel,
        },
        "derivative_relation": deriv_rel,
        "op09_wave_residual_max_abs": rec_op09.max_abs_residual,
        "op05_same_scheme_residual_max_abs": rec_op05_same.max_abs_residual,
        "op05_cross_scheme_residual_max_abs": rec_op05_cross.max_abs_residual,
        "op05_latent_bures_from_prev": bures_from_prev,
        "op05_latent_fidelity_from_prev": fidelity_from_prev,
        "op11": op11_payload,
        "op19": op19_payload,
    }
    return record, op05_token


def _probe_nan_propagation(client: ScroClient, eng: EngineHandle, strain_1s: F64Array) -> bool:
    sub = np.asarray(strain_1s[:64], dtype=np.float64).copy()
    if sub.size != 64:
        return False
    sub[32] = np.nan
    pencil = np.broadcast_to(sub[None, None, :], (4, 4, 64))
    rec = client.op09(eng, box_phi=pencil, V_prime_phi=np.zeros((4, 4, 64), dtype=np.float64))
    return not math.isfinite(rec.max_abs_residual)


def _window_offsets(window_samples: int, windows_per_second: int) -> list[int]:
    available = SAMPLE_RATE_HZ - window_samples - 6
    if available < 0:
        raise ValueError(f"window_samples={window_samples} exceeds usable 1s buffer")
    if windows_per_second == 1:
        return [3]
    return [int(v) for v in (3 + np.linspace(0, available, windows_per_second, dtype=np.int64)).tolist()]


def _prioritize_and_interleave_spans(spans: Sequence[SpanDescriptor]) -> list[SpanDescriptor]:
    complete = [s for s in spans if s.is_complete]
    event_spans: list[SpanDescriptor] = []
    other_by_det: dict[str, list[SpanDescriptor]] = defaultdict(list)

    for s in complete:
        if any(s.gps_start <= t < s.gps_stop for t in O1_KNOWN_EVENTS.values()):
            event_spans.append(s)
        else:
            other_by_det[s.detector].append(s)

    ordered: list[SpanDescriptor] = list(event_spans)
    h1 = other_by_det.get("H1", [])
    l1 = other_by_det.get("L1", [])
    for i in range(max(len(h1), len(l1))):
        if i < len(h1):
            ordered.append(h1[i])
        if i < len(l1):
            ordered.append(l1[i])
    return ordered


@dataclass(frozen=True)
class StreamConfig:
    mask_bytes_used: int
    max_bytes_budget: int | None
    second_stride: int
    window_samples: int
    windows_per_second: int
    max_row_groups_per_span: int
    tier2_stride: int
    bures_stride: int
    probe_amplitude: float
    include_op11: bool
    include_op19: bool


def stream_budgeted_corpus(
    client: ScroClient,
    engines: ScroEngines,
    scratch: WindowScratch,
    hf_fs: HfFileSystemLike,
    spans: Sequence[SpanDescriptor],
    packed_masks: Mapping[str, MaskArray],
    cfg: StreamConfig,
    *,
    checkpoint_fh: TextIO,
    timings: TimingAccumulator,
) -> tuple[dict[str, SpanStreamStat], int]:
    ordered_spans = _prioritize_and_interleave_spans(spans)
    offsets = _window_offsets(cfg.window_samples, cfg.windows_per_second)
    max_bytes_budget = cfg.max_bytes_budget

    bytes_used = cfg.mask_bytes_used
    nan_probe_done = False
    span_reports: dict[str, SpanStreamStat] = {}
    global_win_idx = 0

    for idx, span in enumerate(ordered_spans, start=1):
        if max_bytes_budget is not None and bytes_used >= max_bytes_budget:
            print(f"      [budget] Reached byte limit ({bytes_used / (1024**3):.3f} GB). Stopping.", flush=True)
            break
        if not span.strain_file or span.span_id not in packed_masks:
            continue

        masks_arr = packed_masks[span.span_id]
        # Skip spans that have zero DATA=1 seconds entirely
        if not np.any((masks_arr[:, 0] & DQ_DATA_BIT) != 0):
            continue

        pf, fh = _open_parquet_stream(hf_fs, span.strain_file)
        try:
            ok_meta, meta_errs = _validate_timestream_metadata(
                pf, span.detector, span.gps_start, span.gps_stop, SAMPLE_RATE_HZ
            )
            n_rgs = pf.num_row_groups
            if n_rgs == 0:
                continue

            rg_rows = [pf.metadata.row_group(i).num_rows for i in range(n_rgs)]
            rg_starts = list(itertools.accumulate([0] + rg_rows[:-1]))
            rg_comp_bytes = [_compressed_rg_bytes(pf, i) for i in range(n_rgs)]

            # Filter to row groups that overlap at least one DATA==1 second
            data_rgs: list[int] = []
            for rg_i in range(n_rgs):
                r0 = rg_starts[rg_i]
                r1 = r0 + rg_rows[rg_i]
                s0 = r0 // SAMPLE_RATE_HZ
                s1 = min(masks_arr.shape[0], (r1 + SAMPLE_RATE_HZ - 1) // SAMPLE_RATE_HZ)
                if s1 > s0 and np.any((masks_arr[s0:s1, 0] & DQ_DATA_BIT) != 0):
                    data_rgs.append(rg_i)

            if not data_rgs:
                continue

            selected_rgs: list[int] = []
            for ev_t in O1_KNOWN_EVENTS.values():
                if span.gps_start <= ev_t < span.gps_stop:
                    target_row = (ev_t - span.gps_start) * SAMPLE_RATE_HZ
                    rg_i = bisect_right(rg_starts, target_row) - 1
                    if 0 <= rg_i < n_rgs and target_row < rg_starts[rg_i] + rg_rows[rg_i]:
                        if rg_i not in selected_rgs:
                            selected_rgs.append(rg_i)

            if len(selected_rgs) < cfg.max_row_groups_per_span:
                step = max(1, len(data_rgs) // cfg.max_row_groups_per_span)
                for rg_i in data_rgs[::step]:
                    if rg_i not in selected_rgs:
                        selected_rgs.append(rg_i)
                    if len(selected_rgs) >= cfg.max_row_groups_per_span:
                        break
            selected_rgs.sort()

            span_stat: SpanStreamStat = {
                "span_id": span.span_id,
                "detector": span.detector,
                "timestream_verified": ok_meta,
                "timestream_errors": meta_errs,
                "num_row_groups_in_file": n_rgs,
                "data_row_groups_in_file": len(data_rgs),
                "row_groups_sampled": 0,
                "strain_bytes_compressed_payload": 0,
                "rows_read": 0,
                "seconds_audited": 0,
                "nonfinite_samples_total": 0,
                "nan_samples_total": 0,
                "inf_samples_total": 0,
                "nonfinite_during_data_bit_seconds": 0,
                "windows_evaluated": 0,
                "tier2_windows_evaluated": 0,
                "nan_propagation_observed": False,
            }

            prev_op05_token: str | None = None

            for rg_i in selected_rgs:
                rg_bytes = rg_comp_bytes[rg_i]
                if max_bytes_budget is not None and (bytes_used + rg_bytes) > max_bytes_budget:
                    continue

                t_io = time.perf_counter()
                table = pf.read_row_group(rg_i, columns=["Strain"])
                arr: F64Array = np.asarray(
                    table.column("Strain").to_numpy(zero_copy_only=False), dtype=np.float64
                )
                timings.record("parquet_read_rg", time.perf_counter() - t_io)

                bytes_used += rg_bytes
                span_stat["row_groups_sampled"] += 1
                span_stat["strain_bytes_compressed_payload"] += rg_bytes
                span_stat["rows_read"] += int(arr.size)

                start_row = rg_starts[rg_i]
                first_sec_idx = (start_row + SAMPLE_RATE_HZ - 1) // SAMPLE_RATE_HZ
                skip_rows = first_sec_idx * SAMPLE_RATE_HZ - start_row
                if arr.size <= skip_rows:
                    continue
                n_full_secs = (arr.size - skip_rows) // SAMPLE_RATE_HZ

                for local_s in range(n_full_secs):
                    sec_idx = first_sec_idx + local_s
                    if sec_idx >= masks_arr.shape[0]:
                        break
                    s_slice = arr[skip_rows + local_s * SAMPLE_RATE_HZ : skip_rows + (local_s + 1) * SAMPLE_RATE_HZ]
                    dq_val = int(masks_arr[sec_idx, 0])
                    inj_val = int(masks_arr[sec_idx, 1])
                    data_bit = (dq_val & DQ_DATA_BIT) != 0

                    n_nan = int(np.sum(np.isnan(s_slice)))
                    n_inf = int(np.sum(np.isinf(s_slice)))
                    n_nonfin = n_nan + n_inf
                    span_stat["nonfinite_samples_total"] += n_nonfin
                    span_stat["nan_samples_total"] += n_nan
                    span_stat["inf_samples_total"] += n_inf
                    span_stat["seconds_audited"] += 1
                    if n_nonfin > 0 and data_bit:
                        span_stat["nonfinite_during_data_bit_seconds"] += 1
                    if n_nonfin > 0 and not nan_probe_done:
                        span_stat["nan_propagation_observed"] = _probe_nan_propagation(
                            client, engines.fd4, s_slice
                        )
                        nan_probe_done = True

                    gps_sec = span.gps_start + sec_idx
                    is_event_sec = any(abs(gps_sec - ev_t) <= 2 for ev_t in O1_KNOWN_EVENTS.values())
                    if not ((sec_idx % cfg.second_stride == 0) or is_event_sec):
                        continue
                    if n_nonfin > 0:
                        continue

                    cat = classify_second(dq_val, inj_val)
                    for off in offsets:
                        padded6 = s_slice[off - 3 : off + cfg.window_samples + 3]

                        run_t2 = (
                            (cfg.include_op11 or cfg.include_op19)
                            and (
                                is_event_sec
                                or cat in ("HAS_HW_INJECTION", "DQ_FAILED")
                                or (cfg.tier2_stride > 0 and (global_win_idx % cfg.tier2_stride == 0))
                            )
                        )
                        do_bures = cfg.bures_stride > 0 and (global_win_idx % cfg.bures_stride == 0)

                        rec, prev_op05_token = evaluate_strain_window(
                            client,
                            engines,
                            scratch,
                            padded6,
                            detector=span.detector,
                            span_id=span.span_id,
                            gps_sec=gps_sec,
                            sample_offset=off,
                            dq_val=dq_val,
                            inj_val=inj_val,
                            probe_amplitude=cfg.probe_amplitude,
                            run_tier2=run_t2,
                            include_op11=cfg.include_op11,
                            include_op19=cfg.include_op19,
                            compare_bures=do_bures,
                            prev_op05_token=prev_op05_token,
                            timings=timings,
                        )
                        checkpoint_fh.write(dumps_line(rec) + "\n")
                        span_stat["windows_evaluated"] += 1
                        if run_t2:
                            span_stat["tier2_windows_evaluated"] += 1
                        global_win_idx += 1

            if span_stat["row_groups_sampled"] > 0:
                span_reports[span.span_id] = span_stat
                checkpoint_fh.flush()
                print(
                    f"      [{idx}/{len(ordered_spans)}] {span.span_id}: "
                    f"rgs={span_stat['row_groups_sampled']}, "
                    f"wins={span_stat['windows_evaluated']} (tier2={span_stat['tier2_windows_evaluated']}), "
                    f"payload={bytes_used / (1024**3):.3f} GB",
                    flush=True,
                )
        finally:
            fh.close()

    return span_reports, bytes_used


# ==================================================================================================
# Aggregation of the JSONL checkpoint
# ==================================================================================================

def _read_row(line: str) -> JsonObject:
    parsed: object = json.loads(line)
    if not isinstance(parsed, dict):
        raise ValueError(f"checkpoint line is not a JSON object: {line[:80]!r}")
    return jsonable_object(parsed)


def aggregate_window_checkpoint(checkpoint_path: Path, reservoir_size: int = 8192) -> WindowAggregate:
    if not checkpoint_path.exists():
        return {"total_windows": 0, "by_category": {}}

    by_cat: dict[str, dict[str, StreamingStat]] = defaultdict(dict)

    def add(bucket: dict[str, StreamingStat], key: str, value: object) -> None:
        # Non-finite values are serialised as null; they are skipped rather than crashing.
        v = as_float(value)
        if v is None:
            return
        st = bucket.get(key)
        if st is None:
            st = StreamingStat(reservoir_size=reservoir_size)
            bucket[key] = st
        st.add(v)

    total_windows = 0
    tier2_windows = 0
    underflow_count = 0
    trav_verdicts: Counter[str] = Counter()
    stat_verdicts: Counter[str] = Counter()
    trav_failed_gate_counts: Counter[str] = Counter()
    stat_failed_gate_counts: Counter[str] = Counter()

    with open(checkpoint_path, encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            row = _read_row(line)
            total_windows += 1
            if row.get("tier2_evaluated"):
                tier2_windows += 1
            cat = as_str(row.get("category")) or "UNKNOWN"
            if row.get("underflow_risk_unscaled_float64"):
                underflow_count += 1

            bucket = by_cat[cat]
            sd = as_mapping(row.get("stencil_dispersion"))
            add(bucket, "strain_rms", row.get("strain_rms"))
            add(bucket, "fd4_vs_fd6_d1_rel", sd.get("fd4_vs_fd6_d1_rel"))
            add(bucket, "fd4_vs_fd6_d2_rel", sd.get("fd4_vs_fd6_d2_rel"))
            add(bucket, "fd6_vs_fft_tapered_d1_rel", sd.get("fd6_vs_fft_tapered_d1_rel"))
            add(bucket, "op09_wave_residual_max_abs", row.get("op09_wave_residual_max_abs"))
            add(bucket, "op05_same_scheme_residual_max_abs", row.get("op05_same_scheme_residual_max_abs"))
            add(bucket, "op05_cross_scheme_residual_max_abs", row.get("op05_cross_scheme_residual_max_abs"))
            add(bucket, "op05_latent_bures_from_prev", row.get("op05_latent_bures_from_prev"))

            op11 = as_mapping(row.get("op11"))
            if op11:
                add(bucket, "op11_travelling_max_abs", op11.get("travelling_max_abs"))
                add(bucket, "op11_cancellation_ratio", op11.get("cancellation_ratio_stat_over_trav"))
                trav_verdicts[as_str(op11.get("travelling_verdict")) or "NOT_EVALUATED"] += 1
                stat_verdicts[as_str(op11.get("static_verdict")) or "NOT_EVALUATED"] += 1
                for gname in as_mapping(op11.get("travelling_failed_gates")):
                    trav_failed_gate_counts[gname] += 1
                for gname in as_mapping(op11.get("static_failed_gates")):
                    stat_failed_gate_counts[gname] += 1

    return {
        "total_windows": total_windows,
        "tier2_windows": tier2_windows,
        "underflow_risk_unscaled_float64_windows": underflow_count,
        "op11_travelling_verdicts": dict(trav_verdicts),
        "op11_static_verdicts": dict(stat_verdicts),
        "op11_travelling_failed_gate_counts": dict(trav_failed_gate_counts),
        "op11_static_failed_gate_counts": dict(stat_failed_gate_counts),
        "by_category": {
            cat: {k: st.to_dict() for k, st in metrics.items()} for cat, metrics in by_cat.items()
        },
    }


# ==================================================================================================
# CLI
# ==================================================================================================

@dataclass(frozen=True)
class GwoscArgs:
    repo_root: Path
    output_dir: Path
    detectors: list[str]
    max_gb: float
    budget_mode: BudgetMode
    masks_only: bool
    verbose_census: bool
    dry_run_synthetic: bool
    workers: int
    max_row_groups_per_span: int
    second_stride: int
    window_samples: int
    windows_per_second: int
    tier2_stride: int
    bures_stride: int
    probe_amplitude: float
    include_op11: bool
    include_op19: bool


def parse_args(argv: Sequence[str] | None = None) -> GwoscArgs:
    p = argparse.ArgumentParser(
        description="Budgeted, two-tier SCRO review of astro-legacy-archive/gwosc-o1-strain."
    )
    p.add_argument("--repo-root", type=Path, default=_DEFAULT_ROOT)
    p.add_argument("--output-dir", type=Path, default=Path("gwosc_o1_scro_results"))
    p.add_argument("--detectors", nargs="+", choices=("H1", "L1"), default=["H1", "L1"])
    p.add_argument("--max-gb", type=float, default=1.0, help="Download payload budget in GiB (0 = unlimited)")
    p.add_argument(
        "--budget-mode",
        choices=("strict", "masks-plus-strain"),
        default="strict",
        help="strict: cap masks+strain within max-gb; masks-plus-strain: full masks then cap strain",
    )
    p.add_argument("--masks-only", action="store_true", help="Run Stage 1-3 census across spans & masks only")
    p.add_argument("--verbose-census", action="store_true", help="Log every single completed mask span")
    p.add_argument("--dry-run-synthetic", action="store_true", help="Offline control + OP_11 verification")
    p.add_argument("--workers", type=int, default=8, help="Concurrent download workers for Stage 3 cached masks")
    p.add_argument("--max-row-groups-per-span", type=int, default=1, help="DATA==1 Strain row groups sampled per span")
    p.add_argument("--second-stride", type=int, default=30, help="Evaluate SCRO every N seconds inside each row group")
    p.add_argument("--window-samples", type=int, default=256, help="Samples per SCRO window (> 12)")
    p.add_argument("--windows-per-second", type=int, default=1, help="Windows evaluated within each sampled second")
    p.add_argument("--tier2-stride", type=int, default=1, help="Run Tier-2 OP_11/OP_19 every N windows (0 = anomalies/events only)")
    p.add_argument("--bures-stride", type=int, default=1, help="Run compare_latent_states every N windows (0 = disable)")
    p.add_argument("--probe-amplitude", type=float, default=1e-4, help="Target perturbation scale for OP_11/OP_19")
    p.add_argument("--no-op11", dest="include_op11", action="store_false", help="Skip OP_11 evaluations")
    p.add_argument("--no-op19", dest="include_op19", action="store_false", help="Skip OP_19 sector evaluations")
    ns = p.parse_args(argv)

    args = GwoscArgs(
        repo_root=Path(ns.repo_root),
        output_dir=Path(ns.output_dir),
        detectors=[str(d) for d in ns.detectors],
        max_gb=float(ns.max_gb),
        budget_mode="strict" if ns.budget_mode == "strict" else "masks-plus-strain",
        masks_only=bool(ns.masks_only),
        verbose_census=bool(ns.verbose_census),
        dry_run_synthetic=bool(ns.dry_run_synthetic),
        workers=int(ns.workers),
        max_row_groups_per_span=int(ns.max_row_groups_per_span),
        second_stride=int(ns.second_stride),
        window_samples=int(ns.window_samples),
        windows_per_second=int(ns.windows_per_second),
        tier2_stride=int(ns.tier2_stride),
        bures_stride=int(ns.bures_stride),
        probe_amplitude=float(ns.probe_amplitude),
        include_op11=bool(ns.include_op11),
        include_op19=bool(ns.include_op19),
    )

    if args.window_samples <= PENCIL_TRANSVERSE:
        p.error(f"--window-samples must be > {PENCIL_TRANSVERSE}")
    if args.window_samples + 6 > SAMPLE_RATE_HZ:
        p.error(f"--window-samples + 6 must be <= {SAMPLE_RATE_HZ}")
    if args.windows_per_second < 1:
        p.error("--windows-per-second must be >= 1")
    if args.second_stride < 1:
        p.error("--second-stride must be >= 1")
    if args.workers < 1:
        p.error("--workers must be >= 1")
    if args.max_row_groups_per_span < 1:
        p.error("--max-row-groups-per-span must be >= 1")
    if args.tier2_stride < 0 or args.bures_stride < 0:
        p.error("--tier2-stride and --bures-stride must be >= 0")
    if not math.isfinite(args.probe_amplitude) or args.probe_amplitude <= 0.0:
        p.error("--probe-amplitude must be a positive finite float")
    if not math.isfinite(args.max_gb) or args.max_gb < 0.0:
        p.error("--max-gb must be a non-negative finite float")

    return args


# ==================================================================================================
# Synthetic dry run
# ==================================================================================================

def run_synthetic_dry_run(client: ScroClient, args: GwoscArgs) -> int:
    print("[dry-run] Running SCRO pre-flight controls (incl. OP_11 Test A/B in lt-ms)...", flush=True)
    preflight = run_preflight_controls(client, args.probe_amplitude)
    print(
        f"[dry-run] Pre-flight PASS: OP_05 clean={preflight['op05_clean_residual']:.2e}, "
        f"defect={preflight['op05_sign_defect_residual']:.2e}"
    )

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    n_win = args.window_samples
    dz_s = C_GEOM / SAMPLE_RATE_HZ
    dz_ms = dz_s * METRIC_COORD_SCALE
    engines = create_scro_engines(client, dz_s, dz_ms)
    scratch = WindowScratch.create(n_win)
    timings = TimingAccumulator()

    t_arr = np.arange(n_win + 6, dtype=np.float64) / SAMPLE_RATE_HZ
    h_gw: F64Array = 1e-21 * np.sin(2.0 * math.pi * 150.0 * t_arr)

    rec_gw, tok_a = evaluate_strain_window(
        client, engines, scratch, h_gw,
        detector="H1", span_id="SYNTH-H1", gps_sec=1126259462, sample_offset=3,
        dq_val=DQ_CBC_ALL_MASK, inj_val=INJ_ALL_ABSENT_MASK,
        probe_amplitude=args.probe_amplitude, run_tier2=True,
        include_op11=args.include_op11, include_op19=args.include_op19,
        compare_bures=False, prev_op05_token=None, timings=timings,
        use_reusable_scratch=True,
    )
    rec_gw_fresh, _ = evaluate_strain_window(
        client, create_scro_engines(client, dz_s, dz_ms), scratch, h_gw,
        detector="H1", span_id="SYNTH-H1", gps_sec=1126259462, sample_offset=3,
        dq_val=DQ_CBC_ALL_MASK, inj_val=INJ_ALL_ABSENT_MASK,
        probe_amplitude=args.probe_amplitude, run_tier2=True,
        include_op11=args.include_op11, include_op19=args.include_op19,
        compare_bures=False, prev_op05_token=None,
        use_reusable_scratch=False,
    )
    assert rec_gw["op05_same_scheme_residual_max_abs"] == rec_gw_fresh["op05_same_scheme_residual_max_abs"]
    assert rec_gw["op05_cross_scheme_residual_max_abs"] == rec_gw_fresh["op05_cross_scheme_residual_max_abs"]
    assert rec_gw["op09_wave_residual_max_abs"] == rec_gw_fresh["op09_wave_residual_max_abs"]
    if args.include_op11:
        assert rec_gw["op11"]["travelling_max_abs"] == rec_gw_fresh["op11"]["travelling_max_abs"]
        assert rec_gw["op11"]["static_max_abs"] == rec_gw_fresh["op11"]["static_max_abs"]

    h_glitch: F64Array = 1e-18 * rng.standard_normal(n_win + 6)
    rec_gl, _ = evaluate_strain_window(
        client, engines, scratch, h_glitch,
        detector="H1", span_id="SYNTH-H1", gps_sec=1126259463, sample_offset=3,
        dq_val=DQ_DATA_BIT, inj_val=INJ_ALL_ABSENT_MASK,
        probe_amplitude=args.probe_amplitude, run_tier2=True,
        include_op11=args.include_op11, include_op19=args.include_op19,
        compare_bures=True, prev_op05_token=tok_a, timings=timings,
        use_reusable_scratch=True,
    )

    d1_gw = rec_gw["stencil_dispersion"]["fd4_vs_fd6_d1_rel"]
    d1_gl = rec_gl["stencil_dispersion"]["fd4_vs_fd6_d1_rel"]
    fft_gw = rec_gw["stencil_dispersion"]["fd6_vs_fft_tapered_d1_rel"]
    fft_gl = rec_gl["stencil_dispersion"]["fd6_vs_fft_tapered_d1_rel"]
    print(f"[dry-run] FD4 vs FD6 d1 rel: wave={d1_gw:.3e}, glitch={d1_gl:.3e}")
    print(f"[dry-run] FD6 vs FFT d1 rel (Hann-tapered): wave={fft_gw:.3e}, glitch={fft_gl:.3e}")
    print(f"[dry-run] OP_05 same-scheme={rec_gw['op05_same_scheme_residual_max_abs']:.3e}, "
          f"cross-scheme={rec_gw['op05_cross_scheme_residual_max_abs']:.3e}")

    nan_prop_ok = _probe_nan_propagation(client, engines.fd4, np.zeros(128, dtype=np.float64))

    dry_run_path = out_dir / "scro_o1_dry_run.json"
    write_json(
        dry_run_path,
        {
            "preflight": preflight,
            "nan_propagation_observed": nan_prop_ok,
            "synthetic_gw_window_testC": rec_gw,
            "synthetic_glitch_window_testC": rec_gl,
            "timings": timings.summary(),
            "peak_rss_mb": peak_rss_mb(),
            "requirements": client.requirements_summary(),
        },
    )

    assert d1_gl > 10.0 * d1_gw, f"Expected glitch d1 dispersion {d1_gl} >> wave {d1_gw}"
    assert rec_gw["underflow_risk_unscaled_float64"] is True
    assert nan_prop_ok is True

    if args.include_op11:
        op11 = rec_gw["op11"]
        print("\n[dry-run] OP_11 Test C (lt-ms coordinate scale) diagnostic")
        print(f"  [OP11] Travelling status       : {op11['travelling_status']} ({op11['travelling_verdict']})")
        print(f"  [OP11] Static status           : {op11['static_status']} ({op11['static_verdict']})")
        print(f"  [OP11] Travelling gates        : {op11['travelling_gates']}")
        print(f"  [OP11] Static gates            : {op11['static_gates']}")
        print(f"  [OP11] Travelling res (s^-2)   : {op11['travelling_max_abs']:.6e}")
        print(f"  [OP11] Static res (s^-2)       : {op11['static_max_abs']:.6e}")
        ratio = op11["cancellation_ratio_stat_over_trav"]
        print(f"  [OP11] Cancellation ratio      : {ratio:.3e}" if ratio is not None
              else "  [OP11] Cancellation ratio      : n/a (travelling residual is 0)")
        assert op11["travelling_gates_ok"], (
            f"OP_11 travelling-wave verification failed: {op11['travelling_failed_gates']}"
        )

    print(f"\n[dry-run] All assertions passed. Report written to {dry_run_path}")
    return 0


# ==================================================================================================
# Main
# ==================================================================================================

_SCIENTIFIC_SCOPE_NOTES: list[str] = [
    "Raw O1 strain is a 1D single-detector scalar time series; 3D/4D SCRO operators "
    "evaluate an explicit (12, 12, N_win) TT plane-wave embedding with c = 1.",
    "OP_11 and OP_19 are evaluated in millisecond geometric units (S = 1000 ms/s, "
    "dx' = 1000/16384 ~ 0.061035 lt-ms) because libscro's OP_11 commutation gate "
    "uses an unnormalised 1e-10 threshold on float64 mixed partials (~7.15 * eps/dx^2).",
    "Nonlinear metric operators (OP_11, OP_19) use explicit float64 scaling Lambda so "
    "Lambda * max|h| = probe_amplitude, avoiding 1.0 + 1e-21 == 1.0 cancellation.",
    "OP_11 and OP_19 use boundary='one_sided'; fd6_vs_fft_tapered_d1_rel compares "
    "derivatives of a Hann-tapered signal as a cross-scheme dispersion diagnostic.",
    "OP_09 measures 1D wave-equation consistency (-dt2_h + d2_z_h), not spin-2 Weyl Psi_4.",
]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes_budget: int | None = int(args.max_gb * (1024 ** 3)) if args.max_gb > 0 else None

    with ScroClient.open(args.repo_root, default_dx=1.0 / SAMPLE_RATE_HZ) as client:
        if args.dry_run_synthetic:
            return run_synthetic_dry_run(client, args)

        try:
            importlib.import_module("huggingface_hub")
            importlib.import_module("pyarrow.parquet")
        except ImportError as exc:
            print(
                f"Missing required dependency ({exc}). Install with:\n"
                f"    pip install huggingface_hub pyarrow numpy",
                file=sys.stderr,
            )
            return 2

        stage_timings: dict[str, float] = {}
        op_timings = TimingAccumulator()
        t_start = time.perf_counter()

        print("[1/5] Pre-flight SCRO self-check & planted-defect controls...", flush=True)
        t = time.perf_counter()
        preflight = run_preflight_controls(client, args.probe_amplitude)
        stage_timings["preflight_s"] = round(time.perf_counter() - t, 4)

        print(f"[2/5] Discovering corpus spans in {DATASET_REPO}...", flush=True)
        t = time.perf_counter()
        spans, catalog_summary = discover_corpus_spans(args.detectors)
        stage_timings["catalog_s"] = round(time.perf_counter() - t, 4)
        print(
            f"      Found {catalog_summary['total_spans']} spans "
            f"({catalog_summary['span_counts']}), "
            f"missing_mask_sizes={catalog_summary['missing_mask_sizes']}",
            flush=True,
        )

        print("[3/5] Running cached 1 Hz DQmask + Injmask census...", flush=True)
        t = time.perf_counter()
        mask_cap = max_bytes_budget if (args.budget_mode == "strict") else None
        census = run_full_mask_census(
            spans, workers=args.workers, max_mask_bytes=mask_cap, verbose=args.verbose_census
        )
        stage_timings["mask_census_s"] = round(time.perf_counter() - t, 4)

        write_json(
            out_dir / "scro_o1_inventory.json",
            {
                "generated_utc": now_utc_iso(),
                "catalog": catalog_summary,
                "census": census.report,
                "spans": [dataclasses.asdict(s) for s in census.summaries],
            },
        )
        print(
            f"      Census complete ({census.mask_bytes / (1024**2):.1f} MB estimated payload, "
            f"truncated={census.truncated}): coincident clean H1+L1 seconds = "
            f"{census.report['coincidence']['coincident_clean_seconds']:,}",
            flush=True,
        )

        if args.masks_only:
            client.write_requirements(out_dir / "scro_o1_requirements.json")
            stage_timings["total_wall_s"] = round(time.perf_counter() - t_start, 4)
            write_json(
                out_dir / "scro_o1_summary.json",
                {
                    "mode": "masks_only",
                    "preflight": preflight,
                    "bytes_estimated_payload_total": census.mask_bytes,
                    "stage_timings_s": stage_timings,
                    "peak_rss_mb": peak_rss_mb(),
                    "inventory_file": str(out_dir / "scro_o1_inventory.json"),
                    "requirements_coverage": client.requirements_summary(),
                },
            )
            return 0

        budget_label = f"{args.max_gb:.2f} GB" if max_bytes_budget is not None else "unlimited"
        print(f"[4/5] Sampling DATA==1 Strain row groups across O1 ({args.budget_mode} budget: {budget_label})...", flush=True)
        t = time.perf_counter()
        hf_fs = _make_hf_filesystem()  # single-threaded main-loop usage only
        dz_s = C_GEOM / SAMPLE_RATE_HZ
        engines = create_scro_engines(client, dz_s, dz_s * METRIC_COORD_SCALE)
        scratch = WindowScratch.create(args.window_samples)
        stream_cfg = StreamConfig(
            mask_bytes_used=census.mask_bytes if args.budget_mode == "strict" else 0,
            max_bytes_budget=max_bytes_budget,
            second_stride=args.second_stride,
            window_samples=args.window_samples,
            windows_per_second=args.windows_per_second,
            max_row_groups_per_span=args.max_row_groups_per_span,
            tier2_stride=args.tier2_stride,
            bures_stride=args.bures_stride,
            probe_amplitude=args.probe_amplitude,
            include_op11=args.include_op11,
            include_op19=args.include_op19,
        )
        checkpoint_path = out_dir / "scro_o1_windows.jsonl"
        with open(checkpoint_path, "w", encoding="utf-8") as ckpt_fh:
            streamed_spans, total_bytes = stream_budgeted_corpus(
                client, engines, scratch, hf_fs, spans, census.packed_masks, stream_cfg,
                checkpoint_fh=ckpt_fh, timings=op_timings,
            )
        stage_timings["strain_streaming_s"] = round(time.perf_counter() - t, 4)
        total_payload_bytes = total_bytes if args.budget_mode == "strict" else (census.mask_bytes + total_bytes)

        print("[5/5] Aggregating stratified corpus summary & RequirementLedger...", flush=True)
        t = time.perf_counter()
        window_summary = aggregate_window_checkpoint(checkpoint_path)
        client.write_requirements(out_dir / "scro_o1_requirements.json")
        stage_timings["aggregation_s"] = round(time.perf_counter() - t, 4)

        n_wins = window_summary["total_windows"]
        throughput = round(n_wins / max(stage_timings["strain_streaming_s"], 1e-9), 2)
        stage_timings["total_wall_s"] = round(time.perf_counter() - t_start, 4)

        write_json(
            out_dir / "scro_o1_summary.json",
            {
                "generated_utc": now_utc_iso(),
                "dataset": DATASET_REPO,
                "budget_mode": args.budget_mode,
                "max_gb_budget": args.max_gb,
                "bytes_accounting_note": (
                    "Estimated from Hub file sizes and Parquet column total_compressed_size metadata "
                    "(not OS/socket-level HTTP transfer bytes)."
                ),
                "bytes_estimated_payload_total": total_payload_bytes,
                "bytes_estimated_payload_masks": census.mask_bytes,
                "bytes_estimated_payload_strain": total_payload_bytes - census.mask_bytes,
                "performance": {
                    "stage_timings_s": stage_timings,
                    "windows_per_second": throughput,
                    "peak_rss_mb": peak_rss_mb(),
                    "operator_timings": op_timings.summary(),
                },
                "preflight": preflight,
                "catalog": catalog_summary,
                "census": census.report,
                "streamed_spans": streamed_spans,
                "window_analysis": window_summary,
                "requirements_coverage": client.requirements_summary(),
                "scientific_scope_notes": _SCIENTIFIC_SCOPE_NOTES,
            },
        )
        print(
            f"[done] Reviewed {total_payload_bytes / (1024**3):.3f} GB estimated payload across "
            f"{len(streamed_spans)} spans ({n_wins} windows @ {throughput} win/s, "
            f"peak RSS={peak_rss_mb()} MB). Summary -> {out_dir / 'scro_o1_summary.json'}",
            flush=True,
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
