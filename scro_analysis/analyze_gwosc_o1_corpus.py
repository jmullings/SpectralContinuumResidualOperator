#!/usr/bin/env python3
"""
SCRO Budgeted Corpus Review for ``astro-legacy-archive/gwosc-o1-strain`` (v2.3)
===============================================================================
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import concurrent.futures
import dataclasses
import datetime as dt
import json
import math
import os
import re
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent


def _import_scro(repo_root: Path) -> Any:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import scro_harness as SCRO  # type: ignore[import-not-found]
    return SCRO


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
INJ_BITS: Dict[int, str] = {
    0: "NO_CBC_HW_INJ",
    1: "NO_BURST_HW_INJ",
    2: "NO_DETCHAR_HW_INJ",
    3: "NO_CW_HW_INJ",
    4: "NO_STOCH_HW_INJ",
}
INJ_ALL_ABSENT_MASK = 0b11111

O1_KNOWN_EVENTS: Dict[str, int] = {
    "GW150914": 1126259462,
    "GW151012": 1128678900,
    "GW151226": 1135136350,
}


def jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.ravel().tolist()]
    if obj is None or isinstance(obj, str):
        return obj
    if hasattr(obj, "item"):
        return jsonable(obj.item())
    return str(obj)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(jsonable(payload), fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = raw if sys.platform == "darwin" else raw * 1024
    return round(rss_bytes / (1024.0 * 1024.0), 2)


class StreamingStat:
    """O(1)-memory Welford running stats + bounded reservoir for percentiles."""

    def __init__(self, reservoir_size: int = 4096, seed: int = 2026) -> None:
        self.count = 0
        self.total = 0.0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_val = math.inf
        self.max_val = -math.inf
        self._cap = reservoir_size
        self._res: List[float] = []
        self._rng = np.random.default_rng(seed)

    def add(self, value: float) -> None:
        v = float(value)
        if not math.isfinite(v):
            return
        self.count += 1
        self.total += v
        if v < self.min_val:
            self.min_val = v
        if v > self.max_val:
            self.max_val = v
        delta = v - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (v - self.mean)

        if len(self._res) < self._cap:
            self._res.append(v)
        else:
            j = int(self._rng.integers(0, self.count))
            if j < self._cap:
                self._res[j] = v

    def to_dict(self, scale: float = 1.0) -> Dict[str, Any]:
        if self.count == 0:
            return {"count": 0}
        arr = np.asarray(self._res, dtype=np.float64) * scale
        std = math.sqrt(self.m2 / (self.count - 1)) if self.count > 1 else 0.0
        return {
            "count": self.count,
            "total": self.total * scale,
            "mean": self.mean * scale,
            "std": std * scale,
            "min": self.min_val * scale,
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": self.max_val * scale,
            "percentiles_exact": self.count <= self._cap,
        }


class TimingAccumulator:
    def __init__(self, reservoir_size: int = 4096) -> None:
        self._cap = reservoir_size
        self._stats: Dict[str, StreamingStat] = {}

    def record(self, key: str, elapsed_s: float) -> None:
        st = self._stats.get(key)
        if st is None:
            st = StreamingStat(reservoir_size=self._cap)
            self._stats[key] = st
        st.add(elapsed_s)

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, st in sorted(self._stats.items()):
            d = st.to_dict(scale=1000.0)
            if d["count"] == 0:
                continue
            out[k] = {
                "count": d["count"],
                "total_s": round(d["total"] / 1000.0, 6),
                "mean_ms": round(d["mean"], 4),
                "median_ms": round(d["median"], 4),
                "p95_ms": round(d["p95"], 4),
                "max_ms": round(d["max"], 4),
                "percentiles_exact": d["percentiles_exact"],
            }
        return out


@dataclasses.dataclass
class SCROEngines:
    fd4: Any
    fd6: Any
    fft: Any
    fd4_metric: Any


def create_scro_engines(harness: Any, dz_s: float, dz_metric: float) -> SCROEngines:
    return SCROEngines(
        fd4=harness.use("StandardGridSCRO", dx=dz_s, target_dim=9),
        fd6=harness.use("HighOrderFD6SCRO", dx=dz_s, target_dim=9),
        fft=harness.use("FourierSpectralSCRO", dx=dz_s, target_dim=9),
        fd4_metric=harness.use("StandardGridSCRO", dx=dz_metric, target_dim=9),
    )


@dataclasses.dataclass
class WindowScratch:
    n_win: int
    pencil: Tuple[int, int, int]
    zero_scalar: np.ndarray
    one_scalar: np.ndarray
    zero_tensor3: np.ndarray
    taper_1d: np.ndarray
    dt_gamma: np.ndarray
    K_same: np.ndarray
    K_cross: np.ndarray
    gamma3: np.ndarray
    K3: np.ndarray
    g4_trav: np.ndarray
    dt_g4: np.ndarray
    dtt_g4: np.ndarray
    g4_stat: np.ndarray

    @classmethod
    def create(cls, n_win: int) -> "WindowScratch":
        pencil = (PENCIL_TRANSVERSE, PENCIL_TRANSVERSE, n_win)
        z_s = np.zeros(pencil, dtype=np.float64)
        o_s = np.ones(pencil, dtype=np.float64)
        z_t3 = np.zeros((3, 3) + pencil, dtype=np.float64)
        taper = np.hanning(n_win)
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


def _record_residuals_dict(rec: Any) -> Dict[str, float]:
    return {
        "mean_abs_residual": float(rec.mean_abs_residual),
        "rms_residual": float(rec.rms_residual),
        "max_abs_residual": float(rec.max_abs_residual),
    }


@dataclasses.dataclass(frozen=True)
class SpanDescriptor:
    detector: str
    gps_start: int
    gps_stop: int
    strain_file: Optional[str]
    dqmask_file: Optional[str]
    injmask_file: Optional[str]
    strain_repo_bytes: Optional[int] = None
    dqmask_repo_bytes: Optional[int] = None
    injmask_repo_bytes: Optional[int] = None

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
    def mask_repo_bytes(self) -> Optional[int]:
        if self.dqmask_repo_bytes is None or self.injmask_repo_bytes is None:
            return None
        return self.dqmask_repo_bytes + self.injmask_repo_bytes


@dataclasses.dataclass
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
    injection_type_seconds: Dict[str, int] = dataclasses.field(default_factory=dict)
    timestream_verified: bool = False
    timestream_errors: List[str] = dataclasses.field(default_factory=list)


# ==================================================================================================
# Stage 1 & 2: Corpus Discovery & Batched Size Resolution
# ==================================================================================================

def _resolve_missing_sizes(api: Any, file_sizes: Dict[str, int], paths: Sequence[str]) -> None:
    missing = [p for p in paths if p not in file_sizes]
    if not missing:
        return
    get_info = getattr(api, "get_paths_info", None)
    if callable(get_info):
        for i in range(0, len(missing), 500):
            chunk = missing[i : i + 500]
            for info in get_info(repo_id=DATASET_REPO, repo_type="dataset", paths=chunk):
                p = getattr(info, "path", None)
                sz = getattr(info, "size", None)
                if p and isinstance(sz, int):
                    file_sizes[p] = sz


def discover_corpus_spans(detectors: Sequence[str]) -> Tuple[List[SpanDescriptor], Dict[str, Any]]:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi()
    file_sizes: Dict[str, int] = {}
    parquet_files: List[str] = []

    for item in api.list_repo_tree(repo_id=DATASET_REPO, repo_type="dataset", recursive=True):
        path = getattr(item, "path", "")
        if path.endswith(".parquet"):
            parquet_files.append(path)
            sz = getattr(item, "size", None)
            if isinstance(sz, int):
                file_sizes[path] = sz
    parquet_files.sort()

    # Batch-resolve any mask file sizes that list_repo_tree omitted
    mask_paths = [p for p in parquet_files if p.endswith(("-DQmask.parquet", "-Injmask.parquet"))]
    _resolve_missing_sizes(api, file_sizes, mask_paths)

    grouped: Dict[Tuple[str, int, int], Dict[str, str]] = defaultdict(dict)
    unmatched: List[str] = []

    for fname in parquet_files:
        base = os.path.basename(fname)
        m = FILENAME_RE.match(base)
        if not m:
            unmatched.append(fname)
            continue
        det = m.group("detector")
        if det not in detectors:
            continue
        key = (det, int(m.group("gps_start")), int(m.group("gps_stop")))
        grouped[key][m.group("column")] = fname

    spans: List[SpanDescriptor] = []
    for (det, start, stop) in sorted(grouped):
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
    dur_by_det: Dict[str, int] = defaultdict(int)
    overlaps: List[str] = []

    prev_end: Dict[str, int] = {}
    for s in spans:
        dur_by_det[s.detector] += s.duration_s
        if s.detector in prev_end and s.gps_start < prev_end[s.detector]:
            overlaps.append(f"{s.span_id} overlaps previous end {prev_end[s.detector]}")
        prev_end[s.detector] = max(prev_end.get(s.detector, 0), s.gps_stop)

    summary = {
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


def _open_parquet_stream(hf_fs: Any, rel_path: str) -> Tuple[Any, Any]:
    """Single-threaded streaming Parquet opener (used for large Strain files in Stage 4)."""
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    uri = f"datasets/{DATASET_REPO}/{rel_path}"
    f = hf_fs.open(uri, "rb")
    return pq.ParquetFile(f), f


def _open_parquet_cached(rel_path: str) -> Any:
    """Thread-safe, cache-backed Parquet opener for small mask files (Stage 3)."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    local_path = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        filename=rel_path,
    )
    return pq.ParquetFile(local_path)


def _compressed_rg_bytes(pf: Any, rg_idx: int) -> int:
    rg = pf.metadata.row_group(rg_idx)
    return sum(rg.column(c).total_compressed_size for c in range(rg.num_columns))


def _compressed_file_bytes(pf: Any) -> int:
    return sum(_compressed_rg_bytes(pf, i) for i in range(pf.num_row_groups))


def _validate_timestream_metadata(
    pf: Any, expected_det: str, expected_start: int, expected_stop: int, expected_rate: int
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    raw_meta = pf.metadata.metadata or pf.schema_arrow.metadata or {}
    if b"timestream" not in raw_meta:
        return False, ["missing b'timestream' Parquet schema metadata"]

    try:
        ts = json.loads(raw_meta[b"timestream"].decode("utf-8"))
    except Exception as exc:
        return False, [f"invalid b'timestream' JSON: {exc}"]

    sampling = ts.get("sampling", {})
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


def classify_second(dq: int, inj: int) -> str:
    if (dq & DQ_DATA_BIT) == 0:
        return "NO_DATA"
    if (dq & DQ_CBC_ALL_MASK) != DQ_CBC_ALL_MASK:
        return "DQ_FAILED"
    if (inj & INJ_ALL_ABSENT_MASK) != INJ_ALL_ABSENT_MASK:
        return "HAS_HW_INJECTION"
    return "CLEAN_SCIENCE"


def _load_span_masks_cached(span: SpanDescriptor) -> Tuple[SpanMaskSummary, np.ndarray, np.ndarray]:
    if not span.dqmask_file or not span.injmask_file:
        raise ValueError(f"Span {span.span_id} is missing mask files")

    pf_dq = _open_parquet_cached(span.dqmask_file)
    ok_dq, err_dq = _validate_timestream_metadata(
        pf_dq, span.detector, span.gps_start, span.gps_stop, 1
    )
    dq_bytes = span.dqmask_repo_bytes or _compressed_file_bytes(pf_dq)
    dq_arr = pf_dq.read(columns=["DQmask"]).column("DQmask").to_numpy(zero_copy_only=False)

    pf_inj = _open_parquet_cached(span.injmask_file)
    ok_inj, err_inj = _validate_timestream_metadata(
        pf_inj, span.detector, span.gps_start, span.gps_stop, 1
    )
    inj_bytes = span.injmask_repo_bytes or _compressed_file_bytes(pf_inj)
    inj_arr = pf_inj.read(columns=["Injmask"]).column("Injmask").to_numpy(zero_copy_only=False)

    dq_u = np.asarray(dq_arr, dtype=np.uint32)
    inj_u = np.asarray(inj_arr, dtype=np.uint32)

    data_ok = (dq_u & DQ_DATA_BIT) != 0
    cbc_ok = (dq_u & DQ_CBC_ALL_MASK) == DQ_CBC_ALL_MASK
    burst_ok = (dq_u & DQ_BURST_ALL_MASK) == DQ_BURST_ALL_MASK
    inj_absent = (inj_u & INJ_ALL_ABSENT_MASK) == INJ_ALL_ABSENT_MASK

    part_no_data = ~data_ok
    part_dq_fail = data_ok & ~cbc_ok
    part_hw_inj = data_ok & cbc_ok & ~inj_absent
    part_clean = data_ok & cbc_ok & inj_absent

    inj_counts: Dict[str, int] = {}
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


def _extract_true_intervals(gps_start: int, mask_bool: np.ndarray) -> List[Tuple[int, int]]:
    if mask_bool.size == 0 or not np.any(mask_bool):
        return []
    padded = np.concatenate(([False], mask_bool, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1) + gps_start
    stops = np.flatnonzero(diffs == -1) + gps_start
    return [(int(a), int(b)) for a, b in zip(starts, stops)]


def compute_coincident_intervals(
    clean_intervals_by_det: Dict[str, List[Tuple[int, int]]]
) -> Dict[str, Any]:
    h1 = sorted(clean_intervals_by_det.get("H1", []))
    l1 = sorted(clean_intervals_by_det.get("L1", []))
    if not h1 or not l1:
        return {"coincident_clean_seconds": 0, "coincident_segments": 0, "sample_segments": []}

    i = j = 0
    total_s = 0
    segments: List[Tuple[int, int]] = []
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


def run_full_mask_census(
    spans: Sequence[SpanDescriptor],
    workers: int = 8,
    max_mask_bytes: Optional[int] = None,
    verbose: bool = False,
) -> Tuple[List[SpanMaskSummary], Dict[str, Any], Dict[str, np.ndarray], int, bool]:
    complete_spans = [s for s in spans if s.is_complete]
    skipped_incomplete = [s.span_id for s in spans if not s.is_complete]
    if skipped_incomplete:
        print(f"  [census] Skipping {len(skipped_incomplete)} incomplete spans: {skipped_incomplete[:5]}", flush=True)

    selected_spans: List[SpanDescriptor] = []
    unprocessed_spans: List[str] = []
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

    summaries: List[SpanMaskSummary] = []
    failed_spans: List[Dict[str, str]] = []
    clean_intervals: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    packed_masks: Dict[str, np.ndarray] = {}
    total_mask_bytes = 0
    done_count = 0

    # Fix 1 & 2: thread-safe hf_hub_download + as_completed + per-task timeout & logging
    overall_timeout = max(300.0, total_sel * 10.0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_load_span_masks_cached, sp): sp for sp in selected_spans}
        for fut in concurrent.futures.as_completed(futures, timeout=overall_timeout):
            sp = futures[fut]
            done_count += 1
            try:
                summ, dq_u, inj_u = fut.result(timeout=60.0)
            except Exception as exc:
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

    totals_by_det: Dict[str, Dict[str, Any]] = {}
    for det in sorted({s.detector for s in summaries}):
        sub = [s for s in summaries if s.detector == det]
        inj_agg: Dict[str, int] = defaultdict(int)
        for s in sub:
            for k, v in s.injection_type_seconds.items():
                inj_agg[k] += v
        totals_by_det[det] = {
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

    coincidence = compute_coincident_intervals(clean_intervals)
    event_coverage: Dict[str, Dict[str, Any]] = {}
    for ev_name, ev_gps in O1_KNOWN_EVENTS.items():
        ev_info: Dict[str, Any] = {"gps": ev_gps, "detectors": {}}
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

    census_report = {
        "mask_bytes_estimated_payload": total_mask_bytes,
        "mask_budget_truncated": len(unprocessed_spans) > 0,
        "unprocessed_mask_spans": unprocessed_spans,
        "skipped_incomplete_spans": skipped_incomplete,
        "failed_mask_spans": failed_spans,
        "totals_by_detector": totals_by_det,
        "coincidence": coincidence,
        "known_o1_event_coverage": event_coverage,
    }
    return summaries, census_report, packed_masks, total_mask_bytes, len(unprocessed_spans) > 0


# ==================================================================================================
# Stage 3: Pre-Flight Controls & Millisecond-Scaled OP_11 Verification
# ==================================================================================================

def _build_tt_4d_metric(
    h_3d: np.ndarray,
    dt_h_3d: Optional[np.ndarray] = None,
    dtt_h_3d: Optional[np.ndarray] = None,
    *,
    g_out: Optional[np.ndarray] = None,
    dt_out: Optional[np.ndarray] = None,
    dtt_out: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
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

    dt_g = None
    if dt_h_3d is not None:
        if dt_out is None:
            dt_g = np.zeros_like(g)
        else:
            dt_g = dt_out
            dt_g.fill(0.0)
        dt_g[1, 1] = dt_h_3d
        dt_g[2, 2] = -dt_h_3d

    dtt_g = None
    if dtt_h_3d is not None:
        if dtt_out is None:
            dtt_g = np.zeros_like(g)
        else:
            dtt_g = dtt_out
            dtt_g.fill(0.0)
        dtt_g[1, 1] = dtt_h_3d
        dtt_g[2, 2] = -dtt_h_3d

    return g, dt_g, dtt_g


def _inspect_op11_record(rec: Any) -> Dict[str, Any]:
    gates = dict(rec.metadata.get("gates", {}))
    failed = {name: val for name, val in gates.items() if val is not True}
    if not gates:
        verdict = "NOT_EVALUATED"
    elif failed:
        verdict = "FAIL"
    else:
        verdict = "PASS"

    return {
        "status": rec.status,
        "gate_verdict": verdict,
        "residuals": _record_residuals_dict(rec),
        "gates": gates,
        "failed_gates": failed,
        "gates_ok": verdict == "PASS",
        "commutation_raw": rec.metadata.get("commutation"),
        "metadata": jsonable(rec.metadata),
    }


def run_op11_analytic_test_ab(
    harness: Any, probe_amplitude: float, n_win: int = 64
) -> Dict[str, Any]:
    dz_ms = (C_GEOM / SAMPLE_RATE_HZ) * METRIC_COORD_SCALE
    eng = harness.use("StandardGridSCRO", dx=dz_ms, target_dim=9)
    pencil = (PENCIL_TRANSVERSE, PENCIL_TRANSVERSE, n_win)
    k_wave = 2.0 * math.pi / (n_win * dz_ms)
    omega = C_GEOM * k_wave
    z_1d = np.arange(n_win) * dz_ms
    h_3d = np.broadcast_to((probe_amplitude * np.sin(k_wave * z_1d))[None, None, :], pencil)
    dt_fwd = np.broadcast_to((-probe_amplitude * omega * np.cos(k_wave * z_1d))[None, None, :], pencil)
    dt_bwd = np.broadcast_to((+probe_amplitude * omega * np.cos(k_wave * z_1d))[None, None, :], pencil)
    dtt_3d = np.broadcast_to((-probe_amplitude * (omega ** 2) * np.sin(k_wave * z_1d))[None, None, :], pencil)

    out: Dict[str, Any] = {"dx_lt_ms": dz_ms, "coord_scale_ms_per_s": METRIC_COORD_SCALE}
    for boundary in ("one_sided", "periodic"):
        g_s, _, _ = _build_tt_4d_metric(h_3d, None, None)
        rec_s = harness.eval(
            "OP_11", engine=eng, g=g_s, T=None, dt_g=None, dtt_g=None,
            dx=dz_ms, boundary=boundary, method="direct",
        )
        out[f"testB_static_{boundary}"] = _inspect_op11_record(rec_s)

        for direction, dt_arr in (("forward", dt_fwd), ("backward", dt_bwd)):
            g_t, dt_g, dtt_g = _build_tt_4d_metric(h_3d, dt_arr, dtt_3d)
            rec_t = harness.eval(
                "OP_11", engine=eng, g=g_t, T=None, dt_g=dt_g, dtt_g=dtt_g,
                dx=dz_ms, boundary=boundary, method="direct",
            )
            out[f"testA_{direction}_{boundary}"] = _inspect_op11_record(rec_t)

    return out


def run_preflight_controls(SCRO: Any, harness: Any, probe_amplitude: float) -> Dict[str, Any]:
    if SCRO.AbstractSCRO.licence_is_expired():
        raise SCRO.LicenseError(SCRO.AbstractSCRO.LICENCE_EXPIRED_MESSAGE)

    dt_step = 1.0 / SAMPLE_RATE_HZ
    dz_s = C_GEOM * dt_step
    dz_ms = dz_s * METRIC_COORD_SCALE
    engines = create_scro_engines(harness, dz_s, dz_ms)

    self_check = engines.fd4.run_self_check(verbose=False)
    if self_check.get("warnings_count", 0) != 0:
        raise RuntimeError(f"SCRO self-check emitted warnings: {self_check}")
    if float(self_check.get("max_trace_error", 1.0)) >= 1e-12:
        raise RuntimeError(f"SCRO self-check trace error too high: {self_check}")

    nan_field = np.zeros((4, 4, 4, 4))
    nan_field[0, 0, 0, 0] = np.nan
    nan_rec = harness.eval("OP_07", engine=engines.fd4, div_T=nan_field)
    if math.isfinite(float(nan_rec.max_abs_residual)):
        raise AssertionError("SCRO silently zeroed a NaN residual during pre-flight check")

    n_win = 64
    k_wave = 2.0 * math.pi / (n_win * dz_s)
    z_1d = np.arange(n_win) * dz_s
    phase = k_wave * z_1d
    h_0 = probe_amplitude * np.sin(phase)
    dt_h = probe_amplitude * k_wave * np.cos(phase)
    dtt_h = -probe_amplitude * (k_wave ** 2) * np.sin(phase)

    pencil = (PENCIL_TRANSVERSE, PENCIL_TRANSVERSE, n_win)
    h_3d = np.broadcast_to(h_0[None, None, :], pencil)
    dt_h_3d = np.broadcast_to(dt_h[None, None, :], pencil)
    dtt_h_3d = np.broadcast_to(dtt_h[None, None, :], pencil)

    d2_fd6 = harness.d2(h_3d, axis=2, engine=engines.fd6, dx=dz_s)
    box_clean = -dtt_h_3d + d2_fd6
    op09_clean = float(
        harness.eval("OP_09", engine=engines.fd6, box_phi=box_clean, dV_phi=np.zeros(pencil)).max_abs_residual
    )
    box_defect = +dtt_h_3d + d2_fd6
    op09_defect = float(
        harness.eval("OP_09", engine=engines.fd6, box_phi=box_defect, dV_phi=np.zeros(pencil)).max_abs_residual
    )
    if op09_defect <= 100.0 * max(op09_clean, 1e-15):
        raise AssertionError(f"OP_09 pre-flight failed: clean={op09_clean}, defect={op09_defect}")

    dt_gam = np.zeros((3, 3) + pencil)
    dt_gam[0, 0] = dt_h_3d
    dt_gam[1, 1] = -dt_h_3d
    K_good = -0.5 * dt_gam
    K_bad = +0.5 * dt_gam
    alpha = np.ones(pencil)
    lie_zero = np.zeros_like(dt_gam)

    op05_clean = float(
        harness.eval("OP_05", engine=engines.fd4, dt_gamma=dt_gam, lie_gamma=lie_zero, alpha=alpha, K=K_good).max_abs_residual
    )
    op05_defect = float(
        harness.eval("OP_05", engine=engines.fd4, dt_gamma=dt_gam, lie_gamma=lie_zero, alpha=alpha, K=K_bad).max_abs_residual
    )
    if op05_clean > 1e-14 or op05_defect <= 1e-6:
        raise AssertionError(f"OP_05 pre-flight failed: clean={op05_clean}, defect={op05_defect}")

    op11_ab = run_op11_analytic_test_ab(harness, probe_amplitude, n_win=64)
    for k in ("testA_forward_one_sided", "testA_backward_one_sided", "testA_forward_periodic", "testA_backward_periodic"):
        if not op11_ab[k]["gates_ok"]:
            raise AssertionError(f"OP_11 pre-flight {k} failed: {op11_ab[k]['failed_gates']}")

    return {
        "licence_expired": False,
        "self_check": self_check,
        "nan_propagation_verified": True,
        "op09_travelling_wave_residual": op09_clean,
        "op09_sign_defect_residual": op09_defect,
        "op05_clean_residual": op05_clean,
        "op05_sign_defect_residual": op05_defect,
        "op11_analytic_ms_test_ab": op11_ab,
    }


# ==================================================================================================
# Stage 4: Window Evaluation & Streaming (DATA==1 Row Groups Only)
# ==================================================================================================

def _fd4_time_derivs(padded_slice: np.ndarray, dt_s: float) -> Tuple[np.ndarray, np.ndarray]:
    f = padded_slice
    d1 = (-f[4:] + 8.0 * f[3:-1] - 8.0 * f[1:-3] + f[:-4]) / (12.0 * dt_s)
    d2 = (-f[4:] + 16.0 * f[3:-1] - 30.0 * f[2:-2] + 16.0 * f[1:-3] - f[:-4]) / (12.0 * dt_s * dt_s)
    return d1, d2


def _fd6_time_deriv1(padded_slice6: np.ndarray, dt_s: float) -> np.ndarray:
    f = padded_slice6
    return (
        45.0 * (f[4:-2] - f[2:-4]) - 9.0 * (f[5:-1] - f[1:-5]) + (f[6:] - f[:-6])
    ) / (60.0 * dt_s)


def derivative_relation_report(dt_h: np.ndarray, dz_h: np.ndarray, c: float) -> Dict[str, float]:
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


def evaluate_strain_window(
    SCRO: Any,
    harness: Any,
    engines: SCROEngines,
    scratch: WindowScratch,
    padded6: np.ndarray,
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
    prev_op05_token: Optional[str],
    timings: Optional[TimingAccumulator] = None,
    use_reusable_scratch: bool = True,
) -> Tuple[Dict[str, Any], Optional[str]]:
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
    h_3d = np.broadcast_to(h_1d[None, None, :], pencil)
    dt_h_fd4_3d = np.broadcast_to(dt_h_fd4[None, None, :], pencil)
    dt_h_fd6_3d = np.broadcast_to(dt_h_fd6[None, None, :], pencil)
    dtt_h_fd4_3d = np.broadcast_to(dtt_h_fd4[None, None, :], pencil)
    if not use_reusable_scratch:
        h_3d = h_3d.copy()
        dt_h_fd4_3d = dt_h_fd4_3d.copy()
        dt_h_fd6_3d = dt_h_fd6_3d.copy()
        dtt_h_fd4_3d = dtt_h_fd4_3d.copy()

    t0 = time.perf_counter()
    d1_fd4 = harness.d1(h_3d, axis=2, engine=engines.fd4, dx=dz_s)
    d2_fd4 = harness.d2(h_3d, axis=2, engine=engines.fd4, dx=dz_s)
    if timings:
        timings.record("op_fd4_d1_d2", time.perf_counter() - t0)

    t0 = time.perf_counter()
    d1_fd6 = harness.d1(h_3d, axis=2, engine=engines.fd6, dx=dz_s)
    d2_fd6 = harness.d2(h_3d, axis=2, engine=engines.fd6, dx=dz_s)
    if timings:
        timings.record("op_fd6_d1_d2", time.perf_counter() - t0)

    t0 = time.perf_counter()
    h_taper_1d = h_1d * scratch.taper_1d
    h_taper_3d = np.broadcast_to(h_taper_1d[None, None, :], pencil)
    if not use_reusable_scratch:
        h_taper_3d = h_taper_3d.copy()
    d1_tap_fd6 = harness.d1(h_taper_3d, axis=2, engine=engines.fd6, dx=dz_s)
    d1_tap_fft = harness.d1(h_taper_3d, axis=2, engine=engines.fft, dx=dz_s)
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
    rec_op09 = harness.eval("OP_09", engine=engines.fd6, box_phi=box_res_3d, dV_phi=scratch.zero_scalar)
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

    rec_op05_same = harness.eval(
        "OP_05", engine=engines.fd4, dt_gamma=dt_gam,
        lie_gamma=scratch.zero_tensor3, alpha=scratch.one_scalar, K=K_same,
    )
    rec_op05_cross = harness.eval(
        "OP_05", engine=engines.fd4, dt_gamma=dt_gam,
        lie_gamma=scratch.zero_tensor3, alpha=scratch.one_scalar, K=K_cross,
    )
    if timings:
        timings.record("op_05_pair", time.perf_counter() - t0)

    op05_token = str(rec_op05_cross.latent_operator_token)
    bures_from_prev: Optional[float] = None
    fidelity_from_prev: Optional[float] = None
    if compare_bures and prev_op05_token is not None:
        t0 = time.perf_counter()
        try:
            cmp_res = engines.fd4.compare_latent_states(prev_op05_token, op05_token)
            bures_from_prev = float(cmp_res["bures_distance"])
            fidelity_from_prev = float(cmp_res["uhlmann_fidelity"])
        except KeyError:
            bures_from_prev = None
            fidelity_from_prev = None
        if timings:
            timings.record("op_latent_bures", time.perf_counter() - t0)

    peak_abs = float(np.max(np.abs(h_1d)))
    rms_abs = float(np.sqrt(np.mean(h_1d * h_1d)))
    underflow_risk_unscaled = peak_abs < 1e-15
    scale_lambda = (probe_amplitude / peak_abs) if peak_abs > 0.0 else 1.0

    op11_payload: Dict[str, Any] = {}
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
        rec_op11_trav = harness.eval(
            "OP_11", engine=engines.fd4_metric, g=g4_t, T=None,
            dt_g=dt_g4, dtt_g=dtt_g4, dx=dz_ms, boundary="one_sided", method="direct",
        )
        g4_s, _, _ = _build_tt_4d_metric(
            scale_lambda * h_3d, None, None,
            g_out=scratch.g4_stat if use_reusable_scratch else None,
        )
        rec_op11_stat = harness.eval(
            "OP_11", engine=engines.fd4_metric, g=g4_s, T=None,
            dt_g=None, dtt_g=None, dx=dz_ms, boundary="one_sided", method="direct",
        )
        if timings:
            timings.record("op_11_pair", time.perf_counter() - t0)

        s2 = METRIC_COORD_SCALE ** 2
        trav_max_ms = float(rec_op11_trav.max_abs_residual)
        stat_max_ms = float(rec_op11_stat.max_abs_residual)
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

    op19_payload: Dict[str, Any] = {}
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

        # Call OP_19 per sector so SCROHarness._note records finite_ok & status cleanly
        for sector_name in ("ADM_31", "Z4"):
            r = harness.op(
                "swi_op_19_unified_system",
                engine=engines.fd4_metric,
                sectors=sector_name,
                gamma_ij=gamma3,
                K_ij=K3,
                scheme="StandardGridSCRO",
                coord_mode="cartesian",
                boundary="one_sided",
                dx=dz_ms,
            )
            op19_payload[r.sector] = {
                "status": r.status,
                "max_abs_residual": float(r.max_abs_residual),
                "residuals": dict(r.residuals),
            }
        if timings:
            timings.record("op_19_pair", time.perf_counter() - t0)

    if timings:
        timings.record("window_total", time.perf_counter() - t_win_start)

    record = {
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
        "op09_wave_residual_max_abs": float(rec_op09.max_abs_residual),
        "op05_same_scheme_residual_max_abs": float(rec_op05_same.max_abs_residual),
        "op05_cross_scheme_residual_max_abs": float(rec_op05_cross.max_abs_residual),
        "op05_latent_bures_from_prev": bures_from_prev,
        "op05_latent_fidelity_from_prev": fidelity_from_prev,
        "op11": op11_payload,
        "op19": op19_payload,
    }
    return record, op05_token


def _probe_nan_propagation(harness: Any, eng: Any, strain_1s: np.ndarray) -> bool:
    sub = np.asarray(strain_1s[:64], dtype=np.float64).copy()
    if sub.size != 64:
        return False
    sub[32] = np.nan
    pencil = np.broadcast_to(sub[None, None, :], (4, 4, 64))
    rec = harness.eval("OP_09", engine=eng, box_phi=pencil, dV_phi=np.zeros((4, 4, 64)))
    return not math.isfinite(float(rec.max_abs_residual))


def _window_offsets(window_samples: int, windows_per_second: int) -> List[int]:
    available = SAMPLE_RATE_HZ - window_samples - 6
    if available < 0:
        raise ValueError(f"window_samples={window_samples} exceeds usable 1s buffer")
    if windows_per_second == 1:
        return [3]
    return (3 + np.linspace(0, available, windows_per_second, dtype=np.int64)).tolist()


def _prioritize_and_interleave_spans(spans: Sequence[SpanDescriptor]) -> List[SpanDescriptor]:
    complete = [s for s in spans if s.is_complete]
    event_spans: List[SpanDescriptor] = []
    other_by_det: Dict[str, List[SpanDescriptor]] = defaultdict(list)

    for s in complete:
        if any(s.gps_start <= t < s.gps_stop for t in O1_KNOWN_EVENTS.values()):
            event_spans.append(s)
        else:
            other_by_det[s.detector].append(s)

    ordered: List[SpanDescriptor] = list(event_spans)
    h1 = other_by_det.get("H1", [])
    l1 = other_by_det.get("L1", [])
    for i in range(max(len(h1), len(l1))):
        if i < len(h1):
            ordered.append(h1[i])
        if i < len(l1):
            ordered.append(l1[i])
    return ordered


def stream_budgeted_corpus(
    SCRO: Any,
    harness: Any,
    engines: SCROEngines,
    scratch: WindowScratch,
    hf_fs: Any,
    spans: Sequence[SpanDescriptor],
    packed_masks: Dict[str, np.ndarray],
    *,
    mask_bytes_used: int,
    max_bytes_budget: Optional[int],
    second_stride: int,
    window_samples: int,
    windows_per_second: int,
    max_row_groups_per_span: int,
    tier2_stride: int,
    bures_stride: int,
    checkpoint_fh: Any,
    probe_amplitude: float,
    include_op11: bool,
    include_op19: bool,
    timings: TimingAccumulator,
) -> Tuple[Dict[str, Any], int]:
    ordered_spans = _prioritize_and_interleave_spans(spans)
    offsets = _window_offsets(window_samples, windows_per_second)

    bytes_used = mask_bytes_used
    nan_probe_done = False
    span_reports: Dict[str, Any] = {}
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
            rg_starts = np.cumsum([0] + rg_rows[:-1]).tolist()
            rg_comp_bytes = [_compressed_rg_bytes(pf, i) for i in range(n_rgs)]

            # Filter to row groups that overlap at least one DATA==1 second
            data_rgs: List[int] = []
            for rg_i in range(n_rgs):
                r0 = rg_starts[rg_i]
                r1 = r0 + rg_rows[rg_i]
                s0 = r0 // SAMPLE_RATE_HZ
                s1 = min(masks_arr.shape[0], (r1 + SAMPLE_RATE_HZ - 1) // SAMPLE_RATE_HZ)
                if s1 > s0 and np.any((masks_arr[s0:s1, 0] & DQ_DATA_BIT) != 0):
                    data_rgs.append(rg_i)

            if not data_rgs:
                continue

            selected_rgs: List[int] = []
            for ev_t in O1_KNOWN_EVENTS.values():
                if span.gps_start <= ev_t < span.gps_stop:
                    target_row = (ev_t - span.gps_start) * SAMPLE_RATE_HZ
                    rg_i = bisect_right(rg_starts, target_row) - 1
                    if 0 <= rg_i < n_rgs and target_row < rg_starts[rg_i] + rg_rows[rg_i]:
                        if rg_i not in selected_rgs:
                            selected_rgs.append(rg_i)

            if len(selected_rgs) < max_row_groups_per_span:
                step = max(1, len(data_rgs) // max_row_groups_per_span)
                for rg_i in data_rgs[::step]:
                    if rg_i not in selected_rgs:
                        selected_rgs.append(rg_i)
                    if len(selected_rgs) >= max_row_groups_per_span:
                        break
            selected_rgs.sort()

            span_stat: Dict[str, Any] = {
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

            prev_op05_token: Optional[str] = None

            for rg_i in selected_rgs:
                rg_bytes = rg_comp_bytes[rg_i]
                if max_bytes_budget is not None and (bytes_used + rg_bytes) > max_bytes_budget:
                    continue

                t_io = time.perf_counter()
                table = pf.read_row_group(rg_i, columns=["Strain"])
                arr = table.column("Strain").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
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
                            harness, engines.fd4, s_slice
                        )
                        nan_probe_done = True

                    gps_sec = span.gps_start + sec_idx
                    is_event_sec = any(abs(gps_sec - ev_t) <= 2 for ev_t in O1_KNOWN_EVENTS.values())
                    if not ((sec_idx % second_stride == 0) or is_event_sec):
                        continue
                    if n_nonfin > 0:
                        continue

                    cat = classify_second(dq_val, inj_val)
                    for off in offsets:
                        padded6 = s_slice[off - 3 : off + window_samples + 3]

                        run_t2 = (
                            (include_op11 or include_op19)
                            and (
                                is_event_sec
                                or cat in ("HAS_HW_INJECTION", "DQ_FAILED")
                                or (tier2_stride > 0 and (global_win_idx % tier2_stride == 0))
                            )
                        )
                        do_bures = bures_stride > 0 and (global_win_idx % bures_stride == 0)

                        rec, prev_op05_token = evaluate_strain_window(
                            SCRO,
                            harness,
                            engines,
                            scratch,
                            padded6,
                            detector=span.detector,
                            span_id=span.span_id,
                            gps_sec=gps_sec,
                            sample_offset=off,
                            dq_val=dq_val,
                            inj_val=inj_val,
                            probe_amplitude=probe_amplitude,
                            run_tier2=run_t2,
                            include_op11=include_op11,
                            include_op19=include_op19,
                            compare_bures=do_bures,
                            prev_op05_token=prev_op05_token,
                            timings=timings,
                        )
                        checkpoint_fh.write(json.dumps(jsonable(rec), allow_nan=False) + "\n")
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


def aggregate_window_checkpoint(checkpoint_path: Path, reservoir_size: int = 8192) -> Dict[str, Any]:
    by_cat: Dict[str, Dict[str, StreamingStat]] = defaultdict(
        lambda: defaultdict(lambda: StreamingStat(reservoir_size=reservoir_size))
    )
    total_windows = 0
    tier2_windows = 0
    underflow_count = 0
    trav_verdicts: Counter[str] = Counter()
    stat_verdicts: Counter[str] = Counter()
    trav_failed_gate_counts: Counter[str] = Counter()
    stat_failed_gate_counts: Counter[str] = Counter()

    if not checkpoint_path.exists():
        return {"total_windows": 0, "by_category": {}}

    with open(checkpoint_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            total_windows += 1
            if row.get("tier2_evaluated"):
                tier2_windows += 1
            cat = row.get("category", "UNKNOWN")
            if row.get("underflow_risk_unscaled_float64"):
                underflow_count += 1

            bucket = by_cat[cat]
            bucket["strain_rms"].add(float(row["strain_rms"]))
            bucket["fd4_vs_fd6_d1_rel"].add(float(row["stencil_dispersion"]["fd4_vs_fd6_d1_rel"]))
            bucket["fd4_vs_fd6_d2_rel"].add(float(row["stencil_dispersion"]["fd4_vs_fd6_d2_rel"]))
            bucket["fd6_vs_fft_tapered_d1_rel"].add(
                float(row["stencil_dispersion"]["fd6_vs_fft_tapered_d1_rel"])
            )
            bucket["op09_wave_residual_max_abs"].add(float(row["op09_wave_residual_max_abs"]))
            bucket["op05_same_scheme_residual_max_abs"].add(
                float(row["op05_same_scheme_residual_max_abs"])
            )
            bucket["op05_cross_scheme_residual_max_abs"].add(
                float(row["op05_cross_scheme_residual_max_abs"])
            )
            if row.get("op05_latent_bures_from_prev") is not None:
                bucket["op05_latent_bures_from_prev"].add(float(row["op05_latent_bures_from_prev"]))

            op11 = row.get("op11") or {}
            if op11:
                if op11.get("travelling_max_abs") is not None:
                    bucket["op11_travelling_max_abs"].add(float(op11["travelling_max_abs"]))
                if op11.get("cancellation_ratio_stat_over_trav") is not None:
                    bucket["op11_cancellation_ratio"].add(
                        float(op11["cancellation_ratio_stat_over_trav"])
                    )
                tv = str(op11.get("travelling_verdict") or "NOT_EVALUATED")
                sv = str(op11.get("static_verdict") or "NOT_EVALUATED")
                trav_verdicts[tv] += 1
                stat_verdicts[sv] += 1
                for gname in op11.get("travelling_failed_gates", {}):
                    trav_failed_gate_counts[gname] += 1
                for gname in op11.get("static_failed_gates", {}):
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


def run_synthetic_dry_run(SCRO: Any, harness: Any, args: argparse.Namespace) -> int:
    print("[dry-run] Running SCRO pre-flight controls (incl. OP_11 Test A/B in lt-ms)...", flush=True)
    preflight = run_preflight_controls(SCRO, harness, args.probe_amplitude)
    print(
        f"[dry-run] Pre-flight PASS: OP_05 clean={preflight['op05_clean_residual']:.2e}, "
        f"defect={preflight['op05_sign_defect_residual']:.2e}"
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    n_win = args.window_samples
    dz_s = C_GEOM / SAMPLE_RATE_HZ
    dz_ms = dz_s * METRIC_COORD_SCALE
    engines = create_scro_engines(harness, dz_s, dz_ms)
    scratch = WindowScratch.create(n_win)
    timings = TimingAccumulator()

    t_arr = np.arange(n_win + 6) / SAMPLE_RATE_HZ
    h_gw = 1e-21 * np.sin(2.0 * math.pi * 150.0 * t_arr)

    rec_gw, tok_a = evaluate_strain_window(
        SCRO, harness, engines, scratch, h_gw,
        detector="H1", span_id="SYNTH-H1", gps_sec=1126259462, sample_offset=3,
        dq_val=DQ_CBC_ALL_MASK, inj_val=INJ_ALL_ABSENT_MASK,
        probe_amplitude=args.probe_amplitude, run_tier2=True,
        include_op11=args.include_op11, include_op19=args.include_op19,
        compare_bures=False, prev_op05_token=None, timings=timings,
        use_reusable_scratch=True,
    )
    rec_gw_fresh, _ = evaluate_strain_window(
        SCRO, harness, create_scro_engines(harness, dz_s, dz_ms), scratch, h_gw,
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

    h_glitch = 1e-18 * rng.standard_normal(n_win + 6)
    rec_gl, _ = evaluate_strain_window(
        SCRO, harness, engines, scratch, h_glitch,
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

    nan_prop_ok = _probe_nan_propagation(harness, engines.fd4, np.zeros(128))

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
            "requirements": harness.requirements_summary(),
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
        print(f"  [OP11] Cancellation ratio      : {op11['cancellation_ratio_stat_over_trav']:.3e}")
        assert op11["travelling_gates_ok"], (
            f"OP_11 travelling-wave verification failed: {op11['travelling_failed_gates']}"
        )

    print(f"\n[dry-run] All assertions passed. Report written to {dry_run_path}")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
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
    args = p.parse_args(argv)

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


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    SCRO = _import_scro(args.repo_root)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes_budget: Optional[int] = int(args.max_gb * (1024 ** 3)) if args.max_gb > 0 else None

    with SCRO.SCROHarness(default_scheme="StandardGridSCRO", dx=1.0 / SAMPLE_RATE_HZ, target_dim=9) as harness:
        if args.dry_run_synthetic:
            return run_synthetic_dry_run(SCRO, harness, args)

        try:
            from huggingface_hub import HfFileSystem  # type: ignore[import-not-found]
            import pyarrow.parquet  # noqa: F401
        except ImportError as exc:
            print(
                f"Missing required dependency ({exc}). Install with:\n"
                f"    pip install huggingface_hub pyarrow numpy",
                file=sys.stderr,
            )
            return 2

        stage_timings: Dict[str, float] = {}
        op_timings = TimingAccumulator()
        t_start = time.perf_counter()

        print("[1/5] Pre-flight SCRO self-check & planted-defect controls...", flush=True)
        t = time.perf_counter()
        preflight = run_preflight_controls(SCRO, harness, args.probe_amplitude)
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
        span_mask_summaries, census_report, packed_masks, mask_bytes, mask_truncated = run_full_mask_census(
            spans, workers=args.workers, max_mask_bytes=mask_cap, verbose=args.verbose_census
        )
        stage_timings["mask_census_s"] = round(time.perf_counter() - t, 4)

        write_json(
            out_dir / "scro_o1_inventory.json",
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "catalog": catalog_summary,
                "census": census_report,
                "spans": [dataclasses.asdict(s) for s in span_mask_summaries],
            },
        )
        print(
            f"      Census complete ({mask_bytes / (1024**2):.1f} MB estimated payload, "
            f"truncated={mask_truncated}): coincident clean H1+L1 seconds = "
            f"{census_report['coincidence']['coincident_clean_seconds']:,}",
            flush=True,
        )

        if args.masks_only:
            harness.ledger.to_json(str(out_dir / "scro_o1_requirements.json"))
            stage_timings["total_wall_s"] = round(time.perf_counter() - t_start, 4)
            write_json(
                out_dir / "scro_o1_summary.json",
                {
                    "mode": "masks_only",
                    "preflight": preflight,
                    "bytes_estimated_payload_total": mask_bytes,
                    "stage_timings_s": stage_timings,
                    "peak_rss_mb": peak_rss_mb(),
                    "inventory_file": str(out_dir / "scro_o1_inventory.json"),
                    "requirements_coverage": harness.requirements_summary(),
                },
            )
            return 0

        budget_label = f"{args.max_gb:.2f} GB" if max_bytes_budget is not None else "unlimited"
        print(f"[4/5] Sampling DATA==1 Strain row groups across O1 ({args.budget_mode} budget: {budget_label})...", flush=True)
        t = time.perf_counter()
        hf_fs = HfFileSystem()  # single-threaded main-loop usage only
        dz_s = C_GEOM / SAMPLE_RATE_HZ
        engines = create_scro_engines(harness, dz_s, dz_s * METRIC_COORD_SCALE)
        scratch = WindowScratch.create(args.window_samples)
        checkpoint_path = out_dir / "scro_o1_windows.jsonl"
        with open(checkpoint_path, "w", encoding="utf-8") as ckpt_fh:
            streamed_spans, total_bytes = stream_budgeted_corpus(
                SCRO,
                harness,
                engines,
                scratch,
                hf_fs,
                spans,
                packed_masks,
                mask_bytes_used=mask_bytes if args.budget_mode == "strict" else 0,
                max_bytes_budget=max_bytes_budget,
                second_stride=args.second_stride,
                window_samples=args.window_samples,
                windows_per_second=args.windows_per_second,
                max_row_groups_per_span=args.max_row_groups_per_span,
                tier2_stride=args.tier2_stride,
                bures_stride=args.bures_stride,
                checkpoint_fh=ckpt_fh,
                probe_amplitude=args.probe_amplitude,
                include_op11=args.include_op11,
                include_op19=args.include_op19,
                timings=op_timings,
            )
        stage_timings["strain_streaming_s"] = round(time.perf_counter() - t, 4)
        total_payload_bytes = total_bytes if args.budget_mode == "strict" else (mask_bytes + total_bytes)

        print("[5/5] Aggregating stratified corpus summary & RequirementLedger...", flush=True)
        t = time.perf_counter()
        window_summary = aggregate_window_checkpoint(checkpoint_path)
        harness.ledger.to_json(str(out_dir / "scro_o1_requirements.json"))
        stage_timings["aggregation_s"] = round(time.perf_counter() - t, 4)

        n_wins = window_summary.get("total_windows", 0)
        throughput = round(n_wins / max(stage_timings["strain_streaming_s"], 1e-9), 2)
        stage_timings["total_wall_s"] = round(time.perf_counter() - t_start, 4)

        write_json(
            out_dir / "scro_o1_summary.json",
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "dataset": DATASET_REPO,
                "budget_mode": args.budget_mode,
                "max_gb_budget": args.max_gb,
                "bytes_accounting_note": (
                    "Estimated from Hub file sizes and Parquet column total_compressed_size metadata "
                    "(not OS/socket-level HTTP transfer bytes)."
                ),
                "bytes_estimated_payload_total": total_payload_bytes,
                "bytes_estimated_payload_masks": mask_bytes,
                "bytes_estimated_payload_strain": total_payload_bytes - mask_bytes,
                "performance": {
                    "stage_timings_s": stage_timings,
                    "windows_per_second": throughput,
                    "peak_rss_mb": peak_rss_mb(),
                    "operator_timings": op_timings.summary(),
                },
                "preflight": preflight,
                "catalog": catalog_summary,
                "census": census_report,
                "streamed_spans": streamed_spans,
                "window_analysis": window_summary,
                "requirements_coverage": harness.requirements_summary(),
                "scientific_scope_notes": [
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
                ],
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