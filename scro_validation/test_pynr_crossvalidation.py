"""PYNR CROSS-VALIDATION -- Independent SCRO verification against pyNR simulations.

This module uses the external ``pynr`` numerical-relativity package (Apache-2.0,
Einstein-Toolkit-structured 3+1 ADM evolution in Python/Numba with Carpet-format HDF5
output) as a genuine independent external solver to cross-validate SCRO.

Unlike the synthetic benchmarks in ``test_einstein_toolkit_crossvalidation.py``, all
field data evaluated here are produced by ``pynr``'s own initial-data thorns, 4th-order
spatial stencils, Method-of-Lines integrators, and Carpet ``IOHDF5`` output, then
ingested into SCRO's canonical :class:`ADMSlice` contract and evaluated independently.

Execution modes
---------------
* **Offline adapter unit tests**: axis-order restoration, Carpet/pyNR HDF5 round-trip
  coordinates, iteration/level/map selection policies, and shift provenance run via
  ``h5py`` even when ``pynr`` is not installed.
* **Default live run**: when ``pynr`` is installed, the suite runs a bounded 3D gauge
  wave (``_LIVE_GAUGE_WAVE_PAR``) in a subprocess inside ``tmp_path`` and validates the
  resulting ADMBase output.
* **Archived output**: set ``SCRO_PYNR_SIMDIR`` to validate a pre-run archive instead.
* **User-supplied parfile**: set ``SCRO_PYNR_PARFILE`` together with
  ``SCRO_PYNR_ALLOW_LIVE=1`` (and optionally ``SCRO_PYNR_LIVE_TIMEOUT_S``) to execute a
  different parameter file.
* When ``pynr`` is absent, the live tests skip cleanly (``NOT_EVALUATED``); the offline
  adapter tests still run.

RUN
    pytest -v -ra scro_validation/test_pynr_crossvalidation.py
"""
from __future__ import annotations

import contextlib
import inspect
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pytest

from scro_harness import (
    SCROHarness,
    evaluate_coupled_adm_evolution_system,
)

from .test_einstein_toolkit_crossvalidation import (
    ADMBASE_TENSOR_NAMES,
    ADMSlice,
    ETIngestError,
    HALO,
    _GAMMA_INDEX,
    _K_INDEX,
    _SHIFT_COMPONENTS,
    _build_carpet_hdf5_index,
    _extract_verified_hdf5_metadata,
    _file_sha256,
    _gate,
    _norm,
    _tensor_mask,
    _use,
    assemble_slice,
    build_external_validation_record,
    evaluate_independent_adm_residuals,
    masked_union_residual,
    reconstruct_et_time_derivatives,
    strip_ghost_zones,
    validate_slice,
)

PYNR_SIMDIR_ENV = "SCRO_PYNR_SIMDIR"
PYNR_PARFILE_ENV = "SCRO_PYNR_PARFILE"
PYNR_SHIFT_ZERO_ENV = "SCRO_PYNR_SHIFT_PHYSICALLY_ZERO"
# Live pyNR runs are bounded subprocesses executed only when explicitly authorised.
PYNR_ALLOW_LIVE_ENV = "SCRO_PYNR_ALLOW_LIVE"
PYNR_LIVE_TIMEOUT_ENV = "SCRO_PYNR_LIVE_TIMEOUT_S"
_DEFAULT_LIVE_TIMEOUT_S = 300.0

_OUT_DIR_RE = re.compile(
    r"^(\s*(?:IO|IOHDF5|IOASCII|CarpetIOHDF5|CarpetIOScalar)::out_dir\s*=\s*).*$",
    re.IGNORECASE | re.MULTILINE,
)

# A bounded 3D gauge wave, adapted from pyNR's ``par/gauge_wave.par``
# (Apache-2.0, Rahul Kashyap).  The upstream file writes only 2D slices; this
# variant enables 3D ADMBase output and keeps the run small enough to certify.
_LIVE_GAUGE_WAVE_PAR = """\
ActiveThorns = "ADMBase Exact ADMEvolve MoL Dissipation ADMConstraints IOHDF5 IOScalar IOBasic"

Cactus::terminate = "time"
Cactus::cctk_final_time = 0.1

CoordBase::xmin = -0.5
CoordBase::xmax =  0.5
CoordBase::ymin = -0.5
CoordBase::ymax =  0.5
CoordBase::zmin = -0.5
CoordBase::zmax =  0.5
CoordBase::dx = 0.05
CoordBase::dy = 0.05
CoordBase::dz = 0.05
CoordBase::periodic_x = yes
CoordBase::periodic_y = yes
CoordBase::periodic_z = yes

Time::dtfac = 0.25
MoL::ODE_Method = "RK4"
Dissipation::epsdis = 0.0

ADMBase::initial_data = "exact"
ADMBase::initial_lapse = "exact"
ADMBase::initial_shift = "exact"
ADMBase::evolution_method = "ADMEvolve"
ADMBase::lapse_evolution_method = "harmonic"
Exact::exact_model = "Minkowski/gauge wave"
Exact::Minkowski_gauge_wave__amplitude = 0.01
Exact::Minkowski_gauge_wave__lambda = 1.0

IO::out_dir = $parfile
IOBasic::outInfo_every = 50
IOBasic::outInfo_vars = "ADMBase::alp ADMConstraints::H"
IOScalar::outScalar_every = 1
IOScalar::outScalar_vars = "ADMBase::alp ADMBase::gxx ADMConstraints::H"
IOHDF5::out_every = 1
IOHDF5::out_vars = "ADMBase::metric ADMBase::curv ADMBase::lapse ADMBase::shift"
IOHDF5::out2D_every = 0
"""


# =====================================================================================
# 1. pyNR discovery, bounded live execution, and multi-file Carpet HDF5 ingestion
# =====================================================================================


def _optional_pynr() -> Any:
    """Import ``pynr`` lazily so offline HDF5/adapter unit tests run without ``pynr``."""
    try:
        import pynr  # type: ignore[import-untyped]

        return pynr
    except Exception:
        return None


def _find_pynr_parfile(filename: str, env_override: Optional[str] = None) -> Optional[Path]:
    """Locate a ``pynr`` parameter file from env override, repo layout, or package data."""
    if env_override:
        override = os.environ.get(env_override)
        if override:
            p = Path(override).expanduser().resolve()
            if p.is_file():
                return p
            raise ETIngestError(f"{env_override}={override!r} does not exist")

    candidates: List[Path] = [Path.cwd() / "par" / filename]
    mod = _optional_pynr()
    if mod is not None:
        pkg_dir = Path(mod.__file__).resolve().parent
        candidates = [
            pkg_dir / "par" / filename,
            pkg_dir.parent / "par" / filename,
        ] + candidates

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _patch_parfile_for_outdir(
    par_text: str,
    out_dir: Path,
) -> str:
    """Redirect output directories in an ET/pyNR ``.par`` file into ``out_dir``."""
    out_str = f'"{out_dir.as_posix()}"'
    if _OUT_DIR_RE.search(par_text):
        return _OUT_DIR_RE.sub(rf"\1{out_str}", par_text)
    return f"{par_text.rstrip()}\nIO::out_dir = {out_str}\n"


def _run_pynr_parfile(
    parfile: Path,
    work_dir: Path,
    *,
    allow_live: bool = False,
    timeout_s: Optional[float] = None,
) -> Path:
    """Execute ``pynr`` on a patched copy of ``parfile`` inside ``work_dir`` with a hard timeout."""
    mod = _optional_pynr()
    if mod is None:
        raise ETIngestError("pynr package is not installed; live execution unavailable")
    if not allow_live and os.environ.get(PYNR_ALLOW_LIVE_ENV) != "1":
        raise ETIngestError(
            f"live pyNR execution blocked: set {PYNR_ALLOW_LIVE_ENV}=1 to authorise"
        )

    if timeout_s is not None:
        eff_timeout = float(timeout_s)
    elif os.environ.get(PYNR_LIVE_TIMEOUT_ENV):
        eff_timeout = float(os.environ[PYNR_LIVE_TIMEOUT_ENV])
    else:
        eff_timeout = _DEFAULT_LIVE_TIMEOUT_S

    out_dir = work_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    patched_par = work_dir / parfile.name
    patched_text = _patch_parfile_for_outdir(
        parfile.read_text(encoding="utf-8"),
        out_dir,
    )
    patched_par.write_text(patched_text, encoding="utf-8")

    sim_cls = getattr(mod, "Simulation", None)
    if sim_cls is not None and hasattr(sim_cls, "from_parfile"):
        runner = (
            "import sys; from pynr import Simulation; "
            "Simulation.from_parfile(sys.argv[1]).run()"
        )
        cmd = [sys.executable, "-c", runner, str(patched_par)]
    else:
        cmd = [sys.executable, "-m", "pynr", "run", str(patched_par)]

    try:
        subprocess.run(
            cmd,
            cwd=str(work_dir),
            check=True,
            timeout=eff_timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise ETIngestError(
            f"pyNR run from {patched_par} exceeded {eff_timeout:g}s; raise "
            f"{PYNR_LIVE_TIMEOUT_ENV} or pre-run the simulation and set {PYNR_SIMDIR_ENV}"
        ) from exc

    if any(out_dir.rglob("*.h5")):
        return out_dir
    if any(work_dir.rglob("*.h5")):
        return work_dir
    raise ETIngestError(
        f"pyNR run from {patched_par} produced no Carpet HDF5 files in {work_dir}"
    )


def discover_pynr_hdf5_iterations(
    simdir: Path | str,
    *,
    refinement_level: Optional[int] = None,
    timelevel: int = 0,
    map_id: Optional[int] = None,
) -> List[int]:
    """Scan all Carpet ``*.h5`` files under ``simdir`` for complete ADMBase iterations."""
    h5py = pytest.importorskip("h5py")
    h5_files = sorted(Path(simdir).rglob("*.h5"))
    if not h5_files:
        raise ETIngestError(f"no Carpet HDF5 files found under {simdir}")

    required = set(ADMBASE_TENSOR_NAMES) | {"alp"}
    grouped: Dict[Tuple[int, int, int], set[str]] = {}

    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as handle:
            for rec in _build_carpet_hdf5_index(handle):
                if rec["iteration"] is None or rec["timelevel"] != timelevel:
                    continue
                if refinement_level is not None and rec["refinement_level"] != refinement_level:
                    continue
                if map_id is not None and rec["map"] != map_id:
                    continue
                key = (int(rec["iteration"]), int(rec["refinement_level"]), int(rec["map"]))
                grouped.setdefault(key, set()).add(rec["variable"])

    return sorted({
        it for (it, _rl, _mp), present in grouped.items() if required.issubset(present)
    })


def _pynr_restore_axis_order(array: np.ndarray, ndim: int = 3) -> np.ndarray:
    """Transpose the trailing ``ndim`` (spatial) axes back to ``origin``/``delta`` order.

    ``pynr.thorns.io.IOHDF5._dataset`` writes ``np.ascontiguousarray(data.T)`` with
    un-reversed ``origin``/``delta`` attributes, so spatial axes run opposite to metadata.
    """
    order = tuple(range(array.ndim - ndim)) + tuple(
        range(array.ndim - 1, array.ndim - ndim - 1, -1)
    )
    return np.ascontiguousarray(np.transpose(array, order))


def read_pynr_hdf5_dir(
    simdir: Path | str,
    *,
    iteration: Optional[int] = None,
    selection: str = "require_unique",
    refinement_level: Optional[int] = None,
    timelevel: int = 0,
    map_id: Optional[int] = None,
    strict_metadata: bool = True,
    strip_ghosts: bool = True,
    shift_physically_zero: bool = False,
) -> ADMSlice:
    """Ingest one complete ADMBase slice from a ``pynr`` directory of Carpet ``*.h5`` files.

    Selection policies when ``iteration is None``:
      * ``"require_unique"`` (default) -- fail if multiple complete iterations exist;
      * ``"earliest"`` / ``"latest"`` -- select explicitly and record in ``provenance``.

    Multi-level or multi-map archives are rejected unless ``refinement_level`` / ``map_id``
    is explicitly specified.
    """
    if selection not in {"require_unique", "earliest", "latest"}:
        raise ETIngestError(
            f"selection must be 'require_unique', 'earliest', or 'latest'; got {selection!r}"
        )

    h5py = pytest.importorskip("h5py")
    root = Path(simdir)
    h5_files = sorted(root.rglob("*.h5"))
    if not h5_files:
        raise ETIngestError(f"pynr_hdf5: no *.h5 files under {simdir}")

    required_vars = set(ADMBASE_TENSOR_NAMES) | {"alp"}
    grouped: Dict[Tuple[Optional[int], int, int, int], Dict[str, Tuple[Path, str]]] = {}

    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as handle:
            for rec in _build_carpet_hdf5_index(handle):
                var = rec["variable"]
                if var not in required_vars and var not in _SHIFT_COMPONENTS:
                    continue
                if iteration is not None and rec["iteration"] != iteration:
                    continue
                if rec["timelevel"] != timelevel:
                    continue
                if refinement_level is not None and rec["refinement_level"] != refinement_level:
                    continue
                if map_id is not None and rec["map"] != map_id:
                    continue
                kt = (
                    rec["iteration"],
                    rec["timelevel"],
                    rec["refinement_level"],
                    rec["map"],
                )
                bucket = grouped.setdefault(kt, {})
                if var in bucket:
                    raise ETIngestError(
                        f"pynr_hdf5: duplicate entry for {var!r} at {kt} "
                        f"({bucket[var]} vs {(h5_path, rec['dataset_path'])})"
                    )
                bucket[var] = (h5_path, rec["dataset_path"])

    complete_keys = [
        kt for kt, bkt in grouped.items() if required_vars.issubset(bkt.keys())
    ]
    if not complete_keys:
        raise ETIngestError(
            f"pynr_hdf5: no complete ADMBase set in {simdir} matching "
            f"(it={iteration}, tl={timelevel}, rl={refinement_level}, m={map_id})"
        )

    available_rls = sorted({kt[2] for kt in complete_keys})
    available_maps = sorted({kt[3] for kt in complete_keys})
    if refinement_level is None and len(available_rls) > 1:
        raise ETIngestError(
            f"pynr_hdf5: multiple complete refinement levels {available_rls} in {simdir}; "
            "specify refinement_level= explicitly"
        )
    if map_id is None and len(available_maps) > 1:
        raise ETIngestError(
            f"pynr_hdf5: multiple complete Carpet maps {available_maps} in {simdir}; "
            "specify map_id= explicitly"
        )

    if iteration is None and selection == "require_unique" and len(complete_keys) > 1:
        available_its = sorted({kt[0] for kt in complete_keys})
        raise ETIngestError(
            f"pynr_hdf5: multiple iterations {available_its} present and "
            "selection='require_unique'; pass iteration= or selection='earliest'/'latest'"
        )

    def _order(kt: Tuple[Optional[int], int, int, int]) -> Tuple[int, int, int, int]:
        return (-1 if kt[0] is None else int(kt[0]), kt[1], kt[2], kt[3])

    selected_key = (
        max(complete_keys, key=_order)
        if selection == "latest"
        else min(complete_keys, key=_order)
    )
    selected_bucket = grouped[selected_key]

    present_shift = [c for c in _SHIFT_COMPONENTS if c in selected_bucket]
    if present_shift and len(present_shift) != 3:
        missing_shift = [c for c in _SHIFT_COMPONENTS if c not in selected_bucket]
        raise ETIngestError(
            f"pynr_hdf5: partial shift vector at {selected_key}; missing {missing_shift}"
        )

    if len(present_shift) == 3:
        shift_status = "shift_exported"
    elif shift_physically_zero:
        shift_status = "shift_physically_zero"
    else:
        shift_status = "shift_assumed_zero"

    selected_vars = list(ADMBASE_TENSOR_NAMES) + ["alp"] + present_shift
    data: Dict[str, np.ndarray] = {}
    resolved_paths: Dict[str, str] = {}
    file_hashes: Dict[str, str] = {}
    pseudo_handle: Dict[str, Any] = {}

    with contextlib.ExitStack() as stack:
        open_handles: Dict[Path, Any] = {}
        for var in selected_vars:
            fpath, ds_path = selected_bucket[var]
            if fpath not in open_handles:
                open_handles[fpath] = stack.enter_context(h5py.File(fpath, "r"))
                file_hashes[str(fpath)] = _file_sha256(str(fpath))
            ds = open_handles[fpath][ds_path]
            unique_key = f"{fpath.name}::{ds_path}"
            resolved_paths[var] = unique_key
            pseudo_handle[unique_key] = ds
            data[var] = _pynr_restore_axis_order(np.asarray(ds[()], dtype=float))

        meta = _extract_verified_hdf5_metadata(
            pseudo_handle, resolved_paths, strict_metadata=strict_metadata
        )

    shift_dict = (
        {c: data[c] for c in present_shift}
        if present_shift
        else (
            {c: np.zeros_like(data["alp"]) for c in _SHIFT_COMPONENTS}
            if shift_physically_zero
            else None
        )
    )

    sl = assemble_slice(
        {c: data[c] for c in _GAMMA_INDEX},
        {c: data[c] for c in _K_INDEX},
        data["alp"],
        shift_dict,
        dx=meta["dx"],
        origin=meta["origin"],
        iteration=selected_key[0],
        time=meta["time"],
        source=f"pynr_hdf5:{simdir}",
        provenance={
            "adapter": "pynr_hdf5",
            "simdir": str(simdir),
            "file_sha256": file_hashes,
            "iteration": selected_key[0],
            "timelevel": selected_key[1],
            "refinement_level": selected_key[2],
            "map": selected_key[3],
            "selection_policy": selection if iteration is None else "explicit_iteration",
            "spacing_inferred": meta["spacing_inferred"],
            "origin_inferred": meta["origin_inferred"],
            "spatial_axis_order_reversed": True,
            "shift_present": len(present_shift) == 3,
            "shift_components": present_shift,
            "shift_status": shift_status,
            "num_ghost_zones": (
                list(meta["nghostzones"]) if meta["nghostzones"] is not None else None
            ),
            "datasets": resolved_paths,
        },
    )
    validate_slice(sl)
    if not strip_ghosts:
        return sl
    if len(set(sl.shape)) != 1:
        sl.provenance["ghost_stripping"] = "skipped: non-cubic grid"
        return sl
    return strip_ghost_zones(sl)


def ingest_pynr_time_series(
    simdir: Path | str,
    *,
    iterations: Optional[Sequence[int]] = None,
    refinement_level: Optional[int] = None,
    strict_metadata: bool = True,
    strip_ghosts: bool = True,
    shift_physically_zero: Optional[bool] = None,
) -> List[ADMSlice]:
    """Ingest a time-ordered, ghost-stripped, lattice-aligned ``pynr`` slice sequence."""
    if shift_physically_zero is None:
        shift_physically_zero = os.environ.get(PYNR_SHIFT_ZERO_ENV) == "1"

    avail = discover_pynr_hdf5_iterations(simdir, refinement_level=refinement_level)
    chosen = list(iterations) if iterations is not None else avail[:5]
    if not chosen:
        raise ETIngestError(f"pynr: no complete iterations available in {simdir}")

    slices = [
        read_pynr_hdf5_dir(
            simdir,
            iteration=it,
            refinement_level=refinement_level,
            strict_metadata=strict_metadata,
            strip_ghosts=strip_ghosts,
            shift_physically_zero=shift_physically_zero,
        )
        for it in chosen
    ]
    slices.sort(
        key=lambda s: (
            math.inf if s.time is None else float(s.time),
            math.inf if s.iteration is None else float(s.iteration),
        )
    )
    shapes = {s.shape for s in slices}
    if len(shapes) != 1:
        raise ETIngestError(f"pynr series mixes shapes {sorted(shapes)}")
    spacings = {tuple(s.dx) for s in slices}
    if len(spacings) != 1:
        raise ETIngestError(f"pynr series mixes spacing {sorted(spacings)}")
    origins = {tuple(s.origin) for s in slices}
    if len(origins) != 1:
        raise ETIngestError(f"pynr series mixes origins {sorted(origins)}")
    return slices


def _extract_pynr_native_diagnostics(
    simdir: Path | str, *, iteration: Optional[int] = None
) -> Dict[str, Any]:
    """Read pyNR's exported constraint statistics from ``*.asc`` with explicit metadata."""
    root = Path(simdir)
    patterns = {
        "hamiltonian": ("*ham*maximum*.asc", "*H*maximum*.asc", "*hamiltonian*.asc"),
        "momentum": ("*mom*maximum*.asc", "*M*maximum*.asc", "*momentum*.asc"),
    }
    details: Dict[str, Dict[str, Any]] = {}
    values: Dict[str, float] = {}

    for key, globs in patterns.items():
        matched_file: Optional[Path] = None
        for pat in globs:
            hits = sorted(root.rglob(pat))
            if hits:
                matched_file = hits[0]
                break
        if matched_file is None:
            details[key] = {
                "available": False,
                "reason": "no matching ASCII diagnostic file",
                "source": None,
            }
            continue

        headers: List[str] = []
        columns: List[str] = []
        selected_val: Optional[float] = None
        selected_it: Optional[int] = None
        for line in matched_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                headers.append(stripped)
                if "1:" in stripped or "data" in stripped.lower():
                    columns = re.findall(r"\d+:([^\s]+)", stripped)
                continue
            cols = stripped.split()
            if len(cols) < 2:
                continue
            try:
                it_val = int(float(cols[0]))
                val = float(cols[-1])
            except ValueError:
                continue
            if iteration is None or it_val == iteration:
                selected_it = it_val
                selected_val = abs(val)
                if iteration is not None:
                    break

        if selected_val is None:
            details[key] = {
                "available": False,
                "reason": f"no matching diagnostic iteration={iteration}",
                "source": str(matched_file),
                "header": headers,
            }
        else:
            values[key] = selected_val
            details[key] = {
                "available": True,
                "source": str(matched_file),
                "header": headers,
                "columns": columns,
                "iteration": selected_it,
                "statistic": (
                    "maximum" if "maximum" in matched_file.name.lower() else "last_column"
                ),
                "parsing_method": "whitespace_last_column",
                "value": selected_val,
            }

    return {"available": bool(values), "values": values, "details": details}


def build_pynr_external_validation_record(
    *,
    simulation_provenance: Mapping[str, Any],
    ingestion_provenance: Mapping[str, Any],
    numerical_config: Mapping[str, Any],
    scro_results: Mapping[str, Any],
    independent_results: Mapping[str, Any],
    convergence_evidence: Optional[Mapping[str, Any]] = None,
    continuum_reference_evidence: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Structured ``PYNR_EXTERNAL_VALIDATION_RECORD`` separating provenance and evidence."""
    return {
        "schema": "PYNR_EXTERNAL_VALIDATION_RECORD",
        "simulation_provenance": dict(simulation_provenance),
        "ingestion_provenance": dict(ingestion_provenance),
        "numerical_configuration": dict(numerical_config),
        "scro_results": dict(scro_results),
        "independent_evaluator_results": dict(independent_results),
        "convergence_evidence": (
            dict(convergence_evidence)
            if convergence_evidence is not None
            else {"status": "NOT_EVALUATED"}
        ),
        "continuum_reference_evidence": (
            dict(continuum_reference_evidence)
            if continuum_reference_evidence is not None
            else {"status": "NOT_EVALUATED"}
        ),
    }


def _compute_temporal_discretisation_budget(
    dt: float,
    dx: float,
    temporal_order: int,
    spatial_order: int = 4,
    *,
    c_t: float = 2.0,
    c_x: float = 2.0,
    roundoff: float = 1e-11,
) -> Dict[str, float]:
    """Calibrated error budget ``eps_total = C_t dt^q + C_x h^p + eps_roundoff``."""
    eps_t = c_t * (abs(dt) ** temporal_order)
    eps_x = c_x * (abs(dx) ** spatial_order)
    return {
        "eps_temporal": eps_t,
        "eps_spatial": eps_x,
        "eps_roundoff": roundoff,
        "eps_total": eps_t + eps_x + roundoff,
    }


# =====================================================================================
# 2. Fixtures -- archived simdir or authorised live pyNR execution in tmp_path
# =====================================================================================


@pytest.fixture(scope="module")
def pynr_gauge_wave_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an archived pyNR simdir, or run the bounded gauge wave live.

    A user-supplied ``.par`` file still needs ``SCRO_PYNR_ALLOW_LIVE=1`` because its
    cost is unknown; the built-in gauge wave is small enough to run unconditionally.
    """
    env_dir = os.environ.get(PYNR_SIMDIR_ENV)
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if not p.is_dir():
            pytest.fail(f"{PYNR_SIMDIR_ENV}={env_dir!r} is not a directory")
        return p

    if _optional_pynr() is None:
        pytest.skip(
            f"pynr is not installed and {PYNR_SIMDIR_ENV} is unset; "
            "EXTERNAL_CODE_VALIDATION against pyNR is NOT_EVALUATED"
        )

    work_dir = tmp_path_factory.mktemp("pynr_gauge_wave")
    parfile = _find_pynr_parfile("gauge_wave.par", PYNR_PARFILE_ENV)
    if parfile is None:
        parfile = work_dir / "gauge_wave.par"
        parfile.write_text(_LIVE_GAUGE_WAVE_PAR, encoding="utf-8")
        return _run_pynr_parfile(parfile, work_dir, allow_live=True)
    if os.environ.get(PYNR_ALLOW_LIVE_ENV) != "1":
        pytest.skip(
            f"gauge_wave.par found but {PYNR_ALLOW_LIVE_ENV}=1 is not set; run pyNR beforehand and "
            f"point {PYNR_SIMDIR_ENV} at the output so the certified run stays within its budget"
        )
    return _run_pynr_parfile(parfile, work_dir)


# =====================================================================================
# 3. Offline adapter unit tests (run even when pyNR is not installed)
# =====================================================================================


class _PynrWriterHost:
    """Stand-in for ``IOHDF5``'s ``self``: its private writer reads ``sim.iteration``/``sim.time``."""

    def __init__(self, iteration: int, time: float) -> None:
        self.sim = SimpleNamespace(iteration=iteration, time=time)


def _pynr_dataset_writer() -> Any:
    """``pynr``'s own Carpet HDF5 writer, when the installed version exposes a compatible one."""
    if _optional_pynr() is None:
        return None
    try:
        from pynr.thorns import io as io_mod  # type: ignore[import-untyped]

        writer = getattr(getattr(io_mod, "IOHDF5", None), "_dataset", None)
        if not callable(writer):
            return None
        params = list(inspect.signature(writer).parameters)
    except Exception:
        return None
    if params[:6] != ["self", "fh", "full", "data", "origin", "delta"]:
        return None
    return writer


def _write_synthetic_pynr_dir(
    root: Path,
    *,
    iterations: Sequence[int] = (0, 10),
    shape: Tuple[int, int, int] = (10, 10, 10),
    dx: Tuple[float, float, float] = (0.1, 0.1, 0.1),
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    include_shift: bool = True,
    refinement_levels: Sequence[int] = (0,),
    field_override: Optional[np.ndarray] = None,
) -> Path:
    """Write a minimal pyNR-layout Carpet HDF5 directory (``data.T`` + metadata)."""
    h5py = pytest.importorskip("h5py")
    root.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = shape
    writer = _pynr_dataset_writer()

    fpath = root / "admbase.h5"
    var_list = list(ADMBASE_TENSOR_NAMES) + ["alp"] + (list(_SHIFT_COMPONENTS) if include_shift else [])
    with h5py.File(fpath, "w") as h5:
        for idx, it in enumerate(iterations):
            t_val = float(idx) * 0.05
            for rl in refinement_levels:
                for var in var_list:
                    if var == "gxx" and field_override is not None:
                        arr = field_override
                    elif var in ("gxx", "gyy", "gzz", "alp"):
                        arr = np.ones((nx, ny, nz), dtype=float)
                    else:
                        arr = np.zeros((nx, ny, nz), dtype=float)
                    ds_name = f"ADMBase::{var} it={it} tl=0 rl={rl} m=0"
                    if callable(writer) and rl == 0:
                        writer(
                            _PynrWriterHost(it, t_val),
                            h5,
                            ds_name,
                            arr,
                            origin,
                            dx,
                            np.zeros(3, dtype=np.int32),
                        )
                    else:
                        ds = h5.create_dataset(ds_name, data=np.ascontiguousarray(arr.T))
                        ds.attrs["origin"] = np.asarray(origin, dtype=float)
                        ds.attrs["delta"] = np.asarray(dx, dtype=float)
                        ds.attrs["time"] = t_val
    return root


class TestPyNROfflineAdapterUnit:
    """Adapter contract tests runnable with ``h5py`` alone (no live ``pynr`` required)."""

    def test_pynr_axis_order_inverts_the_writer_transpose(self) -> None:
        wave = np.sin(2.0 * np.pi * np.linspace(0.0, 1.0, 8, endpoint=False))

        first_axis = np.zeros((8, 5, 3))
        first_axis[:, 0, 0] = wave
        restored = _pynr_restore_axis_order(first_axis)
        assert restored.shape == (3, 5, 8)
        assert np.array_equal(restored[0, 0, :], wave)
        assert not np.any(restored[:, 0, 0])

        middle_axis = np.zeros((5, 8, 3))
        middle_axis[0, :, 0] = wave
        restored_mid = _pynr_restore_axis_order(middle_axis)
        assert restored_mid.shape == (3, 8, 5)
        assert np.array_equal(restored_mid[0, :, 0], wave)

        nx, ny, nz = 4, 6, 8
        X, Y, Z = np.meshgrid(
            np.arange(nx, dtype=float),
            np.arange(ny, dtype=float),
            np.arange(nz, dtype=float),
            indexing="ij",
        )
        field = X + 10.0 * Y + 100.0 * Z
        assert np.array_equal(_pynr_restore_axis_order(np.ascontiguousarray(field.T)), field)

        vector = np.stack([field, 2.0 * field, 3.0 * field])
        assert np.array_equal(_pynr_restore_axis_order(vector), vector.transpose(0, 3, 2, 1))

    def test_pynr_writer_roundtrip_restores_physical_coordinates(self, tmp_path: Path) -> None:
        nx, ny, nz = 10, 12, 14
        dx = (0.1, 0.2, 0.3)
        origin = (-0.5, 0.0, 1.0)
        xs = origin[0] + np.arange(nx, dtype=float) * dx[0]
        ys = origin[1] + np.arange(ny, dtype=float) * dx[1]
        zs = origin[2] + np.arange(nz, dtype=float) * dx[2]
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        target = 1.0 + np.abs(X + 10.0 * Y + 100.0 * Z)

        simdir = _write_synthetic_pynr_dir(
            tmp_path / "roundtrip",
            iterations=(0,),
            shape=(nx, ny, nz),
            dx=dx,
            origin=origin,
            field_override=target,
        )
        sl = read_pynr_hdf5_dir(simdir, iteration=0, strip_ghosts=True)
        Xr, Yr, Zr = sl.meshgrid()
        expected = 1.0 + np.abs(Xr + 10.0 * Yr + 100.0 * Zr)
        assert sl.shape == (nx, ny, nz)
        assert np.allclose(sl.gamma[0, 0], expected, rtol=1e-12, atol=1e-12)
        assert sl.provenance["ghost_stripping"] == "skipped: non-cubic grid"

    def test_selection_policy_level_disambiguation_and_shift_provenance(
        self, tmp_path: Path
    ) -> None:
        simdir_multi_it = _write_synthetic_pynr_dir(
            tmp_path / "multi_it", iterations=(0, 10, 20), include_shift=False
        )
        with pytest.raises(ETIngestError, match="multiple iterations"):
            read_pynr_hdf5_dir(simdir_multi_it)
        with pytest.raises(ETIngestError, match="selection must be"):
            read_pynr_hdf5_dir(simdir_multi_it, selection="first")

        earliest = read_pynr_hdf5_dir(simdir_multi_it, selection="earliest")
        latest = read_pynr_hdf5_dir(simdir_multi_it, selection="latest")
        assert earliest.iteration == 0
        assert latest.iteration == 20
        assert earliest.provenance["shift_status"] == "shift_assumed_zero"
        assert earliest.beta is None

        sl_zero = read_pynr_hdf5_dir(
            simdir_multi_it, selection="earliest", shift_physically_zero=True
        )
        assert sl_zero.provenance["shift_status"] == "shift_physically_zero"
        assert sl_zero.beta is not None and not np.any(sl_zero.beta)

        simdir_multi_rl = _write_synthetic_pynr_dir(
            tmp_path / "multi_rl", iterations=(0,), refinement_levels=(0, 1)
        )
        with pytest.raises(ETIngestError, match="refinement levels"):
            read_pynr_hdf5_dir(simdir_multi_rl, iteration=0)
        sl_rl1 = read_pynr_hdf5_dir(simdir_multi_rl, iteration=0, refinement_level=1)
        assert sl_rl1.provenance["refinement_level"] == 1
        assert sl_rl1.provenance["shift_status"] == "shift_exported"

    def test_native_diagnostics_reports_explicit_availability(self, tmp_path: Path) -> None:
        empty_diag = _extract_pynr_native_diagnostics(tmp_path)
        assert empty_diag["available"] is False
        assert empty_diag["details"]["hamiltonian"]["available"] is False

        asc_path = tmp_path / "ham.maximum.asc"
        asc_path.write_text("# 1:iteration 2:time 3:max\n0 0.0 1.25e-5\n10 0.1 2.5e-5\n", encoding="utf-8")
        found = _extract_pynr_native_diagnostics(tmp_path, iteration=10)
        assert found["available"] is True
        assert found["values"]["hamiltonian"] == pytest.approx(2.5e-5)
        assert found["details"]["hamiltonian"]["statistic"] == "maximum"


# =====================================================================================
# 4. External pyNR validation suites (skip cleanly when pyNR & archives absent)
# =====================================================================================


class TestPyNRCarpetIngestion:
    """Verify live/archived pyNR ingestion, metadata consistency, and kuibit parity."""

    def test_pynr_output_passes_strict_ingest_contract(
        self, pynr_gauge_wave_dir: Path
    ) -> None:
        slices = ingest_pynr_time_series(pynr_gauge_wave_dir)
        assert len(slices) >= 1
        for sl in slices:
            validate_slice(sl)
            assert sl.source.startswith("pynr_hdf5:")
            assert sl.provenance["adapter"] == "pynr_hdf5"
            assert sl.provenance["spacing_inferred"] is False
            assert sl.provenance["origin_inferred"] is False
            assert sl.provenance["spatial_axis_order_reversed"] is True
            assert len(sl.provenance["file_sha256"]) >= 1

    def test_ingest_refuses_to_guess_which_iteration_to_validate(
        self, pynr_gauge_wave_dir: Path
    ) -> None:
        iterations = discover_pynr_hdf5_iterations(pynr_gauge_wave_dir)
        if len(iterations) < 2:
            pytest.skip("archived pyNR output carries fewer than two iterations")

        with pytest.raises(ETIngestError, match="multiple iterations"):
            read_pynr_hdf5_dir(pynr_gauge_wave_dir)

        earliest = read_pynr_hdf5_dir(pynr_gauge_wave_dir, selection="earliest")
        latest = read_pynr_hdf5_dir(pynr_gauge_wave_dir, selection="latest")
        assert earliest.iteration == iterations[0]
        assert latest.iteration == iterations[-1]
        assert latest.time >= earliest.time


class TestPyNRGaugeWaveCrossValidation:
    """Quantitative cross-code validation of SCRO against pyNR's evolved gauge wave."""

    def test_pynr_constraints_and_curvature_match_scro_and_layer3(
        self, harness: SCROHarness, pynr_gauge_wave_dir: Path
    ) -> None:
        slices = ingest_pynr_time_series(pynr_gauge_wave_dir)
        sl = slices[0]
        if not sl.isotropic_spacing:
            pytest.skip(f"anisotropic pyNR grid dx={sl.dx} unsupported by scalar-dx engine")

        native_diag = _extract_pynr_native_diagnostics(
            pynr_gauge_wave_dir, iteration=sl.iteration
        )
        report = build_external_validation_record(
            harness,
            slices,
            et_native_constraints=native_diag["values"] or None,
            constraint_abs_tol=5e-2,
            agreement_rel_tol=1e-1,
            evolution_abs_tol=5e-2,
        )
        if report["validation_category"] == "NOT_EVALUATED":
            pytest.skip(report["reason"])

        record = build_pynr_external_validation_record(
            simulation_provenance={
                "simdir": str(pynr_gauge_wave_dir),
                "native_diagnostics": native_diag,
            },
            ingestion_provenance=sl.provenance,
            numerical_config={
                "shape": list(sl.shape),
                "dx": list(sl.dx),
                "iteration": sl.iteration,
                "time": sl.time,
            },
            scro_results=report["scro_residuals"],
            independent_results=report["independent_residuals"],
            continuum_reference_evidence=report["cross_code_agreement"],
        )

        scro_h = float(report["scro_residuals"]["hamiltonian"])
        scro_m = float(report["scro_residuals"]["momentum"])
        indep_h = float(report["independent_residuals"]["hamiltonian"]["max"])
        indep_m = float(report["independent_residuals"]["momentum"]["max"])

        gate = _gate(
            "PASS" if report["checks"]["constraints_ok"] and report["checks"]["cross_code_ok"] else "FAIL",
            "pyNR gauge-wave slice cross-validated across SCRO, Layer-3 FD4, and pyNR diagnostics",
            {
                "scro_hamiltonian": scro_h,
                "scro_momentum": scro_m,
                "layer3_hamiltonian": indep_h,
                "layer3_momentum": indep_m,
                "ricci_rel_diff": report["cross_code_agreement"]["ricci_rel_diff"],
                "ricci_scalar_rel_diff": report["cross_code_agreement"]["ricci_scalar_rel_diff"],
            },
            report["thresholds"],
            record,
            category="EXTERNAL_CODE_VALIDATION",
        )
        assert gate["status"] == "PASS", f"pyNR constraint/curvature cross-validation failed: {report}"

    def test_pynr_evolved_time_series_validates_op05_op06_op14(
        self, harness: SCROHarness, pynr_gauge_wave_dir: Path
    ) -> None:
        slices = ingest_pynr_time_series(pynr_gauge_wave_dir)
        if len(slices) < 2:
            pytest.skip(
                "pyNR run exported fewer than 2 time slices; temporal evolution validation "
                "is NOT_EVALUATED"
            )
        if not slices[0].isotropic_spacing:
            pytest.skip("anisotropic pyNR grid unsupported by scalar-dx OP_14 engine")

        base, dt_gamma, dt_K, tmeta = reconstruct_et_time_derivatives(slices)
        if base.provenance.get("shift_status") not in {
            "shift_exported",
            "shift_physically_zero",
        }:
            pytest.skip(
                "pyNR output omitted shift components and zero-shift gauge was not confirmed "
                f"({PYNR_SHIFT_ZERO_ENV}=1); temporal evolution is NOT_EVALUATED"
            )

        indep_ev = evaluate_independent_adm_residuals(base, dt_gamma=dt_gamma, dt_K=dt_K)
        mask = base.confined(HALO)
        mask_ten = _tensor_mask(2, mask)

        kin_masked = np.where(mask[None, None, ...], indep_ev["kinematic"], 0.0)
        ext_masked = np.where(mask[None, None, ...], indep_ev["extrinsic"], 0.0)
        engine = _use(harness, base)
        op14 = evaluate_coupled_adm_evolution_system(engine, kin_masked, ext_masked)

        kin_max = _norm(indep_ev["kinematic"], mask_ten)["max"]
        ext_max = _norm(indep_ev["extrinsic"], mask_ten)["max"]
        op14_masked_union = masked_union_residual(
            indep_ev["extrinsic"], indep_ev["kinematic"], mask
        )
        op14_max = float(op14.max_abs_residual)

        t_order = int(tmeta.get("temporal_order", 2 if len(slices) >= 3 else 1))
        budget = _compute_temporal_discretisation_budget(
            float(tmeta["dt"]), base.scalar_dx, t_order
        )
        tol = budget["eps_total"]

        op05_ok = kin_max <= tol
        op06_ok = ext_max <= tol
        op14_ok = (op14_max <= tol) and (op14_masked_union <= tol)

        gate = _gate(
            "PASS" if (op05_ok and op06_ok and op14_ok) else "FAIL",
            "pyNR evolved ADMBase time series validated separately for OP_05, OP_06, and OP_14",
            {
                "independent_op05_kinematic_max": kin_max,
                "independent_op06_extrinsic_max": ext_max,
                "coupled_op14_max": op14_max,
                "coupled_op14_masked_union": op14_masked_union,
                "dt": tmeta["dt"],
            },
            budget,
            {
                "temporal": {
                    **tmeta,
                    "iterations": [sl.iteration for sl in slices],
                    "dt_values": np.diff(np.asarray(tmeta["times"], dtype=float)).tolist(),
                },
                "checks": {"op05_ok": op05_ok, "op06_ok": op06_ok, "op14_ok": op14_ok},
                "slice": base.provenance,
            },
            category="EXTERNAL_CODE_VALIDATION",
        )
        assert gate["status"] == "PASS", f"pyNR temporal evolution gate failed: {gate}"
