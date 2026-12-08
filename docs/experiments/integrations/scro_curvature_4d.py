#!/usr/bin/env python3
"""
scro_curvature_4d.py -- 4D Curvature-Derivation Entry Point for SCRO (v2.0)
===========================================================================

Rewritten against the tightened discrete differential-geometry specification:
  Layer 1 -- Differential geometry inputs:
             (g, g^{-1}, g_{|a}, g_{|ab}, spacings, boundary mode) with
             explicit metric symmetry and axis-length validation.
  Layer 2 -- Curvature construction:
             Christoffel symbols (1st/2nd kind), discrete Christoffel
             derivatives (Method A direct D_a Gamma vs. Method B chain-rule),
             Riemann tensor, Ricci tensor, Ricci scalar, and Einstein tensor.
  Layer 3 -- Physical residual operators & consistency diagnostics:
             OP_01 (G - 8*pi*T), OP_02 (R_ab - 8*pi*(T_ab - 0.5*g_ab*T)),
             exact 4D OP_01/OP_02 trace-reversal equivalence, and discrete
             commutation / product-rule consistency diagnostics.

Public API (preserved for register_with_scro & scro_validation suites):
  curvature_4d, christoffel_4d, riemann_4d, ricci_tensor_4d, einstein_tensor,
  einstein_from_metric, evaluate_einstein_from_metric,
  evaluate_trace_reversed_from_metric, register_with_scro,
  assemble_geometry_inputs, build_curvature_from_inputs,
  compute_consistency_diagnostics, op01_op02_trace_consistency.

Usage:
  python3 scro_curvature_4d.py                    # Strict mode (requires scro_harness)
  python3 scro_curvature_4d.py --allow-fallback   # Standalone fallback mode
"""
from __future__ import annotations

import argparse
import importlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

PI8 = 8.0 * math.pi


# =============================================================================
# 1. Layer 1 -- Discrete Differential Operators & Geometry Inputs
# =============================================================================


def _fd4_one_sided_1d(f: np.ndarray, axis: int, dx: float) -> np.ndarray:
    """4th-order centered interior derivative with 4th-order one-sided boundaries.

    Requires n_a >= 5 along ``axis`` (validated per axis).
    """
    n = f.shape[axis]
    if n < 5:
        raise ValueError(
            f"4th-order non-periodic stencil requires n >= 5 along axis {axis}, got {n}"
        )

    arr = np.moveaxis(np.asarray(f, dtype=np.float64), axis, 0)
    out = np.empty_like(arr)
    inv_12h = 1.0 / (12.0 * dx)

    # Interior (4th-order centered)
    out[2:-2] = (-arr[4:] + 8.0 * arr[3:-1] - 8.0 * arr[1:-3] + arr[:-4]) * inv_12h

    # Left boundary (4th-order forward stencils)
    out[0] = (
        -25.0 * arr[0] + 48.0 * arr[1] - 36.0 * arr[2] + 16.0 * arr[3] - 3.0 * arr[4]
    ) * inv_12h
    out[1] = (
        -3.0 * arr[0] - 10.0 * arr[1] + 18.0 * arr[2] - 6.0 * arr[3] + arr[4]
    ) * inv_12h

    # Right boundary (4th-order backward stencils)
    out[-2] = (
        3.0 * arr[-1] + 10.0 * arr[-2] - 18.0 * arr[-3] + 6.0 * arr[-4] - arr[-5]
    ) * inv_12h
    out[-1] = (
        25.0 * arr[-1] - 48.0 * arr[-2] + 36.0 * arr[-3] - 16.0 * arr[-4] + 3.0 * arr[-5]
    ) * inv_12h

    return np.moveaxis(out, 0, axis)


def _differentiate_component(
    engine: Any,
    comp: np.ndarray,
    axis: int,
    dx: float,
    boundary: str = "periodic",
) -> np.ndarray:
    """Unified directional discrete derivative operator D_a."""
    if boundary == "periodic":
        return np.asarray(
            engine.compute_spatial_derivative(comp, axis=axis, dx=dx), dtype=np.float64
        )
    if boundary == "one_sided":
        return _fd4_one_sided_1d(comp, axis=axis, dx=dx)
    raise ValueError(
        f"Unknown boundary mode {boundary!r}; expected 'periodic' or 'one_sided'"
    )


def _resolve_spacings(
    g: np.ndarray,
    engine: Any,
    dx: Optional[Union[float, Sequence[float]]],
    spacings: Optional[Sequence[float]],
) -> Tuple[float, ...]:
    """Resolves and validates grid spacings across 3D spatial or 4D spacetime grids."""
    n_dims = g.ndim - 2
    if spacings is not None:
        if len(spacings) != n_dims:
            raise ValueError(f"Expected {n_dims} spacings, got {len(spacings)}")
        resolved = tuple(float(s) for s in spacings)
    elif dx is not None:
        if isinstance(dx, (int, float, np.floating)):
            resolved = (float(dx),) * n_dims
        elif len(dx) == n_dims:
            resolved = tuple(float(s) for s in dx)
        else:
            raise ValueError(f"Expected {n_dims} spacings in dx, got {len(dx)}")
    else:
        h = float(engine.get_grid_spacing())
        resolved = (h,) * n_dims

    for ax, h_val in enumerate(resolved):
        if not math.isfinite(h_val) or h_val <= 0.0:
            raise ValueError(f"Grid spacing along grid axis {ax} must be finite and > 0, got {h_val}")
    return resolved


def _validate_metric_and_grid(
    g: np.ndarray,
    boundary: str,
    check_symmetry: bool = True,
    sym_rtol: float = 1e-10,
    sym_atol: float = 1e-12,
) -> Tuple[np.ndarray, float]:
    """Validates metric shape, finiteness, axis lengths, and covariant symmetry."""
    g_arr = np.asarray(g, dtype=np.float64)
    if g_arr.ndim not in (5, 6) or g_arr.shape[:2] != (4, 4):
        raise ValueError(
            "Expected 3D spatial grid (4,4,nx,ny,nz) or 4D spacetime grid "
            f"(4,4,nt,nx,ny,nz); got {g_arr.shape}"
        )
    if not np.all(np.isfinite(g_arr)):
        raise ValueError("Metric g contains non-finite (NaN or Inf) entries")

    if boundary == "one_sided":
        for ax, n_pts in enumerate(g_arr.shape[2:]):
            if n_pts < 5:
                raise ValueError(
                    f"boundary='one_sided' requires >= 5 points on grid axis {ax}, got {n_pts}"
                )

    g_sym_err = float(np.max(np.abs(g_arr - np.swapaxes(g_arr, 0, 1))))
    if check_symmetry:
        scale = max(1.0, float(np.max(np.abs(g_arr))))
        if g_sym_err > sym_atol + sym_rtol * scale:
            raise ValueError(
                f"Covariant metric g is not symmetric: ||g - g^T||_inf = {g_sym_err:.3e}"
            )
    return g_arr, g_sym_err


def _invert_metric_field(
    g: np.ndarray, chunk: int = 4096
) -> Tuple[np.ndarray, float, float]:
    """Computes pointwise inverse g^{alpha beta} with two inverse-quality metrics.

    Returns ``(ginv, inv_res, inv_eta)`` where

    * ``inv_res = ||g^{-1} g - I||_inf`` is the raw residual.  On a metric with
      condition number ``kappa`` this is inflated to ``~eps * kappa`` by float64
      cancellation and therefore cannot be used as a standalone gate.
    * ``inv_eta = max_{ab} |(g^{-1} g - I)_{ab}| / ((|g^{-1}||g|)_{ab} + 1)`` is the
      Higham/LAPACK *componentwise backward error*, which is scaled by the size of the
      terms that actually cancel and so stays at rounding level for any ``kappa``.
    """
    sp_shape = g.shape[2:]
    n_pts = int(np.prod(sp_shape))
    g2 = np.moveaxis(g, (0, 1), (-2, -1)).reshape(n_pts, 4, 4)
    gin2 = np.empty((n_pts, 4, 4), dtype=np.float64)
    eye4 = np.eye(4, dtype=np.float64)
    inv_err = 0.0
    inv_eta = 0.0

    for s in range(0, n_pts, chunk):
        sl = slice(s, s + chunk)
        try:
            gi = np.linalg.inv(g2[sl])
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Singular 4D metric encountered in slice {sl}: {exc}") from exc
        if not np.all(np.isfinite(gi)):
            raise ValueError("Non-finite inverse metric produced by inversion")
        gin2[sl] = gi
        gs = g2[sl]
        prod = np.einsum("nab,nbc->nac", gi, gs)
        diff = np.abs(prod - eye4)
        abs_prod = np.einsum("nab,nbc->nac", np.abs(gi), np.abs(gs))
        inv_err = max(inv_err, float(np.max(diff)))
        inv_eta = max(inv_eta, float(np.max(diff / (abs_prod + 1.0))))

    ginv = np.moveaxis(gin2.reshape(sp_shape + (4, 4)), (-2, -1), (0, 1))
    return ginv, inv_err, inv_eta


@dataclass(frozen=True)
class GeometryInputs:
    """Layer 1 bundle: metric, inverse, discrete metric derivatives, and grid metadata."""

    g: np.ndarray
    ginv: np.ndarray
    dg: np.ndarray
    ddg: Optional[np.ndarray]
    spacings: Tuple[float, ...]
    boundary: str
    n_grid_dims: int
    metric_symmetry_err: float
    inverse_residual: float
    inverse_backward_err: float


def _differentiate_symmetric_tensor_4d(
    engine: Any,
    t: np.ndarray,
    axis: int,
    dx: float,
    boundary: str,
) -> np.ndarray:
    """Applies D_axis to each component of a symmetric (4, 4, *grid) tensor."""
    out = np.empty_like(t, dtype=np.float64)
    for a in range(4):
        for b in range(a, 4):
            d_comp = _differentiate_component(engine, t[a, b], axis=axis, dx=dx, boundary=boundary)
            out[a, b] = d_comp
            out[b, a] = d_comp
    return out


def _compute_4d_metric_derivatives(
    engine: Any,
    g: np.ndarray,
    dx: Optional[Union[float, Sequence[float]]] = None,
    dt_g: Optional[np.ndarray] = None,
    dtt_g: Optional[np.ndarray] = None,
    spacings: Optional[Sequence[float]] = None,
    boundary: str = "periodic",
    need_second: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Constructs g_{|a} (4,4,4,*sp) and optionally g_{|ab} (4,4,4,4,*sp)."""
    g = np.asarray(g, dtype=np.float64)
    sp_shape = g.shape[2:]
    n_grid_dims = len(sp_shape)
    h_tuple = _resolve_spacings(g, engine, dx, spacings)

    dg = np.zeros((4, 4, 4) + sp_shape, dtype=np.float64)
    ddg = np.zeros((4, 4, 4, 4) + sp_shape, dtype=np.float64) if need_second else None

    if n_grid_dims == 4:
        for e in range(4):
            dg[e] = _differentiate_symmetric_tensor_4d(
                engine, g, axis=e, dx=h_tuple[e], boundary=boundary
            )
        if ddg is not None:
            for e in range(4):
                for f in range(e, 4):
                    d2 = _differentiate_symmetric_tensor_4d(
                        engine, dg[f], axis=e, dx=h_tuple[e], boundary=boundary
                    )
                    ddg[e, f] = d2
                    ddg[f, e] = d2
        return dg, ddg

    # 3D spatial grid + supplied temporal derivatives
    dt_arr = np.zeros_like(g) if dt_g is None else np.asarray(dt_g, dtype=np.float64)
    dtt_arr = np.zeros_like(g) if dtt_g is None else np.asarray(dtt_g, dtype=np.float64)
    if dt_arr.shape != g.shape or dtt_arr.shape != g.shape:
        raise ValueError("dt_g and dtt_g must match g.shape")

    dg[0] = dt_arr
    for i in range(3):
        dg[i + 1] = _differentiate_symmetric_tensor_4d(
            engine, g, axis=i, dx=h_tuple[i], boundary=boundary
        )

    if ddg is not None:
        ddg[0, 0] = dtt_arr
        for i in range(3):
            d_ti = _differentiate_symmetric_tensor_4d(
                engine, dt_arr, axis=i, dx=h_tuple[i], boundary=boundary
            )
            ddg[0, i + 1] = d_ti
            ddg[i + 1, 0] = d_ti
        for i in range(3):
            for j in range(i, 3):
                d_ij = _differentiate_symmetric_tensor_4d(
                    engine, dg[j + 1], axis=i, dx=h_tuple[i], boundary=boundary
                )
                ddg[i + 1, j + 1] = d_ij
                ddg[j + 1, i + 1] = d_ij

    return dg, ddg


def assemble_geometry_inputs(
    engine: Any,
    g: np.ndarray,
    dx: Optional[Union[float, Sequence[float]]] = None,
    dt_g: Optional[np.ndarray] = None,
    dtt_g: Optional[np.ndarray] = None,
    spacings: Optional[Sequence[float]] = None,
    boundary: str = "periodic",
    need_second: bool = True,
    check_symmetry: bool = True,
) -> GeometryInputs:
    """Layer 1 entry point: validates g, inverts pointwise, and assembles g_{|a}, g_{|ab}."""
    g_arr, g_sym_err = _validate_metric_and_grid(
        g, boundary=boundary, check_symmetry=check_symmetry
    )
    h_tuple = _resolve_spacings(g_arr, engine, dx, spacings)
    ginv, inv_err, inv_eta = _invert_metric_field(g_arr)
    dg, ddg = _compute_4d_metric_derivatives(
        engine,
        g_arr,
        dx=h_tuple,
        dt_g=dt_g,
        dtt_g=dtt_g,
        boundary=boundary,
        need_second=need_second,
    )
    return GeometryInputs(
        g=g_arr,
        ginv=ginv,
        dg=dg,
        ddg=ddg,
        spacings=h_tuple,
        boundary=boundary,
        n_grid_dims=g_arr.ndim - 2,
        metric_symmetry_err=g_sym_err,
        inverse_residual=inv_err,
        inverse_backward_err=inv_eta,
    )


# =============================================================================
# 2. Layer 2 -- Curvature Construction (Christoffel, Riemann, Ricci, Einstein)
# =============================================================================


def _compute_christoffel_fields(
    ginv: np.ndarray,
    dg: np.ndarray,
    chunk: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Computes Gamma_{dbc} and Gamma^a_{bc} = g^{ad} Gamma_{dbc} + symmetry error."""
    sp_shape = ginv.shape[2:]
    n_pts = int(np.prod(sp_shape))

    gi_flat = np.moveaxis(ginv, (0, 1), (-2, -1)).reshape(n_pts, 4, 4)
    d1_flat = np.moveaxis(dg, (0, 1, 2), (-3, -2, -1)).reshape(n_pts, 4, 4, 4)

    gl_out = np.empty((n_pts, 4, 4, 4), dtype=np.float64)
    gam_out = np.empty((n_pts, 4, 4, 4), dtype=np.float64)

    for s in range(0, n_pts, chunk):
        sl = slice(s, s + chunk)
        d1 = d1_flat[sl]
        gl = 0.5 * (np.einsum("nbdc->ndbc", d1) + np.einsum("ncdb->ndbc", d1) - d1)
        gam = np.einsum("nad,ndbc->nabc", gi_flat[sl], gl)
        gl_out[sl] = gl
        gam_out[sl] = gam

    gam_sym_err = float(np.max(np.abs(gam_out - np.swapaxes(gam_out, 2, 3))))
    gamma_first = np.moveaxis(gl_out.reshape(sp_shape + (4, 4, 4)), (-3, -2, -1), (0, 1, 2))
    gamma_second = np.moveaxis(gam_out.reshape(sp_shape + (4, 4, 4)), (-3, -2, -1), (0, 1, 2))
    return gamma_first, gamma_second, gam_sym_err


def _differentiate_christoffel_direct(
    engine: Any,
    gam: np.ndarray,
    spacings: Tuple[float, ...],
    boundary: str,
    n_grid_dims: int,
    dgam_t_slice: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Method A: direct discrete differentiation Gamma^alpha_{beta gamma | a} = D_a Gamma."""
    sp_shape = gam.shape[3:]
    dgam = np.zeros((4, 4, 4, 4) + sp_shape, dtype=np.float64)

    if n_grid_dims == 4:
        for e in range(4):
            for a in range(4):
                for b in range(4):
                    for c in range(b, 4):
                        d_comp = _differentiate_component(
                            engine, gam[a, b, c], axis=e, dx=spacings[e], boundary=boundary
                        )
                        dgam[e, a, b, c] = d_comp
                        dgam[e, a, c, b] = d_comp
        return dgam

    # 3D spatial slice: temporal derivative a=0 from supplied dt_g/dtt_g; spatial via D_i
    if dgam_t_slice is not None:
        dgam[0] = dgam_t_slice
    for i in range(3):
        for a in range(4):
            for b in range(4):
                for c in range(b, 4):
                    d_comp = _differentiate_component(
                        engine, gam[a, b, c], axis=i, dx=spacings[i], boundary=boundary
                    )
                    dgam[i + 1, a, b, c] = d_comp
                    dgam[i + 1, a, c, b] = d_comp
    return dgam


def _differentiate_christoffel_chain_rule(
    ginv: np.ndarray,
    dg: np.ndarray,
    ddg: np.ndarray,
    gamma_first: np.ndarray,
    chunk: int = 4096,
) -> np.ndarray:
    """Method B: continuum chain-rule approximation tilde{Gamma}^a_{bc|e}."""
    sp_shape = ginv.shape[2:]
    n_pts = int(np.prod(sp_shape))

    gi_flat = np.moveaxis(ginv, (0, 1), (-2, -1)).reshape(n_pts, 4, 4)
    d1_flat = np.moveaxis(dg, (0, 1, 2), (-3, -2, -1)).reshape(n_pts, 4, 4, 4)
    d2_flat = np.moveaxis(ddg, (0, 1, 2, 3), (-4, -3, -2, -1)).reshape(n_pts, 4, 4, 4, 4)
    gl_flat = np.moveaxis(gamma_first, (0, 1, 2), (-3, -2, -1)).reshape(n_pts, 4, 4, 4)

    dgam_out = np.empty((n_pts, 4, 4, 4, 4), dtype=np.float64)
    for s in range(0, n_pts, chunk):
        sl = slice(s, s + chunk)
        gi = gi_flat[sl]
        d1 = d1_flat[sl]
        d2 = d2_flat[sl]
        gl = gl_flat[sl]

        dgi_tilde = -np.einsum("nap,nepq,nqd->nead", gi, d1, gi)
        dgl = 0.5 * (
            np.einsum("nebdc->nedbc", d2) + np.einsum("necdb->nedbc", d2) - d2
        )
        dgam_out[sl] = np.einsum("nead,ndbc->neabc", dgi_tilde, gl) + np.einsum(
            "nad,nedbc->neabc", gi, dgl
        )

    return np.moveaxis(
        dgam_out.reshape(sp_shape + (4, 4, 4, 4)), (-4, -3, -2, -1), (0, 1, 2, 3)
    )


def _curvature_from_christoffel(
    g: np.ndarray,
    ginv: np.ndarray,
    gam: np.ndarray,
    dgam: np.ndarray,
    chunk: int = 4096,
) -> Dict[str, np.ndarray]:
    """Contracts Riemann, Ricci, Ricci scalar, and Einstein tensor from (Gamma, dGamma)."""
    sp_shape = g.shape[2:]
    n_pts = int(np.prod(sp_shape))

    g2 = np.moveaxis(g, (0, 1), (-2, -1)).reshape(n_pts, 4, 4)
    gi2 = np.moveaxis(ginv, (0, 1), (-2, -1)).reshape(n_pts, 4, 4)
    gam2 = np.moveaxis(gam, (0, 1, 2), (-3, -2, -1)).reshape(n_pts, 4, 4, 4)
    dgam2 = np.moveaxis(dgam, (0, 1, 2, 3), (-4, -3, -2, -1)).reshape(n_pts, 4, 4, 4, 4)

    riem_out = np.empty((n_pts, 4, 4, 4, 4), dtype=np.float64)
    ric_out = np.empty((n_pts, 4, 4), dtype=np.float64)

    for s in range(0, n_pts, chunk):
        sl = slice(s, s + chunk)
        gm = gam2[sl]
        dg_m = dgam2[sl]
        riem = (
            np.einsum("ncabd->nabcd", dg_m)
            - np.einsum("ndabc->nabcd", dg_m)
            + np.einsum("nacl,nlbd->nabcd", gm, gm)
            - np.einsum("nadl,nlbc->nabcd", gm, gm)
        )
        riem_out[sl] = riem
        ric_out[sl] = np.einsum("nabad->nbd", riem)

    ric_sym_err = float(np.max(np.abs(ric_out - np.swapaxes(ric_out, 1, 2))))
    rs = np.einsum("nbc,nbc->n", gi2, ric_out)
    G = ric_out - 0.5 * g2 * rs[:, None, None]

    return {
        "g": g,
        "ginv": ginv,
        "Gamma": gam,
        "Riemann": np.moveaxis(
            riem_out.reshape(sp_shape + (4, 4, 4, 4)), (-4, -3, -2, -1), (0, 1, 2, 3)
        ),
        "Ric": np.moveaxis(ric_out.reshape(sp_shape + (4, 4)), (-2, -1), (0, 1)),
        "R": rs.reshape(sp_shape),
        "G": np.moveaxis(G.reshape(sp_shape + (4, 4)), (-2, -1), (0, 1)),
        "ricci_symmetry_err": ric_sym_err,
    }


def compute_consistency_diagnostics(
    engine: Any,
    inputs: GeometryInputs,
    gamma_first: np.ndarray,
    gamma_second: np.ndarray,
    dgam_direct: np.ndarray,
    dgam_chain: np.ndarray,
) -> Dict[str, float]:
    """Computes discrete commutation, inverse-derivative, and Christoffel-derivative diagnostics."""
    g = inputs.g
    ginv = inputs.ginv
    dg = inputs.dg
    spacings = inputs.spacings
    boundary = inputs.boundary
    n_grid_dims = inputs.n_grid_dims

    # Gate 3: Mixed discrete derivative commutation ||D_a D_b g - D_b D_a g||_inf / (1 + ||D_a D_b g||_inf)
    comm_err = 0.0
    if inputs.ddg is not None:
        if n_grid_dims == 4:
            for a in range(4):
                for b in range(a + 1, 4):
                    dab = inputs.ddg[a, b]
                    dba = _differentiate_symmetric_tensor_4d(
                        engine, dg[a], axis=b, dx=spacings[b], boundary=boundary
                    )
                    num = float(np.max(np.abs(dab - dba)))
                    den = 1.0 + float(np.max(np.abs(dab)))
                    comm_err = max(comm_err, num / den)
        else:
            for i in range(3):
                for j in range(i + 1, 3):
                    dij = inputs.ddg[i + 1, j + 1]
                    dji = _differentiate_symmetric_tensor_4d(
                        engine, dg[i + 1], axis=j, dx=spacings[j], boundary=boundary
                    )
                    num = float(np.max(np.abs(dij - dji)))
                    den = 1.0 + float(np.max(np.abs(dij)))
                    comm_err = max(comm_err, num / den)

    # Discrete chain-rule inverse discrepancy: E_inv^{(a)} = D_a(g^{-1}) + g^{-1}(D_a g)g^{-1}
    n_pts = int(np.prod(g.shape[2:]))
    gi_flat = np.moveaxis(ginv, (0, 1), (-2, -1)).reshape(n_pts, 4, 4)
    d1_flat = np.moveaxis(dg, (0, 1, 2), (-3, -2, -1)).reshape(n_pts, 4, 4, 4)
    dgi_chain_flat = -np.einsum("nap,nepq,nqd->nead", gi_flat, d1_flat, gi_flat)
    dgi_chain = np.moveaxis(
        dgi_chain_flat.reshape(g.shape[2:] + (4, 4, 4)), (-3, -2, -1), (0, 1, 2)
    )

    e_inv = 0.0
    e_gamma = 0.0
    if n_grid_dims == 4:
        for e in range(4):
            dgi_dir_e = _differentiate_symmetric_tensor_4d(
                engine, ginv, axis=e, dx=spacings[e], boundary=boundary
            )
            e_inv = max(e_inv, float(np.max(np.abs(dgi_dir_e - dgi_chain[e]))))
        e_gamma = float(np.max(np.abs(dgam_direct - dgam_chain)))
    else:
        for i in range(3):
            dgi_dir_i = _differentiate_symmetric_tensor_4d(
                engine, ginv, axis=i, dx=spacings[i], boundary=boundary
            )
            e_inv = max(e_inv, float(np.max(np.abs(dgi_dir_i - dgi_chain[i + 1]))))
        e_gamma = float(np.max(np.abs(dgam_direct[1:] - dgam_chain[1:])))

    return {
        "commutation_err": comm_err,
        "inverse_diff_discrepancy": e_inv,
        "christoffel_diff_discrepancy": e_gamma,
    }


def build_curvature_from_inputs(
    inputs: GeometryInputs,
    engine: Optional[Any] = None,
    method: str = "direct",
    include_diagnostics: bool = False,
) -> Dict[str, Any]:
    """Layer 2 entry point: constructs full 4D curvature tensors from Layer 1 inputs."""
    if method not in ("direct", "chain_rule"):
        raise ValueError(f"Unknown differentiation method {method!r}; expected 'direct' or 'chain_rule'")
    if method == "direct" and engine is None:
        raise ValueError("method='direct' requires an active engine to evaluate D_a Gamma")

    gamma_first, gamma_second, gam_sym_err = _compute_christoffel_fields(
        inputs.ginv, inputs.dg
    )

    dgam_chain: Optional[np.ndarray] = None
    if method == "chain_rule" or include_diagnostics or inputs.n_grid_dims == 3:
        if inputs.ddg is None:
            raise ValueError("Second metric derivatives ddg are required for chain_rule or 3D temporal slices")
        dgam_chain = _differentiate_christoffel_chain_rule(
            inputs.ginv, inputs.dg, inputs.ddg, gamma_first
        )

    if method == "direct":
        t_slice = None if inputs.n_grid_dims == 4 else dgam_chain[0]  # type: ignore[index]
        dgam_direct = _differentiate_christoffel_direct(
            engine,
            gamma_second,
            spacings=inputs.spacings,
            boundary=inputs.boundary,
            n_grid_dims=inputs.n_grid_dims,
            dgam_t_slice=t_slice,
        )
        dgam_used = dgam_direct
    else:
        dgam_direct = None
        dgam_used = dgam_chain  # type: ignore[assignment]

    curv = _curvature_from_christoffel(inputs.g, inputs.ginv, gamma_second, dgam_used)
    ric_sym_err = float(curv.pop("ricci_symmetry_err"))

    diag: Dict[str, float] = {
        "metric_symmetry_err": inputs.metric_symmetry_err,
        "inverse_residual": inputs.inverse_residual,
        "inverse_backward_err": inputs.inverse_backward_err,
        "christoffel_symmetry_err": gam_sym_err,
        "ricci_symmetry_err": ric_sym_err,
    }
    if include_diagnostics:
        if dgam_direct is None:
            t_slice = None if inputs.n_grid_dims == 4 else dgam_chain[0]  # type: ignore[index]
            dgam_direct = _differentiate_christoffel_direct(
                engine,
                gamma_second,
                spacings=inputs.spacings,
                boundary=inputs.boundary,
                n_grid_dims=inputs.n_grid_dims,
                dgam_t_slice=t_slice,
            )
        diag.update(
            compute_consistency_diagnostics(
                engine,
                inputs,
                gamma_first,
                gamma_second,
                dgam_direct,
                dgam_chain,  # type: ignore[arg-type]
            )
        )
    curv["diagnostics"] = diag
    return curv


# =============================================================================
# 3. Public Curvature & Layer 3 Residual Entry Points
# =============================================================================


def curvature_4d(
    engine: Any,
    g: np.ndarray,
    dx: Optional[Union[float, Sequence[float]]] = None,
    dt_g: Optional[np.ndarray] = None,
    dtt_g: Optional[np.ndarray] = None,
    spacings: Optional[Sequence[float]] = None,
    boundary: str = "periodic",
    method: str = "direct",
    include_diagnostics: bool = False,
) -> Dict[str, Any]:
    """Reconstructs {g, ginv, Gamma, Riemann, Ric, R, G, diagnostics} from metric g."""
    need_second = (method == "chain_rule") or include_diagnostics or ((np.asarray(g).ndim - 2) == 3)
    inputs = assemble_geometry_inputs(
        engine,
        g,
        dx=dx,
        dt_g=dt_g,
        dtt_g=dtt_g,
        spacings=spacings,
        boundary=boundary,
        need_second=need_second,
    )
    return build_curvature_from_inputs(
        inputs, engine=engine, method=method, include_diagnostics=include_diagnostics
    )


def christoffel_4d(
    engine: Any,
    g: np.ndarray,
    dx: Optional[Union[float, Sequence[float]]] = None,
    dt_g: Optional[np.ndarray] = None,
    spacings: Optional[Sequence[float]] = None,
    boundary: str = "periodic",
) -> np.ndarray:
    """Computes 4D Christoffel symbols Gamma^alpha_{beta gamma} of shape (4, 4, 4, *grid)."""
    inputs = assemble_geometry_inputs(
        engine,
        g,
        dx=dx,
        dt_g=dt_g,
        dtt_g=None,
        spacings=spacings,
        boundary=boundary,
        need_second=False,
    )
    _, gamma_second, _ = _compute_christoffel_fields(inputs.ginv, inputs.dg)
    return gamma_second


def riemann_4d(
    engine: Any,
    g: np.ndarray,
    dx: Optional[Union[float, Sequence[float]]] = None,
    dt_g: Optional[np.ndarray] = None,
    dtt_g: Optional[np.ndarray] = None,
    spacings: Optional[Sequence[float]] = None,
    boundary: str = "periodic",
    method: str = "direct",
) -> np.ndarray:
    """Computes 4D Riemann tensor R^alpha_{beta gamma delta} of shape (4, 4, 4, 4, *grid)."""
    return curvature_4d(
        engine, g, dx=dx, dt_g=dt_g, dtt_g=dtt_g, spacings=spacings, boundary=boundary, method=method
    )["Riemann"]


def ricci_tensor_4d(
    engine: Any,
    g: np.ndarray,
    dx: Optional[Union[float, Sequence[float]]] = None,
    dt_g: Optional[np.ndarray] = None,
    dtt_g: Optional[np.ndarray] = None,
    spacings: Optional[Sequence[float]] = None,
    boundary: str = "periodic",
    method: str = "direct",
) -> np.ndarray:
    """Computes covariant 4D Ricci tensor R_{mu nu} of shape (4, 4, *grid)."""
    return curvature_4d(
        engine, g, dx=dx, dt_g=dt_g, dtt_g=dtt_g, spacings=spacings, boundary=boundary, method=method
    )["Ric"]


def einstein_tensor(
    engine: Any,
    g: np.ndarray,
    dx: Optional[Union[float, Sequence[float]]] = None,
    dt_g: Optional[np.ndarray] = None,
    dtt_g: Optional[np.ndarray] = None,
    spacings: Optional[Sequence[float]] = None,
    boundary: str = "periodic",
    method: str = "direct",
) -> np.ndarray:
    """Computes covariant 4D Einstein tensor G_{mu nu} = R_{mu nu} - 0.5*g_{mu nu}*R."""
    return curvature_4d(
        engine, g, dx=dx, dt_g=dt_g, dtt_g=dtt_g, spacings=spacings, boundary=boundary, method=method
    )["G"]


def _trace_4d(ginv: np.ndarray, tensor: np.ndarray) -> np.ndarray:
    """Contracts g^{alpha beta} T_{alpha beta} over leading (4, 4) axes."""
    sp_shape = tensor.shape[2:]
    n_pts = int(np.prod(sp_shape))
    gi_flat = np.moveaxis(ginv, (0, 1), (-2, -1)).reshape(n_pts, 4, 4)
    t_flat = np.moveaxis(tensor, (0, 1), (-2, -1)).reshape(n_pts, 4, 4)
    return np.einsum("nab,nab->n", gi_flat, t_flat).reshape(sp_shape)


def evaluate_einstein_from_metric(
    engine: Any,
    g: np.ndarray,
    T_munu: Optional[np.ndarray] = None,
    dx: Optional[Union[float, Sequence[float]]] = None,
    dt_g: Optional[np.ndarray] = None,
    dtt_g: Optional[np.ndarray] = None,
    spacings: Optional[Sequence[float]] = None,
    boundary: str = "periodic",
    method: str = "direct",
) -> Any:
    """Layer 3 (OP_01): R^(01)_{mu nu} = G_{mu nu} - 8*pi*T_{mu nu}."""
    G_munu = einstein_tensor(
        engine, g, dx=dx, dt_g=dt_g, dtt_g=dtt_g, spacings=spacings, boundary=boundary, method=method
    )
    T = np.zeros_like(G_munu) if T_munu is None else np.asarray(T_munu, dtype=np.float64)
    return engine.swi_op_01_einstein_field(G_munu, T)


def evaluate_trace_reversed_from_metric(
    engine: Any,
    g: np.ndarray,
    T_munu: Optional[np.ndarray] = None,
    dx: Optional[Union[float, Sequence[float]]] = None,
    dt_g: Optional[np.ndarray] = None,
    dtt_g: Optional[np.ndarray] = None,
    spacings: Optional[Sequence[float]] = None,
    boundary: str = "periodic",
    method: str = "direct",
) -> Any:
    """Layer 3 (OP_02): R^(02)_{mu nu} = R_{mu nu} - 8*pi*(T_{mu nu} - 0.5*g_{mu nu}*T)."""
    curv = curvature_4d(
        engine, g, dx=dx, dt_g=dt_g, dtt_g=dtt_g, spacings=spacings, boundary=boundary, method=method
    )
    R_munu = curv["Ric"]
    T = np.zeros_like(R_munu) if T_munu is None else np.asarray(T_munu, dtype=np.float64)
    T_tr = _trace_4d(curv["ginv"], T)
    return engine.swi_op_02_trace_reversed_ricci(R_munu, T, curv["g"], T_tr)


def op01_op02_trace_consistency(
    engine: Any,
    g: np.ndarray,
    T_munu: Optional[np.ndarray] = None,
    dx: Optional[Union[float, Sequence[float]]] = None,
    dt_g: Optional[np.ndarray] = None,
    dtt_g: Optional[np.ndarray] = None,
    spacings: Optional[Sequence[float]] = None,
    boundary: str = "periodic",
    method: str = "direct",
) -> Dict[str, Any]:
    """Verifies Gate 6: R^(02) == R^(01) - 0.5*g*tr_g(R^(01)) and matches OP_01/OP_02 records."""
    curv = curvature_4d(
        engine, g, dx=dx, dt_g=dt_g, dtt_g=dtt_g, spacings=spacings, boundary=boundary, method=method
    )
    g_arr = curv["g"]
    ginv = curv["ginv"]
    G_munu = curv["G"]
    R_munu = curv["Ric"]
    T = np.zeros_like(G_munu) if T_munu is None else np.asarray(T_munu, dtype=np.float64)
    T_tr = _trace_4d(ginv, T)

    r01 = G_munu - PI8 * T
    r02 = R_munu - PI8 * (T - 0.5 * g_arr * T_tr)
    r01_tr = _trace_4d(ginv, r01)
    r01_trace_reversed = r01 - 0.5 * g_arr * r01_tr
    e_trace = float(np.max(np.abs(r02 - r01_trace_reversed)))

    rec01 = engine.swi_op_01_einstein_field(G_munu, T)
    rec02 = engine.swi_op_02_trace_reversed_ricci(R_munu, T, g_arr, T_tr)
    max01_engine = _stat_max(rec01)
    max02_engine = _stat_max(rec02)

    return {
        "e_trace": e_trace,
        "op01_max_field": float(np.max(np.abs(r01))),
        "op01_max_engine": max01_engine,
        "op01_engine_delta": abs(max01_engine - float(np.max(np.abs(r01)))),
        "op02_max_field": float(np.max(np.abs(r02))),
        "op02_max_engine": max02_engine,
        "op02_engine_delta": abs(max02_engine - float(np.max(np.abs(r02)))),
    }


einstein_from_metric = evaluate_einstein_from_metric


def register_with_scro(target_module: Any) -> None:
    """Binds the 4D curvature entry points onto a SCRO harness module or class."""
    exports = {
        "christoffel_4d": christoffel_4d,
        "riemann_4d": riemann_4d,
        "ricci_tensor_4d": ricci_tensor_4d,
        "einstein_tensor": einstein_tensor,
        "curvature_4d": curvature_4d,
        "einstein_from_metric": einstein_from_metric,
        "evaluate_einstein_from_metric": evaluate_einstein_from_metric,
        "evaluate_trace_reversed_from_metric": evaluate_trace_reversed_from_metric,
    }
    for name, fn in exports.items():
        setattr(target_module, name, fn)


# =============================================================================
# 4. Engine Loader (Raises Loudly by Default -- Zero Silent Fallback)
# =============================================================================


def _scale_safe_stats(res: np.ndarray) -> Dict[str, float]:
    """Scale-factored max/mean/RMS statistics propagating non-finite inputs explicitly."""
    if not np.all(np.isfinite(res)):
        return {
            "max_abs_residual": float("nan"),
            "mean_abs_residual": float("nan"),
            "rms_residual": float("nan"),
        }
    a = np.abs(res)
    m_inf = float(np.max(a))
    if m_inf == 0.0:
        return {"max_abs_residual": 0.0, "mean_abs_residual": 0.0, "rms_residual": 0.0}
    return {
        "max_abs_residual": m_inf,
        "mean_abs_residual": float(np.mean(a)),
        "rms_residual": m_inf * float(np.sqrt(np.mean((res / m_inf) ** 2))),
    }


class _FallbackFD4Engine:
    """Explicit fallback used ONLY when ``allow_fallback=True``."""

    def __init__(self, _dx: float) -> None:
        self._dx = _dx

    def get_grid_spacing(self) -> float:
        return self._dx

    def compute_spatial_derivative(self, f: np.ndarray, axis: int, dx: float) -> np.ndarray:
        r = lambda k: np.roll(f, -k, axis=axis)
        return (8.0 * (r(1) - r(-1)) - (r(2) - r(-2))) / (12.0 * dx)

    def swi_op_01_einstein_field(self, G_munu: np.ndarray, T_munu: np.ndarray) -> Dict[str, Any]:
        stats = _scale_safe_stats(G_munu - PI8 * T_munu)
        stats["engine"] = "FallbackFD4Engine"
        return stats

    def swi_op_02_trace_reversed_ricci(
        self, R_ab: np.ndarray, T_ab: np.ndarray, g_ab: np.ndarray, T_tr: np.ndarray
    ) -> Dict[str, Any]:
        stats = _scale_safe_stats(R_ab - PI8 * (T_ab - 0.5 * g_ab * T_tr))
        stats["engine"] = "FallbackFD4Engine"
        return stats


def _load_scro_engine(dx: float, allow_fallback: bool = False) -> Tuple[Any, str]:
    """Loads StandardGridSCRO from scro_harness; raises loudly unless allow_fallback=True."""
    candidates = [
        Path.cwd(),
        Path(__file__).parent,
        Path.cwd() / "HamiltonianMomentum" / "SpectralContinuumResidualOperator",
        Path(__file__).parent.parent / "SpectralContinuumResidualOperator",
    ]
    for p in candidates:
        if (p / "scro_harness.py").exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        sh = importlib.import_module("scro_harness")
        eng = sh.StandardGridSCRO(dx=dx)
        return eng, type(eng).__name__
    except Exception as exc:
        if not allow_fallback:
            raise RuntimeError(
                f"Failed to load real SCRO engine (scro_harness.StandardGridSCRO): "
                f"{type(exc).__name__}: {exc}. Pass allow_fallback=True or --allow-fallback "
                "only for standalone offline verification."
            ) from exc
        return _FallbackFD4Engine(dx), "_FallbackFD4Engine"


def _stat_max(rec: Any) -> float:
    return float(rec["max_abs_residual"]) if isinstance(rec, dict) else float(rec.max_abs_residual)


# =============================================================================
# 5. Built-in Verification Gates (Gates 1-8 + Tests A, B, C)
# =============================================================================


def _eval_sym_metric(g_sym: Any, syms: Tuple[Any, ...], coords: Tuple[np.ndarray, ...]) -> np.ndarray:
    """Componentwise sympy lambdify into a (4, 4, *grid) float64 array."""
    import sympy as sp

    out = np.zeros((4, 4) + coords[0].shape, dtype=np.float64)
    for i in range(4):
        for j in range(i, 4):
            if g_sym[i, j] != 0:
                fn = sp.lambdify(syms, g_sym[i, j], "numpy")
                val = np.asarray(fn(*coords), dtype=np.float64)
                out[i, j] = val
                out[j, i] = val
    return out


def main() -> int:
    import sympy as sp

    parser = argparse.ArgumentParser(description="SCRO 4D Curvature-from-Metric Self-Test (v2.0)")
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Permit pure-NumPy fallback engine if scro_harness is unavailable.",
    )
    args = parser.parse_args()

    print("=" * 92)
    print("SCRO 4D CURVATURE-FROM-METRIC VERIFICATION GATES (v2.0)")
    print("=" * 92)

    # [0] Gate 7 & Test A: Flat Cartesian Minkowski g = diag(-1, 1, 1, 1)
    eng0, eng_name = _load_scro_engine(dx=0.1, allow_fallback=args.allow_fallback)
    print(f"  Active engine resolved: {eng_name} (allow_fallback={args.allow_fallback})")
    g_cart = np.zeros((4, 4, 12, 12, 12), dtype=np.float64)
    g_cart[0, 0], g_cart[1, 1], g_cart[2, 2], g_cart[3, 3] = -1.0, 1.0, 1.0, 1.0
    curv_cart = curvature_4d(eng0, g_cart, dx=0.1, method="direct", include_diagnostics=True)
    d0 = curv_cart["diagnostics"]
    assert d0["metric_symmetry_err"] == 0.0
    assert d0["inverse_residual"] == 0.0
    assert d0["commutation_err"] == 0.0
    assert d0["christoffel_symmetry_err"] == 0.0
    assert d0["ricci_symmetry_err"] == 0.0
    assert float(np.max(np.abs(curv_cart["Gamma"]))) == 0.0
    assert float(np.max(np.abs(curv_cart["Ric"]))) == 0.0
    assert float(np.max(np.abs(curv_cart["G"]))) == 0.0
    print("  [0] Test A / Minkowski: Gamma=0, Ric=0, G=0, Gates 1-5 exact (0.000e+00)")

    # [1] Test B: Flat spacetime in spherical coordinates (nonzero Gamma, R_ab -> 0 at O(h^4))
    r_s, th_s, ph_s = sp.symbols("r th ph", real=True)
    g_sph_sym = sp.diag(-1, 1, r_s**2, r_s**2 * sp.sin(th_s) ** 2)
    errs_sph_int, errs_sph_bnd = [], []
    gam_sph_max = 0.0
    ns_sph = (16, 24, 32, 48)
    for n in ns_sph:
        rs = np.linspace(2.0, 6.0, n)
        ths = np.linspace(0.5, 2.5, n)
        phs = np.linspace(0.2, 2.2, n)
        dr, dth, dph = float(rs[1] - rs[0]), float(ths[1] - ths[0]), float(phs[1] - phs[0])
        Rg, Thg, Phg = np.meshgrid(rs, ths, phs, indexing="ij")
        g_sph = _eval_sym_metric(g_sph_sym, (r_s, th_s, ph_s), (Rg, Thg, Phg))

        eng, _ = _load_scro_engine(dx=dr, allow_fallback=args.allow_fallback)
        curv_sph = curvature_4d(eng, g_sph, spacings=(dr, dth, dph), boundary="one_sided", method="direct")
        gam_sph_max = float(np.max(np.abs(curv_sph["Gamma"])))
        interior = (slice(n // 4, n - n // 4), slice(n // 4, n - n // 4), slice(n // 4, n - n // 4))
        errs_sph_int.append(float(np.max(np.abs(curv_sph["Ric"][(..., *interior)]))))
        errs_sph_bnd.append(float(np.max(np.abs(curv_sph["Ric"]))))

    rate_sph_int = math.log(errs_sph_int[-2] / errs_sph_int[-1]) / math.log((48 - 1) / (32 - 1))
    rate_sph_bnd = math.log(errs_sph_bnd[-2] / errs_sph_bnd[-1]) / math.log((48 - 1) / (32 - 1))
    print(f"  [1] Test B / Spherical Minkowski (one-sided FD4, max|Gamma|={gam_sph_max:.3f}):")
    print(f"      interior max|Ric| = {[f'{e:.3e}' for e in errs_sph_int]}, order = {rate_sph_int:.2f}")
    print(f"      boundary max|Ric| = {[f'{e:.3e}' for e in errs_sph_bnd]}, order = {rate_sph_bnd:.2f}")
    assert gam_sph_max > 0.1 and 3.5 <= rate_sph_int <= 4.5 and 3.5 <= rate_sph_bnd <= 4.5

    # [2] Disguised flat diffeomorphism + Gate 3/6/Method-A-vs-B diagnostics + OP_01/OP_02
    t, x, y, z = sp.symbols("t x y z", real=True)
    X_sym = [t, x, y, z]
    eps = sp.Rational(15, 100)
    phi = [
        sp.sin(x + y) * sp.cos(z) + sp.sin(t) / 2,
        sp.Rational(4, 5) * sp.cos(y - z + t),
        sp.sin(z + x) * sp.cos(t),
        sp.sin(x) * sp.sin(y) + sp.Rational(3, 10) * sp.cos(z + t),
    ]
    xp = [X_sym[a] + eps * phi[a] for a in range(4)]
    J = sp.Matrix(4, 4, lambda a, m: sp.diff(xp[a], X_sym[m]))
    g_flat_sym = J.T * sp.diag(-1, 1, 1, 1) * J

    g_fn = sp.lambdify((t, x, y, z), g_flat_sym, "numpy")
    dt_fn = sp.lambdify((t, x, y, z), sp.diff(g_flat_sym, t), "numpy")
    dtt_fn = sp.lambdify((t, x, y, z), sp.diff(g_flat_sym, t, t), "numpy")

    errs_G, errs_Ric, e_inv_list, e_gam_list = [], [], [], []
    for n in (12, 16, 24, 32):
        h = 2.0 * math.pi / n
        xs = np.arange(n) * h
        Xg, Yg, Zg = np.meshgrid(xs, xs, xs, indexing="ij")
        Tg = np.full_like(Xg, 0.3)
        g_num = np.asarray(g_fn(Tg, Xg, Yg, Zg), dtype=np.float64)
        dt_num = np.asarray(dt_fn(Tg, Xg, Yg, Zg), dtype=np.float64)
        dtt_num = np.asarray(dtt_fn(Tg, Xg, Yg, Zg), dtype=np.float64)

        eng, _ = _load_scro_engine(dx=h, allow_fallback=args.allow_fallback)
        curv = curvature_4d(
            eng, g_num, dx=h, dt_g=dt_num, dtt_g=dtt_num, method="direct", include_diagnostics=True
        )
        diag = curv["diagnostics"]
        assert diag["commutation_err"] < 1e-12
        assert diag["inverse_residual"] < 1e-13
        assert diag["christoffel_symmetry_err"] < 1e-14
        assert diag["ricci_symmetry_err"] < 1e-12

        # Gate 6: OP_01 / OP_02 equivalence with nonzero synthetic matter T_munu
        T_syn = 0.05 * g_num
        tc = op01_op02_trace_consistency(
            eng, g_num, T_munu=T_syn, dx=h, dt_g=dt_num, dtt_g=dtt_num, method="direct"
        )
        assert tc["e_trace"] < 1e-13
        assert tc["op01_engine_delta"] < 1e-13
        assert tc["op02_engine_delta"] < 1e-13

        errs_G.append(float(np.max(np.abs(curv["G"]))))
        errs_Ric.append(float(np.max(np.abs(curv["Ric"]))))
        e_inv_list.append(diag["inverse_diff_discrepancy"])
        e_gam_list.append(diag["christoffel_diff_discrepancy"])

    rate_G = math.log(errs_G[-2] / errs_G[-1]) / math.log(32 / 24)
    rate_Ric = math.log(errs_Ric[-2] / errs_Ric[-1]) / math.log(32 / 24)
    rate_einv = math.log(e_inv_list[-2] / e_inv_list[-1]) / math.log(32 / 24)
    rate_egam = math.log(e_gam_list[-2] / e_gam_list[-1]) / math.log(32 / 24)
    print("  [2] Disguised Flat Diffeo (Method A direct, Gates 1-6 verified):")
    print(f"      OP_01 max|G|   = {[f'{e:.3e}' for e in errs_G]}, order = {rate_G:.2f}")
    print(f"      OP_02 max|Ric| = {[f'{e:.3e}' for e in errs_Ric]}, order = {rate_Ric:.2f}")
    print(f"      E_inv          = {[f'{e:.3e}' for e in e_inv_list]}, order = {rate_einv:.2f}")
    print(f"      E_Gamma        = {[f'{e:.3e}' for e in e_gam_list]}, order = {rate_egam:.2f}")
    assert 3.5 <= rate_G <= 4.5 and 3.5 <= rate_Ric <= 4.5

    # [3] Test C: Non-periodic curved Schwarzschild (M=1, one-sided FD4, interior vs boundary)
    f_sch = 1 - 2 / r_s
    g_sch_sym = sp.diag(-f_sch, 1 / f_sch, r_s**2, r_s**2 * sp.sin(th_s) ** 2)
    errs_sch_int, errs_sch_bnd = [], []
    riem_max = 0.0
    ns_sch = (16, 24, 32, 48)
    for n in ns_sch:
        rs = np.linspace(3.0, 9.0, n)
        ths = np.linspace(0.5, 2.5, n)
        phs = np.linspace(0.2, 2.2, n)
        dr, dth, dph = float(rs[1] - rs[0]), float(ths[1] - ths[0]), float(phs[1] - phs[0])
        Rg, Thg, Phg = np.meshgrid(rs, ths, phs, indexing="ij")
        g_sch = _eval_sym_metric(g_sch_sym, (r_s, th_s, ph_s), (Rg, Thg, Phg))

        eng, _ = _load_scro_engine(dx=dr, allow_fallback=args.allow_fallback)
        curv = curvature_4d(
            eng, g_sch, spacings=(dr, dth, dph), boundary="one_sided", method="direct"
        )
        riem_max = float(np.max(np.abs(curv["Riemann"])))
        interior = (slice(n // 4, n - n // 4), slice(4, -4), slice(4, -4))
        errs_sch_int.append(float(np.max(np.abs(curv["Ric"][(..., *interior)]))))
        errs_sch_bnd.append(float(np.max(np.abs(curv["Ric"]))))

    rate_sch_int = math.log(errs_sch_int[-2] / errs_sch_int[-1]) / math.log((48 - 1) / (32 - 1))
    rate_sch_bnd = math.log(errs_sch_bnd[-2] / errs_sch_bnd[-1]) / math.log((48 - 1) / (32 - 1))
    print("  [3] Test C / Schwarzschild (M=1, one-sided FD4, Method A direct):")
    print(f"      max|Riemann| = {riem_max:.4f} (> 0)")
    print(f"      interior max|Ric| = {[f'{e:.3e}' for e in errs_sch_int]}, order = {rate_sch_int:.2f}")
    print(f"      boundary max|Ric| = {[f'{e:.3e}' for e in errs_sch_bnd]}, order = {rate_sch_bnd:.2f}")
    assert riem_max > 0.01 and 3.5 <= rate_sch_int <= 4.5

    # [4] 4D Spacetime block mode (4, 4, nt, nx, ny, nz) with Method A vs Method B parity
    n4 = 12
    h4 = 2.0 * math.pi / n4
    xs4 = np.arange(n4) * h4
    Tg4, Xg4, Yg4, Zg4 = np.meshgrid(xs4, xs4, xs4, xs4, indexing="ij")
    g_4d = np.asarray(g_fn(Tg4, Xg4, Yg4, Zg4), dtype=np.float64)
    eng4, _ = _load_scro_engine(dx=h4, allow_fallback=args.allow_fallback)
    c4_dir = curvature_4d(eng4, g_4d, dx=h4, boundary="periodic", method="direct", include_diagnostics=True)
    c4_chn = curvature_4d(eng4, g_4d, dx=h4, boundary="periodic", method="chain_rule", include_diagnostics=True)
    assert c4_dir["diagnostics"]["commutation_err"] < 1e-12
    assert float(np.max(np.abs(c4_dir["G"]))) < 2e-2 and float(np.max(np.abs(c4_chn["G"]))) < 2e-2
    print(
        f"  [4] 4D Spacetime Grid (n={n4}^4): "
        f"direct max|G|={np.max(np.abs(c4_dir['G'])):.3e}, "
        f"chain_rule max|G|={np.max(np.abs(c4_chn['G'])):.3e}, "
        f"comm_err={c4_dir['diagnostics']['commutation_err']:.2e}"
    )

    print("\n  [✓] 4D CURVATURE GATES 1-8 VALIDATED (MINKOWSKI, SPHERICAL, DIFFEO, SCHWARZSCHILD, 4D).")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())