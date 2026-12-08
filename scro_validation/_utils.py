"""Oracle-free array helpers shared by the validation suites.

Nothing in here knows about SCRO, the harness, or any physics oracle: these are
plain NumPy utilities for shaping tensors and measuring convergence.  Anything
that *derives* physics (the SymPy ``Pipeline``, ``exact_conformal_ricci``, the
RK4 TOV integrator, ``_dynamic_wave_residuals``) stays in its own suite.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

__all__ = [
    "to_component_major",
    "inverse_metric",
    "contract",
    "observed_order",
    "pretorius_q",
    "interior_slice",
]


def to_component_major(a: Any) -> np.ndarray:
    """Return a ``(d, d, *spatial)`` tensor from either axis convention.

    Accepts ``(d, d, *spatial)`` unchanged (a copy is *not* made) and flips a
    trailing ``(*spatial, d, d)`` layout, which is what the SymPy pipeline emits.
    """
    arr = np.asarray(a, dtype=float)
    if arr.ndim < 2:
        raise ValueError(f"expected a rank-2+ tensor, got shape {arr.shape}")
    if arr.shape[0] == arr.shape[1]:
        return arr
    if arr.shape[-1] == arr.shape[-2]:
        return np.moveaxis(arr, (-2, -1), (0, 1))
    raise ValueError(f"cannot infer tensor axes from shape {arr.shape}")


def inverse_metric(g: Any) -> np.ndarray:
    """Batched inverse of a component-major ``(d, d, *spatial)`` metric."""
    arr = to_component_major(g)
    return np.moveaxis(
        np.linalg.inv(np.moveaxis(arr, (0, 1), (-2, -1))), (-2, -1), (0, 1)
    )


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
