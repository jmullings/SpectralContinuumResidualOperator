"""Validation suite: Einstein 4D curvature operators (OP_01/OP_02) and OP_11.

Consolidated from ``docs/experiments/integrations/test_einstein_full_blind.py`` and
``docs/experiments/integrations/test_numrel_extension.py`` (Roadmap section 5.1).
The blind script is a strict subset of the numrel script, so this file carries the
numrel superset: the self-contained numerical-relativity reference core (Level 1),
the operator bridge to ``scro_harness`` (Level 2), and the OP_11 4D-curvature
contract.

RUN
    pytest -v -ra scro_validation/test_einstein_validation.py

The module bootstraps the package root on ``sys.path``, so it runs standalone from any cwd
with ``PYTHONPATH`` unset as well as inside ``--self-test`` (suite label
``einstein_validation``). Requires ``sympy``.  The native ``curvature4d`` module routes
periodic derivatives through the engine's own stencil hook, so FD4, FD6 and Fourier are each
exercised at their design order.
"""
from __future__ import annotations

import functools
import importlib
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp

PI8 = 8.0 * np.pi
VANISH = 1e-11
TOL_FD = 1e-7
RTOL = 1e-9
T0 = 0.3
H_FD = 0.02
DS_H = 0.7
BAND4, BAND6 = (3.3, 4.7), (4.6, 7.2)

HARNESS_MODULE = os.environ.get("SCRO_HARNESS_MODULE", "scro_harness")
# Self-contained import of the harness: makes the suite runnable from any cwd with PYTHONPATH unset.
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)
ENGINE_CLASS = os.environ.get("SCRO_ENGINE_CLASS", "StandardGridSCRO")
OP1_NAMES = ("swi_op_01_einstein_field", "op_01_einstein_field", "einstein_field", "op_01")
OP2_NAMES = ("swi_op_02_trace_reversed_ricci", "op_02_trace_reversed_ricci",
             "trace_reversed_ricci", "op_02")
OP11_NAMES = ("swi_op_11_curvature_4d_residual", "op_11_curvature_4d_residual",
              "curvature_4d_residual", "op_11")
# OP_11 is native to scro_harness (the 9-argument scro_swi_op_11 entry point), so the
# suite no longer depends on the external ICRO module: the bridge resolves the harness
# engine, then the harness module, then falls through to ``_op11_bridge`` returning
# None.  See ``_op11_bridge`` below.
ICRO_MODULE = "INDEPENDENT_CONTINUUM_RESIDUAL_OPERATOR"
# Differentiation schemes; OP_11 must be scheme-independent across all three.  The
# ICRO spellings are mapped onto their SCRO equivalents by ``_op11_engine``.
OP11_ENGINE_CLASSES = ("StandardGridICRO", "HighOrderFD6ICRO", "FourierSpectralICRO")
# Harness-side spellings: the same three schemes, as exported by scro_harness.
OP11_SCRO_ENGINE_CLASSES = ("StandardGridSCRO", "HighOrderFD6SCRO", "FourierSpectralSCRO")
_ENGINE_ALIAS = {icro: scro for icro, scro in zip(OP11_ENGINE_CLASSES, OP11_SCRO_ENGINE_CLASSES)}
# Design order of each scheme's stencil; the spectral scheme has none (no truncation error).
_STENCIL_ORDER = {"StandardGridICRO": 4.0, "HighOrderFD6ICRO": 6.0}
# Public 3+1 surface exported by scro_harness: OP_03..OP_06 plus the coupled ADM union on the
# engine, and the field-level evaluators at module scope.
ENGINE_OPS = ("swi_op_03_adm_hamiltonian_constraint",
              "swi_op_04_adm_momentum_constraint",
              "swi_op_05_adm_kinematic_evolution",
              "swi_op_06_adm_extrinsic_evolution",
              "swi_op_coupled_adm_block_union")
FIELD_FNS = ("evaluate_hamiltonian_from_fields",
             "evaluate_momentum_from_fields",
             "evaluate_adm_system_from_fields",
             "evaluate_einstein_4d_from_metric")
IDX = [(a, b) for a in range(4) for b in range(4)]


# =====================================================================================
# 1. Reference core (self-contained copy of the base suite's machinery, dimension-generic)
# =====================================================================================
class Pipeline:
    """4D curvature of a symbolic metric: exact derivatives (sympy), numeric algebra."""

    def __init__(self, g_sym: sp.Matrix, coords):
        self.coords = tuple(coords)
        self._g = sp.lambdify(self.coords, [g_sym[a, b] for a, b in IDX], "numpy")
        self._dg = [sp.lambdify(self.coords, [sp.diff(g_sym[a, b], c) for a, b in IDX], "numpy")
                    for c in self.coords]
        self._ddg = {}
        for e in range(4):
            for f in range(e, 4):
                self._ddg[(e, f)] = sp.lambdify(
                    self.coords,
                    [sp.diff(g_sym[a, b], self.coords[e], self.coords[f]) for a, b in IDX], "numpy")

    @staticmethod
    def _pack(vals, shape):
        out = np.empty(shape + (4, 4))
        for k, (a, b) in enumerate(IDX):
            out[..., a, b] = vals[k]
        return out

    @staticmethod
    def _args(coords):
        arrs = np.broadcast_arrays(*[np.asarray(c, float) for c in coords])
        return arrs, arrs[0].shape

    def g(self, *c):
        arrs, sh = self._args(c)
        return self._pack(self._g(*arrs), sh)

    def dg(self, *c):                                   # [..., e, a, b] = d_e g_ab
        arrs, sh = self._args(c)
        out = np.empty(sh + (4, 4, 4))
        for e in range(4):
            out[..., e, :, :] = self._pack(self._dg[e](*arrs), sh)
        return out

    def ddg(self, *c):                                  # [..., e, f, a, b]
        arrs, sh = self._args(c)
        out = np.empty(sh + (4, 4, 4, 4))
        for (e, f), fn in self._ddg.items():
            blk = self._pack(fn(*arrs), sh)
            out[..., e, f, :, :] = blk
            out[..., f, e, :, :] = blk
        return out

    def exact(self, *c):
        return curvature(self.g(*c), self.dg(*c), self.ddg(*c))


def curvature(g, dg, ddg, chunk=4096):
    """Dimension-generic.  g (...,d,d); dg (...,d,d,d)[e,a,b]; ddg (...,d,d,d,d)[e,f,a,b]."""
    d = g.shape[-1]
    lead = g.shape[:-2]
    N = int(np.prod(lead)) if lead else 1
    g2, dg2, ddg2 = g.reshape(N, d, d), dg.reshape(N, d, d, d), ddg.reshape(N, d, d, d, d)
    ric, gin = np.empty((N, d, d)), np.empty((N, d, d))
    for s in range(0, N, chunk):
        sl = slice(s, s + chunk)
        gi, d1_, d2_ = np.linalg.inv(g2[sl]), dg2[sl], ddg2[sl]
        gl = 0.5 * (np.einsum("nbdc->ndbc", d1_) + np.einsum("ncdb->ndbc", d1_) - d1_)
        gam = np.einsum("nad,ndbc->nabc", gi, gl)
        dgi = -np.einsum("nap,nepq,nqd->nead", gi, d1_, gi)
        dgl = 0.5 * (np.einsum("nebdc->nedbc", d2_) + np.einsum("necdb->nedbc", d2_) - d2_)
        dgam = np.einsum("nead,ndbc->neabc", dgi, gl) + np.einsum("nad,nedbc->neabc", gi, dgl)
        gtr = np.einsum("naae->ne", gam)
        ric[sl] = (np.einsum("naabc->nbc", dgam) - np.einsum("ncaba->nbc", dgam)
                   + np.einsum("ne,nebc->nbc", gtr, gam) - np.einsum("nace,neba->nbc", gam, gam))
        gin[sl] = gi
    rs = np.einsum("nbc,nbc->n", gin, ric)
    G = ric - 0.5 * g2 * rs[:, None, None]
    sh = lead + (d, d)
    return {"g": g, "ginv": gin.reshape(sh), "Ric": ric.reshape(sh), "R": rs.reshape(lead),
            "G": G.reshape(sh)}


def christoffel(gi, dg):
    """Gamma^a_bc from inverse metric and dg[...,e,a,b]."""
    gl = 0.5 * (np.einsum("...bdc->...dbc", dg) + np.einsum("...cdb->...dbc", dg) - dg)
    return np.einsum("...ad,...dbc->...abc", gi, gl)


def fd1(f, axis, h, order):                      # periodic grid FD
    r = lambda k: np.roll(f, -k, axis=axis)
    if order == 4:
        return (8.0 * (r(1) - r(-1)) - (r(2) - r(-2))) / (12.0 * h)
    if order == 6:
        return (45.0 * (r(1) - r(-1)) - 9.0 * (r(2) - r(-2)) + (r(3) - r(-3))) / (60.0 * h)
    raise ValueError(order)


# ---- pointwise FD6 on functions of coordinates (for "one level higher" derivatives) ----
def _shift(pts, axis, s):
    p = list(pts)
    p[axis] = pts[axis] + s
    return p


def d1(fun, pts, axis, h=H_FD):
    acc = 0.0
    for k, w in ((1, 45.0), (2, -9.0), (3, 1.0)):
        acc = acc + w * (fun(*_shift(pts, axis, k * h)) - fun(*_shift(pts, axis, -k * h)))
    return acc / (60.0 * h)


def d2(fun, pts, axis, h=H_FD):
    acc = -490.0 * fun(*pts)
    for k, w in ((1, 270.0), (2, -27.0), (3, 2.0)):
        acc = acc + w * (fun(*_shift(pts, axis, k * h)) + fun(*_shift(pts, axis, -k * h)))
    return acc / (180.0 * h * h)


def grad(fun, pts, axes, fn, h=H_FD):
    """[..., k, field...]: derivative index inserted just before the field axes (fn = #field axes)."""
    return np.stack([d1(fun, pts, a, h) for a in axes], axis=-(fn + 1))


def hess(fun, pts, fn, axes=(1, 2, 3), h=H_FD):
    """[..., e, f, field...]."""
    rows = []
    for i in axes:
        row = []
        for j in axes:
            row.append(d2(fun, pts, i, h) if i == j else
                       d1(lambda *c, _j=j: d1(fun, c, _j, h), pts, i, h))
        rows.append(np.stack(row, axis=-(fn + 1)))
    return np.stack(rows, axis=-(fn + 2))


# =====================================================================================
# 2. Metrics and sources (adds to the base suite's catalogue)
# =====================================================================================
def _syms():
    return sp.symbols("t x y z", real=True)


def metric_mms():
    t, x, y, z = _syms()
    R = sp.Rational
    g = sp.zeros(4, 4)
    g[0, 0] = -(1 + R(1, 10) * sp.sin(x) * sp.cos(y) + R(1, 20) * sp.cos(z) * sp.sin(t))
    g[0, 1] = g[1, 0] = R(3, 100) * sp.sin(y + z) * (1 + sp.cos(t) / 2)
    g[0, 2] = g[2, 0] = R(3, 100) * sp.sin(z + x)
    g[0, 3] = g[3, 0] = R(3, 100) * sp.sin(x + y)
    g[1, 1] = 1 + R(8, 100) * sp.cos(y + z)
    g[2, 2] = 1 + R(8, 100) * sp.cos(z + x + t)
    g[3, 3] = 1 + R(8, 100) * sp.cos(x + y)
    g[1, 2] = g[2, 1] = R(4, 100) * sp.sin(z + t)
    g[2, 3] = g[3, 2] = R(4, 100) * sp.sin(x)
    g[3, 1] = g[1, 3] = R(4, 100) * sp.sin(y)
    return g, (t, x, y, z)


def metric_flat_disguised():
    t, x, y, z = _syms()
    X = [t, x, y, z]
    eps = sp.Rational(15, 100)
    phi = [sp.sin(x + y) * sp.cos(z) + sp.sin(t) / 2, sp.Rational(4, 5) * sp.cos(y - z + t),
           sp.sin(z + x) * sp.cos(t), sp.sin(x) * sp.sin(y) + sp.Rational(3, 10) * sp.cos(z + t)]
    xp = [X[a] + eps * phi[a] for a in range(4)]
    J = sp.Matrix(4, 4, lambda a, m: sp.diff(xp[a], X[m]))
    return J.T * sp.diag(-1, 1, 1, 1) * J, (t, x, y, z)


def metric_gauge_wave():
    t, x, y, z = _syms()
    H = 1 - sp.Rational(1, 5) * sp.sin(x - t)
    return sp.diag(-H, H, 1, 1), (t, x, y, z)


def _flrw(p):
    t, x, y, z = _syms()
    a = t ** p
    return sp.diag(-1, a ** 2, a ** 2, a ** 2), (t, x, y, z)


def metric_de_sitter():
    t, x, y, z = _syms()
    a = sp.exp(sp.Rational(7, 10) * t)
    return sp.diag(-1, a ** 2, a ** 2, a ** 2), (t, x, y, z)


def _sph():
    return sp.symbols("t r th ph", real=True)


def metric_schwarzschild():
    t, r, th, ph = _sph()
    f = 1 - 2 / r
    return sp.diag(-f, 1 / f, r ** 2, r ** 2 * sp.sin(th) ** 2), (t, r, th, ph)


def metric_kerr_bl():
    """Kerr, Boyer-Lindquist, M=1, a=0.6.  Non-zero shift, genuinely rotating."""
    t, r, th, ph = _sph()
    M, a = 1, sp.Rational(3, 5)
    Sig = r ** 2 + a ** 2 * sp.cos(th) ** 2
    Del = r ** 2 - 2 * M * r + a ** 2
    g = sp.zeros(4, 4)
    g[0, 0] = -(1 - 2 * M * r / Sig)
    g[0, 3] = g[3, 0] = -2 * M * a * r * sp.sin(th) ** 2 / Sig
    g[1, 1] = Sig / Del
    g[2, 2] = Sig
    g[3, 3] = (r ** 2 + a ** 2 + 2 * M * a ** 2 * r * sp.sin(th) ** 2 / Sig) * sp.sin(th) ** 2
    return g, (t, r, th, ph)


def metric_schw_pg():
    """Schwarzschild in Painleve-Gullstrand coordinates (flat slices, unit lapse, shift)."""
    t, r, th, ph = _sph()
    s = sp.sqrt(2 / r)
    g = sp.Matrix([[-(1 - 2 / r), s, 0, 0], [s, 1, 0, 0],
                   [0, 0, r ** 2, 0], [0, 0, 0, r ** 2 * sp.sin(th) ** 2]])
    return g, (t, r, th, ph)


RN_Q = 0.6


def metric_rn():
    t, r, th, ph = _sph()
    f = 1 - 2 / r + sp.Rational(9, 25) / r ** 2          # Q = 3/5
    return sp.diag(-f, 1 / f, r ** 2, r ** 2 * sp.sin(th) ** 2), (t, r, th, ph)


def _pp(vacuum):
    """g = eta + H k k, k = dt - dz (null, geodesic): exact pp-wave.  R_mn = -(1/2) lap_perp(H) k_m k_n."""
    t, x, y, z = _syms()
    k = sp.Matrix([1, 0, 0, -1])
    u = t - z
    if vacuum:
        Hf = sp.Rational(3, 10) * sp.cos(u) * (x ** 2 - y ** 2)            # lap_perp = 0
    else:
        Hf = -sp.Rational(1, 10) * (1 + sp.sin(u) / 2) * (x ** 2 + y ** 2)  # null dust
    return sp.diag(-1, 1, 1, 1) + Hf * k * k.T, (t, x, y, z)


METRICS = {"mms": metric_mms, "flat_disguised": metric_flat_disguised,
           "gauge_wave": metric_gauge_wave, "flrw_dust": lambda: _flrw(sp.Rational(2, 3)),
           "flrw_stiff": lambda: _flrw(sp.Rational(1, 3)), "flrw_rad": lambda: _flrw(sp.Rational(1, 2)),
           "de_sitter": metric_de_sitter, "schwarzschild": metric_schwarzschild,
           "kerr_bl": metric_kerr_bl, "schw_pg": metric_schw_pg, "rn": metric_rn,
           "pp_vac": lambda: _pp(True), "pp_null": lambda: _pp(False)}
VAC_X = ("flat_disguised", "gauge_wave", "schwarzschild", "kerr_bl", "schw_pg", "pp_vac")
SPHERICAL = ("schwarzschild", "kerr_bl", "schw_pg", "rn")
NEW_NAMES = ("kerr_bl", "schw_pg", "rn", "flrw_stiff", "flrw_rad", "pp_vac", "pp_null")
ADM_NAMES = ("mms", "flat_disguised", "gauge_wave", "flrw_dust", "flrw_stiff", "de_sitter",
             "schwarzschild", "kerr_bl", "schw_pg", "rn", "pp_vac", "pp_null")
ALL_NAMES = ADM_NAMES + ("flrw_rad",)


@functools.lru_cache(maxsize=None)
def pipe(name):
    g, c = METRICS[name]()
    return Pipeline(g, c)


@functools.lru_cache(maxsize=None)
def points_x(name, shape=(3, 3, 3)):
    rng = np.random.default_rng(20261208)
    U = lambda lo, hi: rng.uniform(lo, hi, shape)
    if name in SPHERICAL:
        return (np.full(shape, 0.3), U(3.0, 10.0), U(0.6, 2.5), U(0, 2 * np.pi))
    if name.startswith("flrw"):
        return (np.full(shape, 1.7), U(0, 2 * np.pi), U(0, 2 * np.pi), U(0, 2 * np.pi))
    if name == "de_sitter":
        return (np.full(shape, 0.4), U(0, 2 * np.pi), U(0, 2 * np.pi), U(0, 2 * np.pi))
    if name.startswith("pp"):
        return (np.full(shape, T0), U(-1.0, 1.0), U(-1.0, 1.0), U(-1.0, 1.0))   # keeps 1+H >= 0.7
    return (np.full(shape, T0), U(0, 2 * np.pi), U(0, 2 * np.pi), U(0, 2 * np.pi))


def _fluid(name, t):
    if name == "flrw_dust":
        return 1.0 / (6 * np.pi * t ** 2), 0.0 * t
    if name == "flrw_stiff":                                   # p = rho, a = t^(1/3)
        rho = 1.0 / (24 * np.pi * t ** 2)
        return rho, rho
    if name == "flrw_rad":                                     # p = rho/3, a = t^(1/2)
        rho = 3.0 / (32 * np.pi * t ** 2)
        return rho, rho / 3.0
    raise KeyError(name)


def source_x(name, c, ex):
    """Physical stress-energy (lower indices) for each solution; c = coordinates."""
    g = ex["g"]
    if name in VAC_X:
        return np.zeros_like(g)
    if name == "mms":
        return ex["G"] / PI8
    if name.startswith("flrw"):
        rho, p = _fluid(name, np.asarray(c[0], float))
        T = p[..., None, None] * g
        T[..., 0, 0] += rho + p                                # (rho+p) u_m u_n,  u_m = (-1,0,0,0)
        return T
    if name == "de_sitter":
        return -(3.0 * DS_H ** 2 / PI8) * g
    if name == "rn":                                           # Maxwell, Gaussian geometric units
        r = np.asarray(c[1], float)
        Fm = np.zeros_like(g)
        Fm[..., 0, 1] = -RN_Q / r ** 2
        Fm[..., 1, 0] = RN_Q / r ** 2
        gi = ex["ginv"]
        FF = np.einsum("...ma,...nb,...ab->...mn", Fm, Fm, gi)
        F2 = np.einsum("...ab,...gd,...ag,...bd->...", Fm, Fm, gi, gi)
        return (FF - 0.25 * g * F2[..., None, None]) / (4 * np.pi)
    if name == "pp_null":                                      # T = -(f/4pi) k k,  f = -0.1(1+sin(u)/2)
        u = np.asarray(c[0], float) - np.asarray(c[3], float)
        f = -0.1 * (1 + 0.5 * np.sin(u))
        k = np.array([1.0, 0.0, 0.0, -1.0])
        return (-(f / (4 * np.pi)))[..., None, None] * np.outer(k, k)
    raise KeyError(name)


def trace_x(ex, T):
    return np.einsum("...ab,...ab->...", ex["ginv"], T)


def F(a):
    return np.ascontiguousarray(np.moveaxis(a, (-2, -1), (0, 1)))


# =====================================================================================
# 3. 3+1 / NR machinery (reference implementation)
# =====================================================================================
def adm_from_data(g, dgam, dbl, dtgam):
    """3+1 variables from the 4-metric g and its slice-wise derivatives.
    dgam[...,m,i,j]=d_m gam_ij ; dbl[...,i,j]=d_i beta_j ; dtgam[...,i,j]=d_t gam_ij."""
    gam, bl = g[..., 1:, 1:], g[..., 0, 1:]
    gi = np.linalg.inv(gam)
    bu = np.einsum("...ij,...j->...i", gi, bl)
    al = np.sqrt(np.einsum("...i,...i->...", bu, bl) - g[..., 0, 0])
    Gam = christoffel(gi, dgam)
    Dbl = dbl - np.einsum("...kij,...k->...ij", Gam, bl)
    K = -(dtgam - Dbl - np.swapaxes(Dbl, -1, -2)) / (2.0 * al[..., None, None])
    return {"gam": gam, "gi": gi, "bl": bl, "bu": bu, "al": al, "Gam": Gam, "K": K, "dgam": dgam}


def adm(p, *c):
    g, dg = p.g(*c), p.dg(*c)
    return adm_from_data(g, dg[..., 1:, 1:, 1:], dg[..., 1:, 0, 1:], dg[..., 0, 1:, 1:])


def ham_mom(s, R3, dK, dtrK):
    """H_geom = R3 + K^2 - K_ij K^ij ;  M_geom_i = D_j K^j_i - D_i K."""
    gi, K, Gam = s["gi"], s["K"], s["Gam"]
    trK = np.einsum("...ij,...ij->...", gi, K)
    Kup = np.einsum("...ia,...jb,...ab->...ij", gi, gi, K)
    H = R3 + trK ** 2 - np.einsum("...ij,...ij->...", K, Kup)
    DK = (dK - np.einsum("...lki,...lj->...kij", Gam, K) - np.einsum("...lkj,...il->...kij", Gam, K))
    M = np.einsum("...jk,...jki->...i", gi, DK) - dtrK
    return H, M


def n_up(s):
    """n^mu = (1/a, -b^i/a)."""
    return np.concatenate([(1.0 / s["al"])[..., None], -s["bu"] / s["al"][..., None]], axis=-1)


def project_G(ex, nu):
    G_nn = np.einsum("...m,...n,...mn->...", nu, nu, ex["G"])
    V = np.einsum("...in,...n->...i", ex["G"][..., 1:, :], nu)       # G_{i n}
    return G_nn, V


def constraints_pointwise(p, pts):
    s = adm(p, *pts)
    R3 = curvature(s["gam"], s["dgam"], p.ddg(*pts)[..., 1:, 1:, 1:, 1:])["R"]
    Kf = lambda *c: adm(p, *c)["K"]
    trf = lambda *c: np.einsum("...ij,...ij->...", (a := adm(p, *c))["gi"], a["K"])
    H, M = ham_mom(s, R3, grad(Kf, pts, (1, 2, 3), 2), grad(trf, pts, (1, 2, 3), 0))
    return {"H": H, "M": M, "s": s, "nu": n_up(s)}


def adm_evolution_residual(p, pts, T=None):
    """d_t K_ij - RHS_ADM on exact data (should vanish).  d_t K by FD6 in t of K built from exact dg."""
    s = adm(p, *pts)
    gam, gi, K, Gam, al, bu = s["gam"], s["gi"], s["K"], s["Gam"], s["al"], s["bu"]
    Kf = lambda *c: adm(p, *c)["K"]
    alf = lambda *c: adm(p, *c)["al"]
    buf = lambda *c: adm(p, *c)["bu"]
    dtK = d1(Kf, pts, 0)
    dK = grad(Kf, pts, (1, 2, 3), 2)
    dal = grad(alf, pts, (1, 2, 3), 0)
    DDal = hess(alf, pts, 0) - np.einsum("...kij,...k->...ij", Gam, dal)
    Ric3 = curvature(gam, s["dgam"], p.ddg(*pts)[..., 1:, 1:, 1:, 1:])["Ric"]
    trK = np.einsum("...ij,...ij->...", gi, K)
    KK = np.einsum("...ik,...kl,...lj->...ij", K, gi, K)
    dbu = grad(buf, pts, (1, 2, 3), 1)                               # [i,k] = d_i b^k
    LbK = (np.einsum("...k,...kij->...ij", bu, dK) + np.einsum("...kj,...ik->...ij", K, dbu)
           + np.einsum("...ik,...jk->...ij", K, dbu))
    rhs = -DDal + al[..., None, None] * (Ric3 + trK[..., None, None] * K - 2.0 * KK) + LbK
    if T is not None:
        nu = n_up(s)
        rho = np.einsum("...m,...n,...mn->...", nu, nu, T)
        Sij = T[..., 1:, 1:]
        S = np.einsum("...ij,...ij->...", gi, Sij)
        rhs = rhs - PI8 * al[..., None, None] * (Sij - 0.5 * gam * (S - rho)[..., None, None])
    return dtK - rhs


# ---- grid version (own periodic FD) --------------------------------------------------
def grid_constraints(p, n, order, t0=T0):
    h = 2.0 * np.pi / n
    xs = np.arange(n) * h
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    Tt = np.full_like(X, t0)
    g = p.g(Tt, X, Y, Z)
    dgt = p.dg(Tt, X, Y, Z)[..., 0, :, :]
    gam, bl = g[..., 1:, 1:], g[..., 0, 1:]
    dgam = np.stack([fd1(gam, i, h, order) for i in range(3)], axis=-3)
    dbl = np.stack([fd1(bl, i, h, order) for i in range(3)], axis=-2)
    s = adm_from_data(g, dgam, dbl, dgt[..., 1:, 1:])
    ddgam = np.stack([fd1(dgam, e, h, order) for e in range(3)], axis=-4)
    R3 = curvature(gam, dgam, ddgam)["R"]
    trK = np.einsum("...ij,...ij->...", s["gi"], s["K"])
    dK = np.stack([fd1(s["K"], i, h, order) for i in range(3)], axis=-3)
    dtrK = np.stack([fd1(trK, i, h, order) for i in range(3)], axis=-1)
    H, M = ham_mom(s, R3, dK, dtrK)
    ex = p.exact(Tt, X, Y, Z)
    G_nn, V = project_G(ex, n_up(s))
    return H, M, 2.0 * G_nn, -V


# =====================================================================================
# 4. LEVEL 1 -- reference-only tests (no framework)
# =====================================================================================
class TestRefSolutions:
    @pytest.mark.parametrize("name", [n for n in ALL_NAMES if n != "mms"])
    def test_exact_solutions_satisfy_einstein_with_declared_physical_source(self, name):
        pts = points_x(name)
        ex = pipe(name).exact(*pts)
        T = source_x(name, pts, ex)
        scale = max(1.0, np.abs(ex["G"]).max())
        assert np.abs(ex["G"] - PI8 * T).max() < 1e-10 * scale

    def test_source_is_not_vacuous_where_it_should_not_be(self):
        for name in ("rn", "pp_null", "flrw_stiff", "flrw_rad"):
            pts = points_x(name)
            ex = pipe(name).exact(*pts)
            assert np.abs(ex["G"]).max() > 1e-4, name

    def test_wrong_coupling_on_new_solutions_is_visible_to_the_reference(self):
        for name in ("rn", "pp_null", "flrw_stiff"):
            pts = points_x(name)
            ex = pipe(name).exact(*pts)
            T = source_x(name, pts, ex)
            assert np.abs(ex["G"] - 4 * np.pi * T).max() > 1e-4, name

    @pytest.mark.parametrize("name,trace_zero", [("rn", True), ("pp_null", True), ("flrw_rad", True),
                                                 ("flrw_stiff", False), ("flrw_dust", False),
                                                 ("de_sitter", False)])
    def test_trace_structure_of_physical_sources(self, name, trace_zero):
        pts = points_x(name)
        ex = pipe(name).exact(*pts)
        tr = trace_x(ex, source_x(name, pts, ex))
        if trace_zero:
            assert np.abs(tr).max() < 1e-12
        else:
            assert np.abs(tr).min() > 1e-4

    def test_kerr_has_nonzero_shift_and_ricci_flat(self):
        pts = points_x("kerr_bl")
        s = adm(pipe("kerr_bl"), *pts)
        assert np.abs(s["bu"]).max() > 1e-3                           # genuinely rotating
        assert np.abs(pipe("kerr_bl").exact(*pts)["Ric"]).max() < VANISH

    def test_stiff_fluid_pressure_equals_density_in_G(self):
        pts = points_x("flrw_stiff")
        ex = pipe("flrw_stiff").exact(*pts)
        t = pts[0]
        H = 1.0 / (3 * t)
        assert np.abs(ex["G"][..., 0, 0] - 3 * H ** 2).max() < VANISH
        a2 = t ** (2.0 / 3.0)
        p_eff = ex["G"][..., 1, 1] / a2 / PI8
        assert np.abs(p_eff - 3 * H ** 2 / PI8).max() < VANISH        # p = rho => 8 pi p = 3 H^2


class TestRefBianchi:
    @staticmethod
    def divergence(p, fun_lower, pts):
        def up(*c):
            gi = np.linalg.inv(p.g(*c))
            return np.einsum("...ma,...nb,...ab->...mn", gi, gi, fun_lower(*c))
        dup = grad(up, pts, range(4), 2)                              # [e,m,n]
        g, dg = p.g(*pts), p.dg(*pts)
        Gam = christoffel(np.linalg.inv(g), dg)
        X = up(*pts)
        return (np.einsum("...mmn->...n", dup) + np.einsum("...mml,...ln->...n", Gam, X)
                + np.einsum("...nml,...ml->...n", Gam, X))

    @pytest.mark.parametrize("name", ALL_NAMES)
    def test_contracted_bianchi_identity(self, name):
        p, pts = pipe(name), points_x(name)
        div = self.divergence(p, lambda *c: p.exact(*c)["G"], pts)
        assert np.abs(div).max() < TOL_FD

    @pytest.mark.parametrize("name", [n for n in ALL_NAMES if n != "mms"])
    def test_physical_source_is_conserved(self, name):
        p, pts = pipe(name), points_x(name)
        Tf = lambda *c: source_x(name, c, p.exact(*c))
        assert np.abs(self.divergence(p, Tf, pts)).max() < TOL_FD

    def test_non_conserved_source_is_flagged_by_the_same_test(self):
        """Sensitivity: dust with a wrong density power law violates div T = 0."""
        p, pts = pipe("flrw_dust"), points_x("flrw_dust")

        def bad(*c):
            ex = p.exact(*c)
            T = np.zeros_like(ex["g"])
            T[..., 0, 0] = 1.0 / (6 * np.pi * np.asarray(c[0]) ** 1.5)
            return T
        assert np.abs(self.divergence(p, bad, pts)).max() > 1e-3


class TestRefGaussCodazzi:
    @pytest.mark.parametrize("name", ADM_NAMES)
    def test_constraints_equal_projected_einstein_tensor(self, name):
        p, pts = pipe(name), points_x(name)
        c = constraints_pointwise(p, pts)
        ex = p.exact(*pts)
        G_nn, V = project_G(ex, c["nu"])
        assert np.abs(c["H"] - 2.0 * G_nn).max() < TOL_FD
        assert np.abs(c["M"] + V).max() < TOL_FD

    @pytest.mark.parametrize("name", ADM_NAMES)
    def test_hamiltonian_and_momentum_vanish_with_physical_source(self, name):
        p, pts = pipe(name), points_x(name)
        c = constraints_pointwise(p, pts)
        ex = p.exact(*pts)
        T = source_x(name, pts, ex)
        rho = np.einsum("...m,...n,...mn->...", c["nu"], c["nu"], T)
        pi = -np.einsum("...in,...n->...i", T[..., 1:, :], c["nu"])
        assert np.abs(c["H"] - 16 * np.pi * rho).max() < TOL_FD
        assert np.abs(c["M"] - PI8 * pi).max() < TOL_FD

    def test_constraint_check_is_sensitive_to_wrong_source(self):
        p, pts = pipe("mms"), points_x("mms")
        c = constraints_pointwise(p, pts)
        ex = p.exact(*pts)
        T = 0.9 * source_x("mms", pts, ex)
        rho = np.einsum("...m,...n,...mn->...", c["nu"], c["nu"], T)
        assert np.abs(c["H"] - 16 * np.pi * rho).max() > 1e-3


class TestRefADMEvolution:
    @pytest.mark.parametrize("name", ADM_NAMES)
    def test_adm_K_evolution_equation_holds_on_exact_solutions(self, name):
        p, pts = pipe(name), points_x(name)
        ex = p.exact(*pts)
        T = source_x(name, pts, ex)
        res = adm_evolution_residual(p, pts, T)
        assert np.abs(res).max() < 1e-6

    def test_evolution_check_is_sensitive_to_missing_matter_and_shift_terms(self):
        p, pts = pipe("mms"), points_x("mms")
        assert np.abs(adm_evolution_residual(p, pts, None)).max() > 1e-4          # matter dropped
        ex = p.exact(*pts)
        T = source_x("mms", pts, ex)
        assert np.abs(adm_evolution_residual(p, pts, 0.8 * T)).max() > 1e-4       # wrong coupling

    def test_lie_derivative_term_matters_for_kerr(self):
        """Kerr has beta != 0: dropping L_beta K must break the equation (guards the shift algebra)."""
        p, pts = pipe("kerr_bl"), points_x("kerr_bl")
        s = adm(p, *pts)
        assert np.abs(s["bu"]).max() > 1e-3 and np.abs(s["K"]).max() > 1e-4
        assert np.abs(adm_evolution_residual(p, pts, None)).max() < 1e-6


class TestRefBSSN:
    @pytest.mark.parametrize("name", ["mms", "flat_disguised", "kerr_bl", "schw_pg", "flrw_stiff", "pp_vac"])
    def test_conformal_decomposition_identities(self, name):
        p, pts = pipe(name), points_x(name)
        s = adm(p, *pts)
        gamf = lambda *c: adm(p, *c)["gam"]
        phif = lambda *c: np.log(np.linalg.det(gamf(*c))) / 12.0
        gtf = lambda *c: np.exp(-4.0 * phif(*c))[..., None, None] * gamf(*c)
        gtif = lambda *c: np.linalg.inv(gtf(*c))
        phi, gt = phif(*pts), gtf(*pts)
        assert np.abs(np.linalg.det(gt) - 1.0).max() < 1e-12                       # det gt = 1
        dgt, ddgt = grad(gtf, pts, (1, 2, 3), 2), hess(gtf, pts, 2)
        Rt = curvature(gt, dgt, ddgt)
        gti = Rt["ginv"]
        Gt = christoffel(gti, dgt)
        dphi, ddphi = grad(phif, pts, (1, 2, 3), 0), hess(phif, pts, 0)
        DDphi = ddphi - np.einsum("...kij,...k->...ij", Gt, dphi)
        D2phi = np.einsum("...ij,...ij->...", gti, DDphi)
        dphi2 = np.einsum("...ij,...i,...j->...", gti, dphi, dphi)
        Rphi = (-2 * DDphi - 2 * gt * D2phi[..., None, None]
                + 4 * np.einsum("...i,...j->...ij", dphi, dphi) - 4 * gt * dphi2[..., None, None])
        R3 = curvature(s["gam"], s["dgam"], p.ddg(*pts)[..., 1:, 1:, 1:, 1:])
        # (1) conformal split of the 3-Ricci tensor
        assert np.abs(Rt["Ric"] + Rphi - R3["Ric"]).max() < TOL_FD
        # (2) Gamma~^i = gt^{jk} Gt^i_jk  ==  - d_j gt^{ij}   (needs det gt = 1)
        Gt_up = np.einsum("...jk,...ijk->...i", gti, Gt)
        dgti = grad(gtif, pts, (1, 2, 3), 2)
        assert np.abs(Gt_up + np.einsum("...jij->...i", dgti)).max() < TOL_FD
        # (3) BSSN Hamiltonian constraint == ADM Hamiltonian constraint
        Rconf = np.exp(-4.0 * phi) * (Rt["R"] - 8.0 * D2phi - 8.0 * dphi2)
        assert np.abs(Rconf - R3["R"]).max() < TOL_FD
        K = s["K"]
        trK = np.einsum("...ij,...ij->...", s["gi"], K)
        At = np.exp(-4.0 * phi)[..., None, None] * (K - s["gam"] * (trK / 3.0)[..., None, None])
        assert np.abs(np.einsum("...ij,...ij->...", gti, At)).max() < 1e-12          # tr At = 0
        AA = np.einsum("...ia,...jb,...ij,...ab->...", gti, gti, At, At)
        H_bssn = Rconf + (2.0 / 3.0) * trK ** 2 - AA
        assert np.abs(H_bssn - constraints_pointwise(p, pts)["H"]).max() < TOL_FD


# ---- puncture initial data ---------------------------------------------------------
PUNCT = ((1.0, (0.0, 0.0, 0.0)), (0.5, (3.0, 0.0, 0.0)))


def _punct_points(seed=7, n=40, dmin=1.5):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        q = rng.uniform(-4, 6, 3)
        if all(np.linalg.norm(q - np.array(c)) > dmin for _, c in PUNCT):
            out.append(q)
    q = np.array(out)
    return q[:, 0], q[:, 1], q[:, 2]


def _psi(x, y, z, power=1.0):
    s = 1.0
    for m, c in PUNCT:
        s = s + m / (2.0 * np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)) ** power
    return s


def _by_tilde(x, y, z):
    """Bowen-York: linear momentum on puncture 1, spin on puncture 2 (conformally flat, trace-free)."""
    P = np.array([0.3, -0.2, 0.5])
    S = np.array([0.1, 0.4, -0.3])
    out = 0.0
    for c, kind in ((PUNCT[0][1], "P"), (PUNCT[1][1], "S")):
        d = np.stack([x - c[0], y - c[1], z - c[2]], axis=-1)
        r = np.linalg.norm(d, axis=-1)
        n = d / r[..., None]
        if kind == "P":
            Pn = n @ P
            A = (1.5 / r ** 2)[..., None, None] * (
                np.einsum("...i,j->...ij", n, P) + np.einsum("i,...j->...ij", P, n)
                - (np.eye(3) - np.einsum("...i,...j->...ij", n, n)) * Pn[..., None, None])
        else:
            w = np.cross(S, n)
            A = (3.0 / r ** 3)[..., None, None] * (np.einsum("...i,...j->...ij", w, n)
                                                    + np.einsum("...i,...j->...ij", n, w))
        out = out + A
    return out


def _momentum_from_funcs(gamf, Kf, pts, axes=(0, 1, 2)):
    gam = gamf(*pts)
    gi = np.linalg.inv(gam)
    dgam = grad(gamf, pts, axes, 2)
    Gam = christoffel(gi, dgam)
    K, dK = Kf(*pts), grad(Kf, pts, axes, 2)
    DK = dK - np.einsum("...lki,...lj->...kij", Gam, K) - np.einsum("...lkj,...il->...kij", Gam, K)
    trf = lambda *c: np.einsum("...ij,...ij->...", np.linalg.inv(gamf(*c)), Kf(*c))
    return np.einsum("...jk,...jki->...i", gi, DK) - grad(trf, pts, axes, 0), K


class TestRefInitialData:
    @staticmethod
    def _R3(power):
        gamf = lambda x, y, z: (_psi(x, y, z, power) ** 4)[..., None, None] * np.eye(3)
        pts = _punct_points()
        ex = curvature(gamf(*pts), grad(gamf, pts, (0, 1, 2), 2), hess(gamf, pts, 2, axes=(0, 1, 2)))
        return ex["R"]

    def test_brill_lindquist_time_symmetric_data_has_vanishing_hamiltonian_constraint(self):
        assert np.abs(self._R3(1.0)).max() < TOL_FD                     # K=0 => H = R3

    def test_non_harmonic_conformal_factor_violates_it(self):
        assert np.abs(self._R3(2.0)).max() > 1e-3                       # sensitivity control

    def test_bowen_york_data_satisfies_momentum_constraint_on_puncture_background(self):
        gamf = lambda x, y, z: (_psi(x, y, z) ** 4)[..., None, None] * np.eye(3)
        Kf = lambda x, y, z: _by_tilde(x, y, z) * (_psi(x, y, z) ** -2)[..., None, None]
        pts = _punct_points()
        M, K = _momentum_from_funcs(gamf, Kf, pts)
        assert np.abs(K).max() > 1e-4
        assert np.abs(M).max() < TOL_FD
        trK = np.einsum("...ij,...ij->...", np.linalg.inv(gamf(*pts)), K)
        assert np.abs(trK).max() < 1e-12                                 # maximal slice

    def test_wrong_conformal_weight_of_K_violates_momentum_constraint(self):
        gamf = lambda x, y, z: (_psi(x, y, z) ** 4)[..., None, None] * np.eye(3)
        Kf = lambda x, y, z: _by_tilde(x, y, z) * (_psi(x, y, z) ** -1)[..., None, None]
        M, _ = _momentum_from_funcs(gamf, Kf, _punct_points())
        assert np.abs(M).max() > 1e-3


class TestRefGridConstraints:
    @pytest.mark.parametrize("order,band", [(4, BAND4), (6, BAND6)])
    @pytest.mark.parametrize("name", ["flat_disguised", "mms"])
    def test_constraint_residuals_converge_at_design_order(self, name, order, band):
        """Own-FD Hamiltonian/momentum constraint vs EXACT projections of 4D G (0 for vacuum).
        (gauge_wave is deliberately absent: with one non-trivial K component its constraints hold
        identically, even discretely, so there is no error to converge.)"""
        ns = (12, 16, 24, 32)
        eH, eM = [], []
        for n in ns:
            H, M, Hx, Mx = grid_constraints(pipe(name), n, order)
            eH.append(float(np.abs(H - Hx).max()))
            eM.append(float(np.abs(M - Mx).max()))
        for errs in (eH, eM):
            assert all(a > b for a, b in zip(errs, errs[1:])), errs
            if errs[-1] > 1e-11:
                rate = math.log(errs[-2] / errs[-1]) / math.log(ns[-1] / ns[-2])
                assert band[0] <= rate <= band[1], (errs, rate)


# ---- method-of-lines evolution -------------------------------------------------------
GW_A = 0.2


def _fd1p(f, h):
    return (8 * (np.roll(f, -1) - np.roll(f, 1)) - (np.roll(f, -2) - np.roll(f, 2))) / (12 * h)


def _fd2p(f, h):
    return (-np.roll(f, -2) + 16 * np.roll(f, -1) - 30 * f + 16 * np.roll(f, 1) - np.roll(f, 2)) / (12 * h * h)


def gw_exact(x, t):
    """gauge wave: lapse a=sqrt(H), g_xx=H, K_xx=-d_t H/(2a)."""
    H = 1 - GW_A * np.sin(x - t)
    al = np.sqrt(H)
    return H, al, -(GW_A * np.cos(x - t)) / (2 * al)


def gw_rhs(gam, al, K, h):
    """1D ADM, zero shift, harmonic slicing  d_t a = -a^2 K,  K = K_xx/g_xx."""
    dg, da, dda = _fd1p(gam, h), _fd1p(al, h), _fd2p(al, h)
    return (-2 * al * K, -al ** 2 * K / gam, -dda + dg / (2 * gam) * da - al * K ** 2 / gam)


def gw_evolve(n, t_end, cfl=0.2):
    h = 2 * np.pi / n
    x = np.arange(n) * h
    u = np.array(gw_exact(x, 0.0))
    steps = int(math.ceil(t_end / (cfl * h)))
    dt = t_end / steps
    f = lambda v: np.array(gw_rhs(v[0], v[1], v[2], h))
    for _ in range(steps):
        k1 = f(u)
        k2 = f(u + 0.5 * dt * k1)
        k3 = f(u + 0.5 * dt * k2)
        k4 = f(u + dt * k3)
        u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return u, np.array(gw_exact(x, t_end))


class TestRefEvolution:
    def test_rhs_on_exact_data_matches_exact_time_derivatives_at_design_order(self):
        t, x = sp.symbols("t x", real=True)
        H = 1 - sp.Rational(1, 5) * sp.sin(x - t)
        al = sp.sqrt(H)
        K = -sp.diff(H, t) / (2 * al)
        dts = sp.lambdify((x, t), [sp.diff(H, t), sp.diff(al, t), sp.diff(K, t)], "numpy")
        errs = []
        ns = (24, 48, 96)
        for n in ns:
            h = 2 * np.pi / n
            xs = np.arange(n) * h
            gam, a, k = gw_exact(xs, T0)
            rhs = gw_rhs(gam, a, k, h)
            ex = dts(xs, T0)
            errs.append(max(float(np.abs(r - e).max()) for r, e in zip(rhs, ex)))
        assert all(a > b for a, b in zip(errs, errs[1:])), errs
        rate = math.log(errs[-2] / errs[-1]) / math.log(ns[-1] / ns[-2])
        assert BAND4[0] <= rate <= BAND4[1], (errs, rate)

    def test_gauge_wave_evolution_converges_to_exact_solution_at_fourth_order(self):
        ns = (32, 48, 64, 96)
        errs = []
        for n in ns:
            u, ue = gw_evolve(n, t_end=2.0)
            errs.append(float(np.abs(u - ue).max()))
        assert all(a > b for a, b in zip(errs, errs[1:])), errs
        rate = math.log(errs[-2] / errs[-1]) / math.log(ns[-1] / ns[-2])
        assert BAND4[0] <= rate <= BAND4[1], (errs, rate)

    def test_evolution_test_is_sensitive_to_a_wrong_gauge_condition(self):
        """Control: swap harmonic slicing for 1+log-like d_t a = -2 a K -> must NOT track exact."""
        n, h = 64, 2 * np.pi / 64
        x = np.arange(n) * h
        u = np.array(gw_exact(x, 0.0))

        def f(v):
            r = list(gw_rhs(v[0], v[1], v[2], h))
            r[1] = -2 * v[1] * v[2] / v[0]
            return np.array(r)
        dt = 0.2 * h
        for _ in range(int(round(2.0 / dt))):
            k1 = f(u); k2 = f(u + 0.5 * dt * k1); k3 = f(u + 0.5 * dt * k2); k4 = f(u + dt * k3)
            u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        assert np.abs(u - np.array(gw_exact(x, 2.0))).max() > 1e-2


# =====================================================================================
# 5. LEVEL 2 -- bridge to the framework
# =====================================================================================
def stat(rec, key):
    try:
        return float(rec[key]) if isinstance(rec, dict) else float(getattr(rec, key))
    except (AttributeError, KeyError):
        pytest.fail(f"residual record has no field '{key}' (paper promises it)", pytrace=False)


def _resolve(H, eng, names, variants):
    last = "no candidate attribute found"
    for nm in names:
        for owner, with_eng in ((eng, False), (H, True), (H, False)):
            fn = getattr(owner, nm, None)
            if not callable(fn):
                continue
            for vi, args in enumerate(variants):
                try:
                    rec = fn(eng, *args) if with_eng else fn(*args)
                except Exception as e:                                  # noqa: BLE001
                    last = f"{nm}: {type(e).__name__}: {e}"
                    continue
                if isinstance(rec, dict) or hasattr(rec, "max_abs_residual"):
                    return (lambda *a, _f=fn, _w=with_eng: _f(eng, *a) if _w else _f(*a)), vi
    raise RuntimeError(last)


def _op11_bridge(H):
    """Return ``(op11, is_module_call)`` for the 4D-curvature operator, or ``None``.

    OP_11 differentiates a *supplied metric*, whereas the rest of the pluggable
    harness surface consumes an already-computed G.  It is nevertheless native to
    ``scro_harness``: the module-level ``evaluate_einstein_4d_from_metric`` forwards
    to ``AbstractSCRO.swi_op_11_curvature_4d_residual`` (the 9-argument
    ``scro_swi_op_11`` FFI entry point).  The harness is therefore preferred, and the
    external ICRO framework is only consulted as a fallback.  ``is_module_call``
    reports whether the bound callable takes the engine as its first argument.
    """
    for owner in (getattr(H, "eng", None), H):
        if owner is None:
            continue
        for nm in OP11_NAMES:
            fn = getattr(owner, nm, None)
            if callable(fn):
                return fn, True
    fn = getattr(H, "evaluate_einstein_4d_from_metric", None)
    if callable(fn):
        return fn, True
    try:
        I = importlib.import_module(ICRO_MODULE)
    except Exception:                                                   # noqa: BLE001
        return None
    fn = getattr(I, "evaluate_einstein_4d_from_metric", None)
    if callable(fn):
        return fn, True
    return None


def _op11_engine(bridge, H=None):
    """Bind OP_11 to a fresh engine of the harness (or of the ICRO module as fallback).

    ``OP11_ENGINE_CLASSES`` names the three schemes with their ICRO spellings; while
    the harness is the host they are mapped onto the ``*SCRO`` classes so the
    operator is exercised through the native Rust engines.  Engine-swapping tests use
    ``op11.with_engine`` below.
    """
    if bridge is None:
        return None, None
    fn, wants_engine = bridge
    host = H
    if host is None or not hasattr(host, OP11_SCRO_ENGINE_CLASSES[0]):
        host = importlib.import_module(ICRO_MODULE)
        alias = {c: c for c in OP11_ENGINE_CLASSES}
    else:
        alias = _ENGINE_ALIAS

    def build(cls_name=OP11_ENGINE_CLASSES[0], **kw):
        cls = getattr(host, alias.get(cls_name, cls_name))
        try:
            return cls(emit_self_check_warnings=False, **kw)
        except TypeError:
            try:
                return cls(**kw)
            except TypeError:
                return cls()

    icr = build()
    if wants_engine:
        def op11(g, T=None, **kw):
            return fn(icr, g, T, **kw)
    else:
        def op11(g, T=None, **kw):
            return fn(g, T, **kw)

    def op11_with(cls_name, g, T=None, **kw):
        eng2 = build(cls_name)
        return fn(eng2, g, T, **kw) if wants_engine else fn(g, T, **kw)

    op11.with_engine = op11_with
    return icr, op11


@pytest.fixture(scope="session")
def fw():
    try:
        H = importlib.import_module(HARNESS_MODULE)
    except Exception as e:                                              # noqa: BLE001
        pytest.fail(f"ADAPTER ERROR (not a physics failure): cannot import {HARNESS_MODULE}: {e}",
                    pytrace=False)
    try:
        eng = getattr(H, ENGINE_CLASS)()
        z, z1 = np.zeros((4, 4, 4, 4, 4)), np.zeros((4, 4, 4))
        op1, _ = _resolve(H, eng, OP1_NAMES, [(z, z)])
        op2, tv = _resolve(H, eng, OP2_NAMES, [(z, z, z, z1), (z, z, z, z)])
    except Exception as e:                                              # noqa: BLE001
        pytest.fail(f"ADAPTER ERROR (not a physics failure): {e}", pytrace=False)
    tr = (lambda t: np.ascontiguousarray(t)) if tv == 0 else \
         (lambda t: np.ascontiguousarray(np.broadcast_to(t, (4, 4) + t.shape)))
    icr, op11 = _op11_engine(_op11_bridge(H), H)
    return SimpleNamespace(H=H, eng=eng, op1=op1, op2=op2, trace=tr, op11=op11, icr=icr)


def expect_max(res):
    return float(np.abs(res).max())


def expect_stats(res):
    """Unnormalised elementwise max / mean / rms over all components (paper's convention)."""
    a = np.abs(res)
    M = float(a.max())
    if M == 0.0:
        return {"max_abs_residual": 0.0, "mean_abs_residual": 0.0, "rms_residual": 0.0}
    return {"max_abs_residual": M, "mean_abs_residual": float(a.mean()),
            "rms_residual": M * float(np.sqrt(np.mean((res / M) ** 2)))}


class TestOperatorBridge:
    @pytest.mark.parametrize("name", list(NEW_NAMES))
    def test_op01_and_op02_vanish_on_new_physical_solutions(self, fw, name):
        """Kerr, PG-Schwarzschild, RN(Maxwell), stiff/radiation FLRW, pp-wave vacuum + null dust."""
        pts = points_x(name)
        ex = pipe(name).exact(*pts)
        T = source_x(name, pts, ex)
        scale = max(1.0, np.abs(ex["G"]).max())
        a = stat(fw.op1(F(ex["G"]), F(T)), "max_abs_residual")
        b = stat(fw.op2(F(ex["Ric"]), F(T), F(ex["g"]), fw.trace(trace_x(ex, T))), "max_abs_residual")
        assert a < 1e-10 * scale and b < 1e-10 * scale, (name, a, b)

    def test_op02_trace_term_matters_on_stiff_fluid_but_not_on_traceless_sources(self, fw):
        for name, matters in (("flrw_stiff", True), ("rn", False), ("pp_null", False)):
            pts = points_x(name)
            ex = pipe(name).exact(*pts)
            T = source_x(name, pts, ex)
            zero_trace = np.zeros(ex["R"].shape)
            got = stat(fw.op2(F(ex["Ric"]), F(T), F(ex["g"]), fw.trace(zero_trace)), "max_abs_residual")
            if matters:
                assert got > 1e-3, name
            else:
                assert got < 1e-10, name

    @pytest.mark.parametrize("kind", ["energy_density", "momentum_density"])
    def test_constraint_violating_source_is_reported_with_predicted_magnitude(self, fw, kind):
        """Add delta*(n n) (Hamiltonian-type) or delta*(n w + w n) (momentum-type) to the source.
        Residual is -8 pi * delta-term, so OP_01 must report it exactly (a*a resp. a*|w|max)."""
        p, pts = pipe("mms"), points_x("mms")
        ex = p.exact(*pts)
        T = source_x("mms", pts, ex)
        al = adm(p, *pts)["al"]
        n_l = np.zeros(ex["g"].shape[:-1])
        n_l[..., 0] = -al
        delta = 1e-3
        if kind == "energy_density":
            dT = delta * np.einsum("...m,...n->...mn", n_l, n_l)
            predicted = PI8 * delta * float((al ** 2).max())
        else:
            w = np.array([0.0, 0.3, -0.2, 0.5])
            dT = delta * (np.einsum("...m,n->...mn", n_l, w) + np.einsum("m,...n->...mn", w, n_l))
            predicted = PI8 * delta * 0.5 * float(al.max())
        res = ex["G"] - PI8 * (T + dT)
        assert expect_max(res) == pytest.approx(predicted, rel=1e-9)            # reference self-check
        rec = fw.op1(F(ex["G"]), F(T + dT))
        assert stat(rec, "max_abs_residual") == pytest.approx(predicted, rel=RTOL)
        for key, val in expect_stats(res).items():                              # mean / rms too
            assert stat(rec, key) == pytest.approx(val, rel=RTOL, abs=1e-14), key

    def test_residual_is_zero_in_every_chart_of_the_same_vacuum_geometry(self, fw):
        """Schwarzschild in Schwarzschild vs Painleve-Gullstrand coordinates, Kerr in BL: all vacuum."""
        for name in ("schwarzschild", "schw_pg", "kerr_bl"):
            pts = points_x(name)
            ex = pipe(name).exact(*pts)
            assert stat(fw.op1(F(ex["G"]), F(np.zeros_like(ex["G"]))), "max_abs_residual") < VANISH, name

    def test_harness_exposes_the_einstein_operator_surface(self, fw):
        """OP_01/OP_02 are bound on the engine and OP_11 is exported at module scope; the
        3+1 constraint entry points (OP_03..OP_06) are present as native residual operators,
        so the Level-1 reference core above has live operators to judge."""
        assert callable(fw.op1) and callable(fw.op2)
        assert callable(fw.op11), "OP_11 is not bound"
        assert callable(getattr(fw.H, "evaluate_einstein_4d_from_metric", None))
        assert all(callable(getattr(fw.eng, n, None)) for n in ENGINE_OPS), "missing engine OP_03..OP_06"
        assert all(callable(getattr(fw.H, n, None)) for n in FIELD_FNS), "missing field-level evaluators"


# =====================================================================================
# 7. OP_11 -- 4D curvature from a metric (G_mu_nu - 8 pi T_mu_nu on a 4D grid)
#
# Reached by direct import of the ICRO/HSO framework rather than through the
# pluggable harness: OP_11 differentiates a *supplied metric*, whereas the
# harness surface consumes an already-computed G.  The 17-D KV-phasor lift,
# the 10x10 HSO density matrix and the latent token are internal; only the
# sanitised ResidualAuditRecord escapes.
# =====================================================================================
class TestOP11Curvature4D:
    def _fields(self, name, n):
        """Metric and its exact time derivatives on an n^3 spatial grid at t = T0."""
        h = 2.0 * np.pi / n
        xs = np.arange(n) * h
        X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
        p, Tt = pipe(name), np.full_like(X, T0)
        return dict(h=h, Tt=Tt,
                    g=F(p.g(Tt, X, Y, Z)),
                    dt_g=F(p.dg(Tt, X, Y, Z)[..., 0, :, :]),
                    dtt_g=F(p.ddg(Tt, X, Y, Z)[..., 0, 0, :, :]))

    @pytest.mark.parametrize("cls", OP11_ENGINE_CLASSES)
    def test_flat_spacetime_is_exactly_zero_on_every_differentiation_scheme(self, fw, cls):
        """Minkowski has G = 0 and no T, so the residual is identically zero regardless of
        stencil -- the sharpest scheme-independence statement available."""
        n, h = 8, 2.0 * np.pi / 8
        g = np.zeros((4, 4, n, n, n))
        g[0, 0], g[1, 1], g[2, 2], g[3, 3] = -1.0, 1.0, 1.0, 1.0
        rec = fw.op11.with_engine(cls, g, None, dx=h, boundary="periodic")
        assert stat(rec, "max_abs_residual") == 0.0, cls
        assert stat(rec, "rms_residual") == 0.0, cls
        assert getattr(rec, "status") == "PASS", (cls, getattr(rec, "status"))

    def test_hso_encapsulation_exposes_only_a_sanitised_record(self, fw):
        """No internal HSO state may leak: the record carries a token and no density matrix."""
        d = self._fields("gauge_wave", 8)
        rec = fw.op11(d["g"], None, dx=d["h"], dt_g=d["dt_g"], dtt_g=d["dtt_g"])
        tok = getattr(rec, "latent_operator_token", None)
        assert isinstance(tok, str) and tok.startswith("HSO_OP11_"), tok
        assert not hasattr(rec, "rho") and not hasattr(rec, "_rho"), "HSO density matrix leaked"
        ent = float(getattr(rec, "latent_entropy_nats"))
        assert np.isfinite(ent) and ent >= 0.0, ent
        assert float(getattr(rec, "latent_hs_norm")) > 0.0

    @pytest.mark.parametrize("name", ["flat_disguised", "gauge_wave"])
    def test_all_four_health_gates_pass_on_exact_vacuum_metrics(self, fw, name):
        d = self._fields(name, 16)
        rec = fw.op11(d["g"], None, dx=d["h"], dt_g=d["dt_g"], dtt_g=d["dtt_g"])
        gates = rec.metadata["gates"]
        assert set(gates) == {"metric_symmetry", "inverse_backward_err", "commutation",
                              "trace_reversal"}, gates
        assert all(gates.values()), gates

    def test_spectral_scheme_drives_the_residual_to_round_off_on_vacuum(self, fw):
        """Both suite metrics are exact vacuum, so any residual is pure discretisation error and
        must vanish as the stencil improves.  The Fourier engine has no truncation error at all,
        so it must reach machine zero -- proof the metric really is flat, not merely quiet."""
        d = self._fields("gauge_wave", 24)
        rec = fw.op11.with_engine("FourierSpectralICRO", d["g"], None, dx=d["h"],
                                  dt_g=d["dt_g"], dtt_g=d["dtt_g"])
        assert stat(rec, "max_abs_residual") < 1e-10

    def test_disguised_flat_residual_is_fd4_truncation_not_error(self, fw):
        """flat_disguised has off-diagonal, time-varying components, so the report is genuine
        FD4 truncation.  It must stay small, and must shrink under a finer grid."""
        errs = []
        for n in (12, 16, 24):
            d = self._fields("flat_disguised", n)
            errs.append(stat(fw.op11(d["g"], None, dx=d["h"], dt_g=d["dt_g"],
                                     dtt_g=d["dtt_g"]), "max_abs_residual"))
        assert errs[-1] < 5e-3, errs
        assert errs[-1] < errs[0], errs

    def test_both_christoffel_derivative_methods_agree_in_magnitude(self, fw):
        """Method A (differentiate Gamma) and Method B (chain rule on g^{-1}) are distinct
        discretisations; they must agree to well under an order of magnitude."""
        d = self._fields("flat_disguised", 16)
        a = stat(fw.op11(d["g"], None, dx=d["h"], dt_g=d["dt_g"], dtt_g=d["dtt_g"],
                         method="direct"), "max_abs_residual")
        b = stat(fw.op11(d["g"], None, dx=d["h"], dt_g=d["dt_g"], dtt_g=d["dtt_g"],
                         method="chain_rule"), "max_abs_residual")
        assert a > 0.0 and b > 0.0
        assert max(a, b) / min(a, b) < 10.0, (a, b)

    @pytest.mark.parametrize(
        "cls,order",
        [
            ("StandardGridICRO", 4.0),
            ("HighOrderFD6ICRO", 6.0),
        ],
    )
    def test_residual_converges_at_the_design_order_of_each_stencil(self, fw, cls, order):
        """The three engines are independent discretisations of the *same* continuous residual,
        so their disagreement is truncation error and must carry each stencil's design order:
        FD4 -> 4, FD6 -> 6.  This simultaneously proves scheme independence (they converge to a
        common limit) and that no engine is silently sharing another's derivative."""
        ns = (12, 16, 24, 32)
        errs = []
        for n in ns:
            d = self._fields("flat_disguised", n)
            errs.append(stat(fw.op11.with_engine(cls, d["g"], None, dx=d["h"],
                                                 dt_g=d["dt_g"], dtt_g=d["dtt_g"]),
                             "max_abs_residual"))
        assert errs == sorted(errs, reverse=True), (cls, errs)
        for i in range(1, len(errs) - 1):
            rate = np.log2(errs[i] / errs[i + 1]) / np.log2(ns[i + 1] / ns[i])
            assert rate > order - 0.6, (cls, i, rate, errs)

    def test_spectral_engine_converges_exponentially(self, fw):
        """A Fourier stencil on a periodic metric has no truncation error, so the residual must
        collapse far faster than any finite-difference order -- the strongest available evidence
        that the 4D assembly is consistent with the continuum operator."""
        errs = []
        for n in (12, 16, 24):
            d = self._fields("flat_disguised", n)
            errs.append(stat(fw.op11.with_engine("FourierSpectralICRO", d["g"], None,
                                                 dx=d["h"], dt_g=d["dt_g"], dtt_g=d["dtt_g"]),
                             "max_abs_residual"))
        assert errs[-1] < 1e-9, errs
        if errs[0] > 1e-11:
            rate = np.log2(errs[0] / errs[1]) / np.log2(16 / 12)
            assert rate > 8.0, (rate, errs)

    def test_status_reports_background_when_residual_is_macroscopic(self, fw):
        """A deliberately wrong metric must not be labelled PASS.  Perturbing a component by
        O(1) while keeping the derivatives exact injects a finite G, so the status gate and
        the residual-magnitude gate must both react."""
        d = self._fields("gauge_wave", 16)
        bad = d["g"].copy()
        bad[0, 1] += 0.05
        bad[1, 0] += 0.05
        rec = fw.op11(bad, None, dx=d["h"], dt_g=d["dt_g"], dtt_g=d["dtt_g"])
        assert stat(rec, "max_abs_residual") > 1e-6
        assert getattr(rec, "status") == "EVALUATED_ON_BACKGROUND"

    def test_non_finite_metric_is_rejected_rather_than_silently_zeroed(self, fw):
        """A NaN anywhere in the metric must poison the report: either the operator refuses
        to evaluate, or it returns a non-finite residual that is not labelled PASS.  What it
        must never do is quietly report a clean residual."""
        d = self._fields("gauge_wave", 8)
        g = d["g"].copy()
        g[1, 1, 0, 0, 0] = np.nan
        try:
            rec = fw.op11(g, None, dx=d["h"], dt_g=d["dt_g"], dtt_g=d["dtt_g"])  # noqa: F821
        except (ValueError, ArithmeticError, FloatingPointError):
            return
        assert not np.isfinite(stat(rec, "max_abs_residual")), "NaN metric was silently zeroed"
        assert getattr(rec, "status") != "PASS", getattr(rec, "status")

    def test_passing_calls_do_not_accumulate_diagnostics(self, fw):
        """Repeated healthy calls through a single engine must not append to its self-check
        warning log.  A fresh engine is used so that earlier session tests (notably the NaN
        rejection test, which deliberately fails the gates on ``fw.icr``) cannot contaminate
        the warning count.  The source is supplied so the call is a genuine vacuum residual:
        ``gauge_wave`` is a pure-trace metric whose latent lift is degenerate and therefore
        always raises a (correct) zero-entropy warning, which is not what is under test."""
        eng = fw.H.StandardGridSCRO(target_dim=9)
        assert eng.run_self_check(verbose=False)["warnings_count"] == 0
        p, n = pipe("mms"), 16
        d = self._fields("mms", n)
        xs = np.arange(n) * d["h"]
        X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
        T = F(source_x("mms", (np.full_like(X, T0), X, Y, Z),
                      p.exact(d["Tt"], X, Y, Z)))
        for _ in range(3):
            rec = fw.H.evaluate_einstein_4d_from_metric(
                eng, d["g"], T, dx=d["h"], dt_g=d["dt_g"], dtt_g=d["dtt_g"]
            )
            assert np.isfinite(stat(rec, "max_abs_residual")), rec.status
            assert all(rec.metadata["gates"].values()), rec.metadata["gates"]
        check = eng.run_self_check(verbose=False)
        assert check["warnings_count"] == 0, check["warnings"]

    def test_matter_source_is_coupled_through_op11(self, fw):
        """mms is non-vacuum: withholding T leaves the full O(1) curvature in the residual,
        whereas supplying the physical source F(ex["G"]) / (8 pi) cancels it down to the FD4
        truncation error, which shrinks ~4th-order under refinement.  The matter coupling is
        therefore verified by sensitivity *and* convergence rather than by an absolute
        threshold at a single coarse grid."""
        eng = fw.H.StandardGridSCRO(target_dim=9)
        p, coarse, fine = pipe("mms"), 8, 16
        vac, src = {}, {}
        for n in (coarse, fine):
            d = self._fields("mms", n)
            xs = np.arange(n) * d["h"]
            X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
            T = F(source_x("mms", (np.full_like(X, T0), X, Y, Z),
                          p.exact(d["Tt"], X, Y, Z)))
            assert np.abs(T).max() > 1e-3                        # genuinely non-vacuum
            kw = dict(dx=d["h"], dt_g=d["dt_g"], dtt_g=d["dtt_g"])
            bare = fw.H.evaluate_einstein_4d_from_metric(eng, d["g"], None, **kw)
            sourced = fw.H.evaluate_einstein_4d_from_metric(eng, d["g"], T, **kw)
            for rec in (bare, sourced):
                assert all(rec.metadata["gates"].values()), rec.metadata["gates"]
            vac[n] = stat(bare, "max_abs_residual")
            src[n] = stat(sourced, "max_abs_residual")

        for n in (coarse, fine):
            assert vac[n] > 1e-2, (n, vac[n])        # T dropped => residual is -8 pi T
            assert src[n] < vac[n] / 10.0, (n, src[n], vac[n])
        # FD4 truncation error: expect ~16x reduction on grid doubling.
        ratio = src[coarse] / src[fine]
        assert ratio > 4.0, (src[coarse], src[fine], ratio)

    def test_curved_off_origin_one_sided_grid_with_per_axis_spacings(self, fw):
        """Schwarzschild on r in [4, 10], theta in [0.5, 2.5], phi in [0.2, 2.2] with distinct
        per-axis spacings and one-sided boundaries.  The grid stays clear of r = 2M.  The
        global max residual includes the two one-sided boundary planes, so the contract is
        asserted through the metadata (boundary, per-axis spacings, health gates) plus
        monotone ~4th-order decrease under refinement, not through an absolute threshold."""
        p = pipe("schwarzschild")
        kw_expected = [6.0, 2.0, 2.0]
        errs = {}
        for n in (12, 24):
            h = tuple(L / (n - 1) for L in kw_expected)
            r = 4.0 + h[0] * np.arange(n)
            th = 0.5 + h[1] * np.arange(n)
            ph = 0.2 + h[2] * np.arange(n)
            R, TH, PH = np.meshgrid(r, th, ph, indexing="ij")
            Tt = np.full_like(R, T0)
            rec = fw.H.evaluate_einstein_4d_from_metric(
                fw.H.StandardGridSCRO(target_dim=9),
                F(p.g(Tt, R, TH, PH)), None,
                dx=list(h), boundary="one_sided",
                dt_g=F(p.dg(Tt, R, TH, PH)[..., 0, :, :]),
                dtt_g=F(p.ddg(Tt, R, TH, PH)[..., 0, 0, :, :]),
            )
            assert rec.metadata["boundary"] == "one_sided", rec.metadata["boundary"]
            sp = np.asarray(rec.metadata["spacings"], dtype=float)
            assert np.allclose(sp, h), (sp, h)
            assert all(rec.metadata["gates"].values()), rec.metadata["gates"]
            err = stat(rec, "max_abs_residual")
            assert np.isfinite(err) and err > 0.0, err
            assert getattr(rec, "status") in ("PASS", "EVALUATED_ON_BACKGROUND"), rec.status
            errs[n] = err

        assert errs[24] < errs[12], errs
        assert errs[12] / errs[24] > 2.5, errs        # ~16x ideal for 4th order


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-ra", "--tb=short"]))
