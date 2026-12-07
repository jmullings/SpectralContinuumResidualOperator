"""Fixtures for the SCRO harness unit-test suite.

The harness (``scro_harness.py``) and the published binary (``libscro*``)
live one directory above this test package.  Everything here is black-box:
only the public Python surface of the harness is exercised, never any
``_hso_*`` state inside the binary.
"""
from __future__ import annotations

import json
import math
import importlib.util
import os
import sys

import numpy as np
import pytest

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRO_DIR = os.path.dirname(_TESTS_DIR)

if SCRO_DIR not in sys.path:
    sys.path.insert(0, SCRO_DIR)

def _load_harness():
    # Loaded by path because several suites ship their own ``conftest`` module
    # name; importing by name would resolve whichever one pytest saw first.
    spec = importlib.util.spec_from_file_location(
        "_scro_harness", os.path.join(SCRO_DIR, "scro_harness.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SCRO = _load_harness()

SHAPE_3D = (4, 4, 4)
DX = 0.1


# --------------------------------------------------------------------------- #
# library / engine fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def harness():
    """The harness module itself."""
    return SCRO


@pytest.fixture(scope="session")
def library():
    """The loaded FFI library handle."""
    return SCRO._lib()


@pytest.fixture
def engine():
    """A fresh FD4 engine on a small grid for each test."""
    return SCRO.StandardGridSCRO(dx=DX, target_dim=9)


@pytest.fixture(params=["fd4", "fd6", "fourier"])
def any_engine(request):
    """Exercise every published discretisation scheme."""
    cls = {
        "fd4": SCRO.StandardGridSCRO,
        "fd6": SCRO.HighOrderFD6SCRO,
        "fourier": SCRO.FourierSpectralSCRO,
    }[request.param]
    return cls(dx=DX, target_dim=9)


# --------------------------------------------------------------------------- #
# array builders (independent of the validation package, so the suite stands alone)
# --------------------------------------------------------------------------- #
def zeros(prefix=(), shape=SHAPE_3D):
    return np.zeros(tuple(prefix) + shape, dtype=np.float64)


def ones(prefix=(), shape=SHAPE_3D):
    return np.ones(tuple(prefix) + shape, dtype=np.float64)


def symmetric_index(rank, n=4):
    """All index tuples of a symmetric rank-``rank`` tensor in ``n`` dimensions."""
    if rank == 1:
        return [(i,) for i in range(n)]
    if rank == 2:
        return [(i, j) for i in range(n) for j in range(i, n)]
    if rank == 3:
        return [(i, j, k) for i in range(n) for j in range(i, n) for k in range(j, n)]
    if rank == 4:
        return [
            (i, j, k, l)
            for i in range(n)
            for j in range(i, n)
            for k in range(j, n)
            for l in range(k, n)
        ]
    raise ValueError(rank)


def flat_metric(shape=SHAPE_3D):
    """A flat 4-D metric: identity at every grid point."""
    g = np.zeros((4, 4) + tuple(shape), dtype=np.float64)
    for mu in range(4):
        g[mu, mu] = 1.0
    return g


def stack_of(values, rank, shape=SHAPE_3D):
    """Build a symmetric rank-``rank`` field with ``values(i...)`` per component."""
    n = 4
    out = np.zeros((len(symmetric_index(rank, n)),) + tuple(shape), dtype=np.float64)
    for slot, idx in enumerate(symmetric_index(rank, n)):
        out[slot] = values(idx)
    return out


def record_dict(record):
    """The record as a plain, JSON-round-trippable dict."""
    return json.loads(json.dumps(dict(record.__dict__), default=str))


def assert_finite(value):
    assert math.isfinite(float(value))
