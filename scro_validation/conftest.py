"""Session-scoped fixtures for the SCRO binary validation suites."""
from __future__ import annotations

import ctypes

import pytest

from . import SCRO, library


@pytest.fixture(scope="session")
def lib() -> ctypes.CDLL:
    return library()


@pytest.fixture()
def engine() -> SCRO.AbstractSCRO:
    return SCRO.StandardGridSCRO(dx=0.1, target_dim=9)
