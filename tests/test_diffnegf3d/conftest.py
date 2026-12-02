"""Shared fixtures for the diffnegf3d test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "research" / "prototype_3d"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture
def rng():
    return np.random.default_rng(20261118)
