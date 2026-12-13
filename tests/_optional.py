"""Import an optional dependency, or skip the tests that need it.

With ``SQBUDGET_REQUIRE_EXTRAS=1`` (set in the CI job that installs PyTorch) a missing package
fails the run instead, so the model tests cannot be skipped by accident.
"""

from __future__ import annotations

import importlib
import os
from types import ModuleType

import pytest


def require(name: str) -> ModuleType:
    if os.environ.get("SQBUDGET_REQUIRE_EXTRAS") == "1":
        return importlib.import_module(name)
    module: ModuleType = pytest.importorskip(name)
    return module
