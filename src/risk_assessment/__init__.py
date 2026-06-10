"""Risk Assessment for General Insurance.

A small machine-learning toolkit that trains a Random Forest on historical
policy data and scores new policies into risk tiers with recommended actions.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .data import create_sample_data
from .features import build_feature_matrix
from .scoring import recommend_actions

try:
    __version__ = version("risk-assessment-insurance")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.1.0"

__all__ = [
    "__version__",
    "build_feature_matrix",
    "create_sample_data",
    "recommend_actions",
]
