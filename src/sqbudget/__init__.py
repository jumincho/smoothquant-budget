"""SmoothQuant W8A8 for OPT, plus a budget of finer INT8 scales spent where they help most.

The standard-library modules (:mod:`~sqbudget.budget`, :mod:`~sqbudget.stats`,
:mod:`~sqbudget.data`, :mod:`~sqbudget.methods`, :mod:`~sqbudget.records` and
:mod:`~sqbudget.findings`) import without PyTorch. :mod:`~sqbudget.opt`,
:mod:`~sqbudget.quant` and :mod:`~sqbudget.ranking` need the ``model`` extra, and
:mod:`~sqbudget.int8` needs the ``int8`` extra and a CUDA GPU.
"""

from ._version import __version__
from .budget import Budget, Geometry, ranked_layout, uniform_layout
from .methods import METHODS, GroupSetting, plan
from .stats import Comparison, compare

__all__ = [
    "METHODS",
    "Budget",
    "Comparison",
    "Geometry",
    "GroupSetting",
    "__version__",
    "compare",
    "plan",
    "ranked_layout",
    "uniform_layout",
]
