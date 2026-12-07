"""Connect probly uncertainty estimates with shapiq cooperative games."""

import sys
import types

try:
    import shapiq.tree.conversion.cext  # noqa: F401
except ImportError:
    _cext_stub = types.ModuleType("shapiq.tree.conversion.cext")
    _cext_stub.create_edge_tree_arrays = None  # type: ignore[attr-defined]
    sys.modules["shapiq.tree.conversion.cext"] = _cext_stub

from .probly_adapter import ProblyModelWrapper
from .games import ProblyImageGame
from .explainer import ProblyImageExplainer

__all__ = ["ProblyModelWrapper", "ProblyImageGame", "ProblyImageExplainer"]
