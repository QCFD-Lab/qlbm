"""Classical models that compile into reversible membership oracles."""

from typing import Dict

from .active import suggest_boundary_samples
from .base import GeometryModel
from .binarized import BinarizedNetworkModel
from .distillation import KernelSVMDistilledModel
from .ensemble import RandomForestModel, ThresholdNetworkModel
from .lookup import LookupTableModel
from .neural import (
    AdaptiveDepthGeometryModel,
    HashGridGeometryModel,
    SignedDistanceModel,
    SirenGeometryModel,
)
from .oblique import ObliqueTreeModel
from .quadtree import QuadtreeModel
from .sparse import SparsePolynomialModel
from .threshold import PolynomialThresholdModel, reduce_by_gcd
from .tree import DecisionTreeModel

__all__ = [
    "SparsePolynomialModel",
    "ObliqueTreeModel",
    "BinarizedNetworkModel",
    "SignedDistanceModel",
    "SirenGeometryModel",
    "HashGridGeometryModel",
    "AdaptiveDepthGeometryModel",
    "suggest_boundary_samples",
    "GeometryModel",
    "DecisionTreeModel",
    "QuadtreeModel",
    "LookupTableModel",
    "PolynomialThresholdModel",
    "RandomForestModel",
    "ThresholdNetworkModel",
    "KernelSVMDistilledModel",
    "default_model_zoo",
    "reduce_by_gcd",
]


def default_model_zoo(n_hidden: int = 4) -> Dict[str, GeometryModel]:
    """A representative configuration of every model family."""
    return {
        "Decision tree": DecisionTreeModel(max_leaf_nodes=24),
        "Random forest": RandomForestModel(n_estimators=3, max_depth=6),
        "Quadtree (MCQ)": QuadtreeModel(lam=1e-6),
        "Polynomial threshold (LR)": PolynomialThresholdModel(degree=2, coef_bits=4),
        "Threshold neural network": ThresholdNetworkModel(
            n_hidden=n_hidden, features="linear", coef_bits=4
        ),
        "Kernel SVM (distilled)": KernelSVMDistilledModel(),
    }


def geometry_model_class(name: str):
    """Resolve short CLI/notebook model names without constructing or fitting them."""
    from .neural import NeuralGeometryModel

    models = {
        "tree": DecisionTreeModel,
        "forest": RandomForestModel,
        "quadtree": QuadtreeModel,
        "polynomial": PolynomialThresholdModel,
        "threshold_network": ThresholdNetworkModel,
        "svm": KernelSVMDistilledModel,
        "lookup": LookupTableModel,
        "sparse": SparsePolynomialModel,
        "oblique": ObliqueTreeModel,
        "binary": BinarizedNetworkModel,
        "distance": SignedDistanceModel,
        "siren": SirenGeometryModel,
        "hash": HashGridGeometryModel,
        "adaptive": AdaptiveDepthGeometryModel,
        "neuralnet": NeuralGeometryModel,
    }
    if name not in models:
        raise ValueError(f"Unknown model {name!r}; choose from {', '.join(models)}.")
    return models[name]


__all__.append("geometry_model_class")


def geometry_model_options(model_name: str, model_options: dict | None, seed: int) -> dict:
    """Apply reproducible workflow defaults, preserving explicit constructor options."""
    options = dict(model_options or {})
    # Seeds are exposed using each model's existing API, deterministic families need none.
    if model_name in (
        "tree",
        "forest",
        "binary",
        "distance",
        "siren",
        "hash",
        "adaptive",
        "neuralnet",
    ):
        options.setdefault("random_state", seed)
    elif model_name in ("svm", "threshold_network"):
        options.setdefault("seed", seed)
    if model_name == "quadtree":
        options.setdefault("exact", True)
    if model_name == "svm":
        options.setdefault("dont_care", False)
        options.setdefault("lam", 0.0)
    return options
