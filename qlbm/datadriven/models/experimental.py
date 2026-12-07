import numpy as np

from qlbm.datadriven.dataset import GeometryDataset

from .active import suggest_boundary_samples as suggest_boundary_samples
from .binarized import BinarizedNetworkModel
from .neural import SignedDistanceModel
from .oblique import ObliqueTreeModel
from .sparse import SparsePolynomialModel


def fit_sparse_polynomial(
    dataset: GeometryDataset, max_terms: int = 6, coefficient_bits: int = 8
) -> SparsePolynomialModel:
    """Fit a bounded support integer polynomial with reversible compilation."""
    return SparsePolynomialModel(max_terms, coefficient_bits).fit(dataset)


def fit_oblique_tree(
    dataset: GeometryDataset, max_depth: int = 4, coefficient_bits: int = 6
) -> ObliqueTreeModel:
    """Fit integer oblique splits and compile with depth bounded workspace."""
    return ObliqueTreeModel(max_depth, coefficient_bits).fit(dataset)


def fit_signed_distance_teacher(
    dataset: GeometryDataset,
    random_state: int = 0,
    *,
    signed_distances: np.ndarray | None = None,
    **training_options,
) -> SignedDistanceModel:
    """Train a distance teacher and distill its sign to an explicit oracle.

    Supply positive inside distances for sparse data. Complete masks can instead
    provide periodic raster cell center surrogate distances. Inspect the returned
    model's ``fit_report_`` to distinguish teacher error from distillation error.
    """
    return SignedDistanceModel(random_state=random_state, **training_options).fit(
        dataset, signed_distances=signed_distances
    )


def fit_binarized_network(
    dataset: GeometryDataset,
    hidden_width: int = 4,
    random_state: int = 0,
    **training_options,
) -> BinarizedNetworkModel:
    """Train and compile binary weights/activations with integer thresholds."""
    return BinarizedNetworkModel(
        hidden_width=hidden_width, random_state=random_state, **training_options
    ).fit(dataset)
