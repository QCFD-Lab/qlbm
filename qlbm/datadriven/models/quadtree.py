"""Classical quadtree geometry learning."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from qlbm.components.common.boolean_synthesis import (
    Cube,
    best_grid_cover,
)
from qlbm.components.common.oracles import (
    ESOPOracle,
)

from .base import GeometryModel


def _nearest_label_prior(w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
    """Label every grid point by its nearest sampled neighbor (Euclidean)."""
    from scipy.ndimage import distance_transform_edt

    sampled = (w0 + w1) > 0
    if sampled.all():
        return w1 > w0
    _, (ix, iy) = distance_transform_edt(~sampled, return_indices=True)
    lab = w1 > w0
    return lab[ix, iy]


def coarsen_weights(
    w: np.ndarray, grid_bits: Tuple[int, int], res_bits: Tuple[int, int]
) -> np.ndarray:
    """Sum weights over dyadic blocks to a ``2**rx x 2**ry`` grid."""
    fx = 2 ** (grid_bits[0] - res_bits[0])
    fy = 2 ** (grid_bits[1] - res_bits[1])
    return w.reshape(2 ** res_bits[0], fx, 2 ** res_bits[1], fy).sum(axis=(1, 3))


def lift_cubes(
    cubes: Sequence[Cube], grid_bits: Tuple[int, int], res_bits: Tuple[int, int]
) -> List[Cube]:
    """Map cubes over a coarse grid's variables to the top bits of the full grid."""
    rx, ry = res_bits
    nx, ny = grid_bits
    out = []
    for cube in cubes:
        mapped = []
        for var, val in cube:
            if var < rx:
                mapped.append((var + (nx - rx), val))
            else:
                mapped.append((nx + (var - rx) + (ny - ry), val))
        out.append(tuple(sorted(mapped)))
    return out


class QuadtreeModel(GeometryModel):
    r"""Minimum circuit quadtree: a cost regularized XOR cover learned by dynamic programming.

    Minimizes weighted training error :math:`+\;\lambda\cdot` (estimated CX count) exactly over
    dyadic XOR covers of the grid, trying four variable orders. Unsampled grid points
    receive the label of their nearest sample with a small ``prior_weight``.

    Parameters
    ----------
    lam : float
        Cost weight: misclassified sample weight per CX gate. ``1e-6`` yields exact covers.
    resolution_bits : Tuple[int, int] | None
        Optional coarser resolution of the cover (limits cube depth).
    prior_weight : float
        Weight of the nearest neighbor label prior at unsampled points (0 disables it).
    """

    family = "Quadtree (MCQ)"

    def __init__(
        self,
        lam: float = 1e-6,
        resolution_bits: Tuple[int, int] | None = None,
        prior_weight: float = 1e-3,
        *,
        exact: bool = False,
    ):
        super().__init__()
        self.exact = exact
        self.lam = lam
        self.resolution_bits = resolution_bits
        self.prior_weight = prior_weight

    def _fit(self, dataset):
        w0, w1 = dataset.weight_grids()
        if self.prior_weight > 0:
            sampled = (w0 + w1) > 0
            if dataset.certified_dont_care is not None:
                sampled = sampled | dataset.certified_dont_care
            prior = _nearest_label_prior(w0, w1)
            w1 = w1 + np.where(~sampled & prior, self.prior_weight, 0.0)
            w0 = w0 + np.where(~sampled & ~prior, self.prior_weight, 0.0)
        res = self.resolution_bits or dataset.grid_bits
        if tuple(res) != tuple(dataset.grid_bits):
            w0 = coarsen_weights(w0, dataset.grid_bits, res)
            w1 = coarsen_weights(w1, dataset.grid_bits, res)
        self.cover = best_grid_cover(w0, w1, lam=self.lam, exact=self.exact)
        self.res_bits = tuple(res)

    def _compile(self):
        cubes = self.cover.cubes
        if self.res_bits != tuple(self.grid_bits):
            cubes = lift_cubes(cubes, self.grid_bits, self.res_bits)  # type: ignore[arg-type]
        return ESOPOracle(cubes, self.grid_bits)

    def label(self):
        """Label with lambda and resolution."""
        res = "" if self.resolution_bits is None else f", res={self.resolution_bits}"
        return f"MCQ(lam={self.lam:g}{res})"
