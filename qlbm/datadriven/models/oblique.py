"""Quantized oblique classification trees and direct reversible compilation."""

import numpy as np

from qlbm.components.common.oracles import PolynomialThresholdOracle
from qlbm.components.common.oracles.decision_tree import (
    PredicateTreeNode,
    PredicateTreeOracle,
)
from qlbm.components.common.polynomial_arithmetic import IntPolynomial

from ._validation import integer_option, observations
from .base import GeometryModel


class ObliqueTreeModel(GeometryModel):
    """Choose integer linear splits by weighted Gini reduction.

    Axis directions and a fitted logistic direction compete at each node.
    Routing during training uses the final integer split, so compilation cannot
    move a leaf boundary. ``max_depth`` also bounds coherent path workspace.
    """

    family = "Oblique tree"

    def __init__(
        self, max_depth: int = 4, coefficient_bits: int = 6, min_samples_leaf: int = 1
    ):
        super().__init__()
        self.max_depth = integer_option("max_depth", max_depth, 1, 8)
        self.coefficient_bits = integer_option(
            "coefficient_bits", coefficient_bits, 1, 12
        )
        self.min_samples_leaf = integer_option(
            "min_samples_leaf", min_samples_leaf, 1, 1_000_000
        )

    def _fit(self, dataset):
        from sklearn.linear_model import LogisticRegression

        coords, labels, weights = observations(dataset)
        self.training_coords_ = coords
        scales = np.maximum(np.array([2**n - 1 for n in self.grid_bits]), 1)

        def grow(idx, depth):
            x, y, w = coords[idx], labels[idx], weights[idx]
            majority = bool(w @ y > w.sum() / 2)
            if (
                depth == self.max_depth
                or np.unique(y).size == 1
                or len(idx) < 2 * self.min_samples_leaf
            ):
                return PredicateTreeNode(value=majority)
            directions = [np.array([1, 0]), np.array([0, 1])]
            clf = LogisticRegression(C=100, max_iter=1000).fit(
                x / scales, y, sample_weight=w / w.sum() * len(w)
            )
            raw = clf.coef_[0] / scales
            if np.max(np.abs(raw)) > 1e-14:
                for bits in range(1, self.coefficient_bits + 1):
                    directions.append(
                        np.rint(raw / np.max(np.abs(raw)) * (2**bits - 1)).astype(
                            np.int64
                        )
                    )
            best = None
            for direction in directions:
                v = x @ direction
                order = np.argsort(v, kind="stable")
                sv, sw, sy = v[order], w[order], y[order]
                cuts = np.flatnonzero(sv[1:] != sv[:-1]) + 1
                cuts = cuts[
                    (cuts >= self.min_samples_leaf)
                    & (len(v) - cuts >= self.min_samples_leaf)
                ]
                if not len(cuts):
                    continue
                cw, cp = np.cumsum(sw), np.cumsum(sw * sy)
                a, b = cw[cuts - 1], cp[cuts - 1]
                ra, rb = cw[-1] - a, cp[-1] - b
                impurity = 2 * (b * (1 - b / a) + rb * (1 - rb / ra))
                k = int(np.argmin(impurity))
                cut = cuts[k]
                tau = (int(sv[cut - 1]) + int(sv[cut])) // 2 + 1
                key = (round(float(impurity[k]), 14), int(np.abs(direction).sum()))
                if best is None or key < best[0]:
                    best = (key, direction.copy(), tau)
            if best is None:
                return PredicateTreeNode(value=majority)
            _, direction, tau = best
            side = x @ direction >= tau
            poly = IntPolynomial(
                {(0,): int(direction[0]), (1,): int(direction[1]), (): -tau}, 2
            )
            return PredicateTreeNode(
                PolynomialThresholdOracle(poly, self.grid_bits),
                grow(idx[~side], depth + 1),
                grow(idx[side], depth + 1),
            )

        self.root = grow(np.arange(len(coords)), 0)

    def _compile(self):
        return PredicateTreeOracle(self.root, self.grid_bits)
