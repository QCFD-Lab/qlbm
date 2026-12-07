"""Classical tree geometry learning."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from qlbm.components.common.oracles import (
    RectangleUnionOracle,
)

from .base import GeometryModel


def tree_positive_rectangles(
    tree, grid_bits: Tuple[int, int], class_labels=None
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Integer rectangles of the leaves of a fitted sklearn tree that predict the positive class."""
    t = tree.tree_
    classes = list(tree.classes_) if class_labels is None else list(class_labels)
    rects = []

    def recurse(node, bounds):
        if t.children_left[node] == -1:
            cls = classes[int(np.argmax(t.value[node][0]))]
            if bool(cls):
                (xl, xh), (yl, yh) = bounds
                if xl <= xh and yl <= yh:
                    rects.append(((xl, xh), (yl, yh)))
            return
        f = int(t.feature[node])
        thr = int(np.floor(t.threshold[node]))
        left = [list(b) for b in bounds]
        right = [list(b) for b in bounds]
        left[f][1] = min(left[f][1], thr)
        right[f][0] = max(right[f][0], thr + 1)
        recurse(t.children_left[node], [tuple(b) for b in left])
        recurse(t.children_right[node], [tuple(b) for b in right])

    recurse(0, [(0, 2 ** grid_bits[0] - 1), (0, 2 ** grid_bits[1] - 1)])
    return rects


class DecisionTreeModel(GeometryModel):
    """CART decision tree on integer coordinates; positive leaves become rectangles."""

    family = "Decision tree"

    def __init__(
        self,
        max_depth: int | None = None,
        max_leaf_nodes: int | None = None,
        min_samples_leaf: int = 1,
        ccp_alpha: float = 0.0,
        random_state: int = 0,
    ):
        super().__init__()
        self.params = dict(
            max_depth=max_depth,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            ccp_alpha=ccp_alpha,
            random_state=random_state,
        )

    def _fit(self, dataset):
        from sklearn.tree import DecisionTreeClassifier

        self.tree = DecisionTreeClassifier(**self.params)
        self.tree.fit(dataset.coords, dataset.labels, sample_weight=dataset.weights)

    def _compile(self):
        return RectangleUnionOracle(
            tree_positive_rectangles(self.tree, self.grid_bits), self.grid_bits
        )

    def label(self):
        """Label with depth/leaves."""
        p = self.params
        return f"DT(depth={p['max_depth']}, leaves={p['max_leaf_nodes']})"
