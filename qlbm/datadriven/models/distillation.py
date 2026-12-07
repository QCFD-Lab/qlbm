"""Classical distillation geometry learning."""

from __future__ import annotations

import numpy as np

from qlbm.components.common.boolean_synthesis import (
    best_grid_cover,
)
from qlbm.components.common.oracles import (
    ESOPOracle,
)
from qlbm.datadriven.dataset import grid_coords
from qlbm.datadriven.geometry import relevance_mask

from ._utils import (
    normalized_features,
)
from .base import GeometryModel


class KernelSVMDistilledModel(GeometryModel):
    """RBF support vector machine distilled into a minimum circuit XOR cover.

    Kernel machines do not admit an efficient reversible realization. Their predictions
    are tabulated on the grid. That is, a classical pre-processing step. Irrelevant points 
    of the *predicted* geometry are marked as don't-cares, and the table is synthesized 
    with :func:`.best_grid_cover`.
    """

    family = "Kernel SVM (distilled)"

    def __init__(
        self,
        C: float = 30.0,
        gamma: float | str = 8.0,
        lam: float = 1e-6,
        max_train: int = 4000,
        dont_care: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.C = C
        self.gamma = gamma
        self.lam = lam
        self.max_train = max_train
        self.dont_care = dont_care
        self.seed = seed

    def _fit(self, dataset):
        from sklearn.svm import SVC

        rng = np.random.default_rng(self.seed)
        idx = np.arange(len(dataset))
        if len(idx) > self.max_train:
            idx = rng.choice(
                idx,
                size=self.max_train,
                replace=False,
                p=dataset.weights / dataset.weights.sum(),
            )
        u = normalized_features(dataset.coords[idx], dataset.grid_bits, 1)
        self.svm = SVC(C=self.C, gamma=self.gamma, kernel="rbf")
        self.svm.fit(u, dataset.labels[idx], sample_weight=dataset.weights[idx])
        coords = grid_coords(dataset.grid_bits)
        teacher = self.svm.predict(
            normalized_features(coords, dataset.grid_bits, 1)
        ).astype(bool)
        teacher = teacher.reshape(2 ** dataset.grid_bits[0], 2 ** dataset.grid_bits[1])
        relevant = relevance_mask(teacher) if self.dont_care else np.ones_like(teacher)
        self.teacher_mask = teacher
        self.cover = best_grid_cover(
            (relevant & ~teacher).astype(float),
            (relevant & teacher).astype(float),
            lam=self.lam,
        )

    def _compile(self):
        return ESOPOracle(self.cover.cubes, self.grid_bits)

    def label(self):
        """Label with C."""
        return f"SVM-RBF(C={self.C:g})->MCQ"
