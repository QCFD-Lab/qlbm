"""Classical base geometry learning."""

from __future__ import annotations

from abc import ABC, abstractmethod
from time import perf_counter
from typing import Dict, Self, Tuple

import numpy as np

from qlbm.components.common.oracles import (
    CompiledOracle,
)
from qlbm.datadriven.dataset import GeometryDataset


class GeometryModel(ABC):
    """Base class for learnable geometry models.

    Attributes
    ----------
    family : str
        Display name of the model family.
    fit_time : float
        Wall-clock training time in seconds.
    compile_time : float
        Wall-clock oracle synthesis time in seconds.
    """

    family: str = "model"

    def __init__(self) -> None:
        self._oracle: CompiledOracle | None = None
        self.grid_bits: Tuple[int, int] = (0, 0)
        self.fit_time = float("nan")
        self.compile_time = float("nan")

    def fit(self, dataset: GeometryDataset) -> Self:
        """Train the model and synthesize its oracle."""
        self._oracle = None
        self._fitted = False
        self.fit_time = self.compile_time = float("nan")
        dataset.validate()
        self.grid_bits = dataset.grid_bits
        start = perf_counter()
        self._fit(dataset)
        self.fit_time = perf_counter() - start
        start = perf_counter()
        self._fitted = True
        try:
            self._oracle = self._compile()
        except Exception:
            self._fitted = False
            raise
        self.compile_time = perf_counter() - start
        return self

    @abstractmethod
    def _fit(self, dataset: GeometryDataset) -> None:
        """Model-specific training."""

    @abstractmethod
    def _compile(self) -> CompiledOracle:
        """Model-specific oracle synthesis."""

    @property
    def oracle(self) -> CompiledOracle:
        """The compiled oracle."""
        if self._oracle is None:
            raise RuntimeError("Call fit() first.")
        return self._oracle

    def compile(self) -> CompiledOracle:
        """Return the compiled hard predicate after a successful fit.

        Fitting also compiles for compatibility with existing research notebooks.
        No training is performed during quantum circuit construction.
        """
        return self.oracle

    def predict(self, coords: np.ndarray) -> np.ndarray:
        """Hard decision function (identical to the oracle's truth table)."""
        return self.oracle.evaluate(coords)

    def predict_mask(self) -> np.ndarray:
        """Learned solid indicator on the whole grid."""
        return self.oracle.mask()

    def label(self) -> str:
        """Short label including key hyperparameters."""
        return self.family

    def complexity(self) -> Dict:
        """Structural complexity of the learned model and oracle."""
        return {
            "model": self.label(),
            "family": self.family,
            **self.oracle.summary(),
            "estimated_cx": self.oracle.estimated_cx(0),
            "fit_time_s": self.fit_time,
            "compile_time_s": self.compile_time,
        }
