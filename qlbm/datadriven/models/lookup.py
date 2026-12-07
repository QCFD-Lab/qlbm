"""Classical lookup geometry learning."""

from __future__ import annotations

import numpy as np

from qlbm.components.common.oracles import (
    ESOPOracle,
)

from .base import GeometryModel


class LookupTableModel(GeometryModel):
    """Baseline that memorizes every solid labeled grid point as a minterm. No logic minimization."""

    family = "Look-up table"

    def _fit(self, dataset):
        w0, w1 = dataset.weight_grids()
        self.solid = w1 > w0

    def _compile(self):
        nx, ny = self.grid_bits
        cubes = []
        for x, y in zip(*np.nonzero(self.solid)):
            cubes.append(
                tuple(
                    [(i, int((x >> i) & 1)) for i in range(nx)]
                    + [(nx + i, int((y >> i) & 1)) for i in range(ny)]
                )
            )
        return ESOPOracle(cubes, self.grid_bits)

    def label(self):
        """Label."""
        return "LUT"
