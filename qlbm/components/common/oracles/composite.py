"""Reversible composite geometry membership circuits."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from qlbm.components.common.boolean_synthesis import (
    Cube,
    cancel_pairs,
    esop_cost,
    evaluate_esop,
)
from qlbm.lattice.geometry.oracle import GeometryOracle as CompiledOracle

from .esop import apply_esop


class CompositeOracle(CompiledOracle):
    """Boolean function of the outputs of several suboracles.

    The suboracles write hidden bits :math:`h_j`, an ESOP over the hidden bits toggles the
    target, and the hidden bits are uncomputed by re-applying the suboracles. Work
    qubits of the suboracles are shared because they are returned clean.
    """

    name = "composite"

    def __init__(
        self,
        members: Sequence[CompiledOracle],
        output_cubes: Sequence[Cube],
        label: str = "composite",
    ):
        if not members or len({tuple(m.grid_bits) for m in members}) != 1:
            raise ValueError(
                "Composite members must be nonempty and share grid widths."
            )
        self.members = tuple(members)
        self.output_cubes = tuple(cancel_pairs(list(output_cubes)))
        for cube in self.output_cubes:
            if any(
                v < 0 or v >= len(members) or bit not in (0, 1) for v, bit in cube
            ) or len({v for v, _ in cube}) != len(cube):
                raise ValueError(
                    "Output cubes contain invalid or duplicate hidden variables."
                )
        self.grid_bits = self.members[0].grid_bits
        self.name = label

    @property
    def num_work_qubits(self) -> int:
        """Hidden bits plus the largest member workspace."""
        return len(self.members) + max(m.num_work_qubits for m in self.members)

    def hidden(self, coords: np.ndarray) -> np.ndarray:
        """Hidden bits of shape ``(M, k)``."""
        return np.stack([m.evaluate(coords) for m in self.members], axis=1)

    def evaluate(self, coords: np.ndarray) -> np.ndarray:
        """Output ESOP of the hidden bits."""
        coords = self.validate_coordinates(coords)
        return evaluate_esop(self.output_cubes, self.hidden(coords))

    def _used_members(self) -> List[int]:
        used = sorted({v for cube in self.output_cubes for v, _ in cube})
        return used

    def append(self, qc, grid_qubits, target, work, controls=()):
        """Compute hidden bits, apply the output ESOP, uncompute."""
        self.validate_layout(qc, grid_qubits, target, work, controls)
        k = len(self.members)
        hidden = list(work[:k])
        shared = list(work[k:])
        used = self._used_members()
        for j in used:
            self.members[j].append(qc, grid_qubits, hidden[j], shared)
        apply_esop(qc, self.output_cubes, hidden, target, controls)
        for j in reversed(used):
            self.members[j].append(qc, grid_qubits, hidden[j], shared)

    def estimated_cx(self, num_controls: int = 0) -> float:
        """Twice the member costs plus the output ESOP."""
        used = self._used_members()
        return 2 * sum(self.members[j].estimated_cx(0) for j in used) + esop_cost(
            self.output_cubes, num_controls
        )

    def summary(self) -> Dict:
        """Member summaries and output ESOP size."""
        return {
            **super().summary(),
            "members": len(self.members),
            "output_cubes": len(self.output_cubes),
        }
