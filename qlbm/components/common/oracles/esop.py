"""Reversible esop geometry membership circuits."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np
from qiskit import QuantumCircuit

from qlbm.components.common.boolean_synthesis import (
    Cube,
    cancel_pairs,
    esop_cost,
)
from qlbm.lattice.geometry.oracle import GeometryOracle as CompiledOracle


def _apply_cube(
    qc: QuantumCircuit,
    cube: Cube,
    var_qubits: Sequence[int],
    target: int,
    controls: Sequence[int] = (),
) -> None:
    """Toggle ``target`` on the cube, additionally controlled on ``controls`` being ``|1>``."""
    ctrl = [var_qubits[v] for v, _ in cube] + list(controls)
    if not ctrl:
        qc.x(target)
        return
    state = sum(val << k for k, (_, val) in enumerate(cube)) + sum(
        1 << (len(cube) + k) for k in range(len(controls))
    )
    if len(ctrl) == 1:
        if state == 1:
            qc.cx(ctrl[0], target)
        else:
            qc.cx(ctrl[0], target, ctrl_state=0)
    else:
        qc.mcx(ctrl, target, ctrl_state=state)


def apply_esop(
    qc: QuantumCircuit,
    cubes: Sequence[Cube],
    var_qubits: Sequence[int],
    target: int,
    controls: Sequence[int] = (),
) -> None:
    """Apply an ESOP to ``target`` (see :func:`_apply_cube`)."""
    for cube in cubes:
        _apply_cube(qc, cube, var_qubits, target, controls)


class ESOPOracle(CompiledOracle):
    """Oracle realized as an exclusive sum of products over grid bits.

    Each cube is one multi controlled X gate on the target. Controls are appended to
    every gate, which is cheaper than compute-copy-uncompute for ESOPs.
    """

    name = "esop"

    def __init__(self, cubes: Sequence[Cube], grid_bits: Sequence[int]):
        cubes = list(cubes)
        for cube in cubes:
            if any(
                v < 0 or v >= sum(grid_bits) or bit not in (0, 1) for v, bit in cube
            ) or len({v for v, _ in cube}) != len(cube):
                raise ValueError(
                    "Cubes require unique valid variables and Boolean literals."
                )
        self.cubes = tuple(cancel_pairs(cubes))
        self.validate_grid_bits(grid_bits)
        self.grid_bits = tuple(grid_bits)

    @property
    def num_work_qubits(self) -> int:
        """ESOP oracles need no work qubits."""
        return 0

    def evaluate(self, coords: np.ndarray) -> np.ndarray:
        """Evaluate the ESOP.

        Cubes are grouped by their set of controlled variables. Within a group each point matches at most one
        distinct cube, so the group's contribution is a vectorized membership test.
        """
        coords = self.validate_coordinates(coords)
        offsets = np.concatenate([[0], np.cumsum(self.grid_bits)]).astype(int)
        index = np.zeros(len(coords), dtype=np.int64)
        for d in range(len(self.grid_bits)):
            index |= coords[:, d].astype(np.int64) << offsets[d]
        groups: Dict[int, List[int]] = defaultdict(list)
        for cube in self.cubes:
            mask = sum(1 << v for v, _ in cube)
            groups[mask].append(sum(val << v for v, val in cube))
        out = np.zeros(len(coords), dtype=bool)
        for mask, values in groups.items():
            out ^= np.isin(index & mask, np.asarray(values, dtype=np.int64))
        return out

    def append(self, qc, grid_qubits, target, work, controls=()):
        """Append one multi controlled X per cube."""
        self.validate_layout(qc, grid_qubits, target, work, controls)
        var_qubits = [q for dim in grid_qubits for q in dim]
        apply_esop(qc, self.cubes, var_qubits, target, controls)

    def estimated_cx(self, num_controls: int = 0) -> float:
        """Sum of MCX costs."""
        return esop_cost(self.cubes, num_controls)

    def summary(self) -> Dict:
        """Number of cubes and literals."""
        return {
            **super().summary(),
            "cubes": len(self.cubes),
            "literals": int(sum(len(c) for c in self.cubes)),
        }
