"""Reversible rectangles geometry membership circuits."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple, cast

import numpy as np

from qlbm.components.common.boolean_synthesis import (
    Cube,
    cancel_pairs,
    esop_cost,
    mcx_cx_cost,
    range_cubes,
)
from qlbm.lattice.geometry.oracle import GeometryOracle as CompiledOracle

from .esop import _apply_cube, apply_esop

Interval = Tuple[int, int]
Rectangle = Tuple[Interval, Interval]


class RectangleUnionOracle(CompiledOracle):
    """XOR of axis aligned integer rectangles, sfor example, the positive leaves of a decision tree.

    For disjoint rectangles the XOR equals the union. Three realizations are compared
    with the CX cost model and the cheapest one is emitted:

    * ``flat`` - product cubes of the per dimension interval ESOPs directly on the target.
    * ``by-x`` / ``by-y`` - rectangles sharing an interval in one dimension are grouped. 
    The shared interval indicator and the XOR of the other intervals are computed into two 
    work qubits, combined with one controlled Toffoli and uncomputed. Single cube factors 
    are inlined as controls.
    """

    name = "rectangles"

    def __init__(
        self,
        rectangles: Sequence[Rectangle],
        grid_bits: Sequence[int],
        plan: str | None = None,
    ):
        if len(grid_bits) != 2:
            raise ValueError("RectangleUnionOracle currently supports 2D grids.")
        if plan not in (None, "flat", "by-x", "by-y"):
            raise ValueError(f"Unknown plan {plan}.")
        self.rectangles = cast(
            tuple[Rectangle, ...], tuple(tuple(map(tuple, r)) for r in rectangles)
        )
        for rect in self.rectangles:
            if len(rect) != 2 or any(
                len(iv) != 2
                or any(not isinstance(v, (int, np.integer)) for v in iv)
                or not 0 <= iv[0] <= iv[1] < 2**n
                for iv, n in zip(rect, grid_bits)
            ):
                raise ValueError(
                    "Rectangle bounds must be inclusive integers inside the grid."
                )
        self.validate_grid_bits(grid_bits)
        self.grid_bits = tuple(grid_bits)
        self.forced_plan = plan
        self._plans = {k: self._plan(k) for k in (0, 1)}

    @property
    def num_work_qubits(self) -> int:
        """Two work qubits for the grouped realizations."""
        return 2

    def evaluate(self, coords: np.ndarray) -> np.ndarray:
        """XOR of rectangle indicators, via a 2D XOR difference array over the grid."""
        coords = self.validate_coordinates(coords)
        if not hasattr(self, "_grid_mask"):
            nx, ny = 2 ** self.grid_bits[0], 2 ** self.grid_bits[1]
            diff = np.zeros((nx + 1, ny + 1), dtype=np.uint8)
            for (xl, xh), (yl, yh) in self.rectangles:
                for x, y in ((xl, yl), (xh + 1, yl), (xl, yh + 1), (xh + 1, yh + 1)):
                    diff[x, y] ^= 1
            acc = np.bitwise_xor.accumulate(
                np.bitwise_xor.accumulate(diff, axis=0), axis=1
            )
            self._grid_mask = acc[:nx, :ny].astype(bool)
        return self._grid_mask[coords[:, 0], coords[:, 1]]

    def _interval_cubes(self, interval: Interval, dim: int) -> List[Cube]:
        offset = 0 if dim == 0 else self.grid_bits[0]
        return range_cubes(interval[0], interval[1], self.grid_bits[dim], offset)

    def _flat_cubes(self) -> List[Cube]:
        cubes: List[Cube] = []
        for ix, iy in self.rectangles:
            for cx in self._interval_cubes(ix, 0):
                for cy in self._interval_cubes(iy, 1):
                    cubes.append(tuple(sorted(cx + cy)))
        return cancel_pairs(cubes)

    def _groups(self, key_dim: int) -> List[Tuple[List[Cube], List[Cube]]]:
        other = 1 - key_dim
        grouped: Dict[Interval, List[Interval]] = defaultdict(list)
        for rect in self.rectangles:
            grouped[rect[key_dim]].append(rect[other])
        groups = []
        for key_interval, others in grouped.items():
            key_cubes = self._interval_cubes(key_interval, key_dim)
            other_cubes = cancel_pairs(
                [c for iv in others for c in self._interval_cubes(iv, other)]
            )
            if other_cubes:
                groups.append((key_cubes, other_cubes))
        return groups

    @staticmethod
    def _group_cost(
        key_cubes: List[Cube], other_cubes: List[Cube], num_controls: int
    ) -> float:
        cost = 0.0
        inline = 0
        for cubes in (key_cubes, other_cubes):
            if len(cubes) == 1:
                inline += len(cubes[0])
            else:
                cost += 2 * esop_cost(cubes)
                inline += 1
        return cost + mcx_cx_cost(inline + num_controls)

    def _plan(self, num_controls: int) -> Tuple[str, float]:
        options = {"flat": esop_cost(self._flat_cubes(), num_controls)}
        for key_dim, label in ((0, "by-x"), (1, "by-y")):
            options[label] = sum(
                self._group_cost(k, o, num_controls) for k, o in self._groups(key_dim)
            )
        best = self.forced_plan or min(options, key=options.get)  # type: ignore[arg-type]
        return best, options[best]

    def estimated_cx(self, num_controls: int = 0) -> float:
        """Cost of the selected realization."""
        return (
            self._plans[num_controls][1]
            if num_controls in self._plans
            else self._plan(num_controls)[1]
        )

    def append(self, qc, grid_qubits, target, work, controls=()):
        """Append the cheapest realization."""
        self.validate_layout(qc, grid_qubits, target, work, controls)
        var_qubits = [q for dim in grid_qubits for q in dim]
        plan = (
            self._plans[len(controls)][0]
            if len(controls) <= 1
            else self._plan(len(controls))[0]
        )
        if plan == "flat":
            apply_esop(qc, self._flat_cubes(), var_qubits, target, controls)
            return
        key_dim = 0 if plan == "by-x" else 1
        for group_index, (key_cubes, other_cubes) in enumerate(self._groups(key_dim)):
            factors = (key_cubes, other_cubes)
            inline_cube: List[Tuple[int, int]] = []
            computed: List[Tuple[List[Cube], int]] = []
            for f, cubes in enumerate(factors):
                if len(cubes) == 1:
                    inline_cube.extend(cubes[0])
                else:
                    computed.append((cubes, work[f]))
            for cubes, w in computed:
                apply_esop(qc, cubes, var_qubits, w)
            # Combine: inline literals as grid controls, computed factors and external controls as |1> controls.
            _apply_cube(
                qc,
                tuple(sorted(inline_cube)),
                var_qubits,
                target,
                [w for _, w in computed] + list(controls),
            )
            for cubes, w in reversed(computed):
                apply_esop(qc, cubes, var_qubits, w)

    def summary(self) -> Dict:
        """Number of rectangles and selected plan."""
        return {
            **super().summary(),
            "rectangles": len(self.rectangles),
            "plan": self._plans[0][0],
        }


class DisjointRectangleOracle(RectangleUnionOracle):
    """Union of pairwise disjoint inclusive rectangles; reject ambiguous overlap."""

    def __init__(self, rectangles, grid_bits, plan=None):
        super().__init__(rectangles, grid_bits, plan)
        for i, a in enumerate(self.rectangles):
            for b in self.rectangles[i + 1 :]:
                if all(max(x[0], y[0]) <= min(x[1], y[1]) for x, y in zip(a, b)):
                    raise ValueError("Union rectangles must be pairwise disjoint.")
