"""Reversible predicate trees with workspace reused between branches."""

from dataclasses import dataclass

import numpy as np

from qlbm.lattice.geometry.oracle import GeometryOracle

from .esop import apply_esop


@dataclass(frozen=True)
class PredicateTreeNode:
    """Either a Boolean leaf or a predicate with negative and positive children."""

    predicate: GeometryOracle | None = None
    negative: "PredicateTreeNode | None" = None
    positive: "PredicateTreeNode | None" = None
    value: bool | None = None


class PredicateTreeOracle(GeometryOracle):
    """Compute paths coherently and clean each split flag after its subtrees.

    One flag per depth and the maximum predicate workspace are sufficient.
    Leaf paths are mutually exclusive. Their target toggles therefore implement
    the tree's Boolean output exactly, including externally controlled calls.
    """

    name = "predicate-tree"

    def __init__(self, root: PredicateTreeNode, grid_bits):
        self.validate_grid_bits(grid_bits)
        self.grid_bits = tuple(grid_bits)
        self.root = root
        self.shared_work = 0

        def check(node):
            if not isinstance(node, PredicateTreeNode):
                raise ValueError("Tree children must be PredicateTreeNode objects.")
            if node.predicate is None:
                if (
                    not isinstance(node.value, (bool, np.bool_))
                    or node.negative is not None
                    or node.positive is not None
                ):
                    raise ValueError("A leaf must contain only a Boolean value.")
                return 0
            if (
                node.value is not None
                or tuple(node.predicate.grid_bits) != self.grid_bits
            ):
                raise ValueError(
                    "Split grids must match and splits cannot have leaf values."
                )
            self.shared_work = max(self.shared_work, node.predicate.num_work_qubits)
            return 1 + max(check(node.negative), check(node.positive))

        self.depth = check(root)

    @property
    def num_work_qubits(self):
        """Depth flags and shared clean predicate workspace."""
        return self.depth + self.shared_work

    def evaluate(self, coords):
        """Evaluate the tree independently of its circuit construction."""
        coords = self.validate_coordinates(coords)
        result = np.zeros(len(coords), dtype=bool)

        def visit(node, idx):
            if node.predicate is None:
                result[idx] = node.value
                return
            side = node.predicate.evaluate(coords[idx])
            visit(node.negative, idx[~side])
            visit(node.positive, idx[side])

        visit(self.root, np.arange(len(coords)))
        return result

    def append(self, qc, grid_qubits, target, work, controls=()):
        """Traverse positive and negative coherent paths, then uncompute flags."""
        self.validate_layout(qc, grid_qubits, target, work, controls)
        shared = work[self.depth :]

        def visit(node, depth, path):
            if node.predicate is None:
                if node.value:
                    apply_esop(qc, [()], [], target, path)
                return
            flag = work[depth]
            node.predicate.append(qc, grid_qubits, flag, shared)
            qc.x(flag)
            visit(node.negative, depth + 1, [*path, flag])
            qc.x(flag)
            visit(node.positive, depth + 1, [*path, flag])
            node.predicate.append(qc, grid_qubits, flag, shared)

        visit(self.root, 0, list(controls))

    def estimated_cx(self, num_controls=0):
        """Account for compute/uncompute and controlled leaf toggles."""
        from qlbm.components.common.boolean_synthesis import esop_cost

        def cost(node, depth):
            if node.predicate is None:
                return esop_cost([()], num_controls + depth) if node.value else 0
            return (
                2 * node.predicate.estimated_cx()
                + cost(node.negative, depth + 1)
                + cost(node.positive, depth + 1)
            )

        return float(cost(self.root, 0))
