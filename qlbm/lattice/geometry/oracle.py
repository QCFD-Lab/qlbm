"""Model-independent clean reversible geometry membership interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister


class GeometryOracle(ABC):
    """Base class for reversible oracles compiled from learned models.

    Attributes
    ----------
    grid_bits : Tuple[int, ...]
        Number of grid qubits per dimension.
    name : str
        Identifier of the compiler.
    """

    grid_bits: Tuple[int, ...]
    name: str = "oracle"

    @property
    @abstractmethod
    def num_work_qubits(self) -> int:
        """Number of clean work qubits required by :meth:`append`."""

    @abstractmethod
    def evaluate(self, coords: np.ndarray) -> np.ndarray:
        """The Boolean function computed by the circuit at integer coordinates of shape ``(M, d)``."""

    @abstractmethod
    def append(
        self,
        qc: QuantumCircuit,
        grid_qubits: Sequence[Sequence[int]],
        target: int,
        work: Sequence[int],
        controls: Sequence[int] = (),
    ) -> None:
        """Append the oracle to ``qc``.

        Parameters
        ----------
        qc : QuantumCircuit
            Circuit to append to.
        grid_qubits : Sequence[Sequence[int]]
            Little endian qubit indices of every grid dimension.
        target : int
            Qubit that is toggled when the (controlled) point is inside the learned solid.
        work : Sequence[int]
            At least :attr:`num_work_qubits` clean qubits, returned clean.
        controls : Sequence[int]
            Additional control qubits.
        """

    def validate_layout(self, qc, grid_qubits, target, work, controls=()) -> None:
        """Reject inconsistent widths, insufficient work and aliased registers."""
        if tuple(map(len, grid_qubits)) != tuple(self.grid_bits):
            raise ValueError("Oracle grid register widths do not match.")
        if len(work) < self.num_work_qubits:
            raise ValueError("Insufficient clean workspace for the oracle.")
        indices = (
            [q for dim in grid_qubits for q in dim]
            + [target]
            + list(work)
            + list(controls)
        )
        if any(
            not isinstance(q, (int, np.integer)) or q < 0 or q >= qc.num_qubits
            for q in indices
        ):
            raise ValueError("Qubit indices must be valid circuit positions.")
        if len(indices) != len(set(indices)):
            raise ValueError("Grid, target, work and controls must be disjoint.")

    def validate_coordinates(self, coords: np.ndarray) -> np.ndarray:
        """Validate discrete coordinate queries without implicit truncation."""
        coords = np.asarray(coords)
        if (
            coords.ndim != 2
            or coords.shape[1] != len(self.grid_bits)
            or not np.issubdtype(coords.dtype, np.integer)
        ):
            raise ValueError(
                "Coordinates must be an integer array of shape (M, dimensions)."
            )
        if (coords < 0).any() or any(
            (coords[:, d] >= 2**n).any() for d, n in enumerate(self.grid_bits)
        ):
            raise ValueError("Coordinate query lies outside the oracle grid.")
        return coords

    @staticmethod
    def validate_grid_bits(grid_bits: Sequence[int]) -> None:
        """Require positive integer widths compatible with integer coordinates."""
        if not 1 <= len(grid_bits) <= 3 or sum(grid_bits) > 62:
            raise ValueError("Oracles support 1-3 dimensions and at most 62 grid bits.")
        if not grid_bits or any(
            not isinstance(n, (int, np.integer)) or n < 1 or n > 30 for n in grid_bits
        ):
            raise ValueError("Grid widths must be integers in [1, 30].")

    def estimated_cx(self, num_controls: int = 0) -> float:
        """Estimated CX count of one oracle application (without transpilation)."""
        return float("nan")

    def mask(self) -> np.ndarray:
        """The learned solid indicator on the full grid, shaped ``(2**nx, 2**ny)``."""
        if sum(self.grid_bits) > 22:
            raise ValueError(
                "Full grid masks are limited to 2**22 points, query coordinates instead."
            )
        axes = [np.arange(2**n) for n in self.grid_bits]
        mesh = np.meshgrid(*axes, indexing="ij")
        coords = np.stack([m.ravel() for m in mesh], axis=1)
        return self.evaluate(coords).reshape([2**n for n in self.grid_bits])

    def standalone_circuit(self, num_controls: int = 0) -> QuantumCircuit:
        """A self contained circuit with registers ``g_x, g_y, c, t, w`` for drawing and costing."""
        grid_regs = [
            QuantumRegister(n, f"g_{'xyz'[d]}") for d, n in enumerate(self.grid_bits)
        ]
        regs: List[QuantumRegister] = list(grid_regs)
        ctrl = QuantumRegister(num_controls, "c") if num_controls else None
        if ctrl is not None:
            regs.append(ctrl)
        tgt = QuantumRegister(1, "t")
        regs.append(tgt)
        work = (
            QuantumRegister(self.num_work_qubits, "w") if self.num_work_qubits else None
        )
        if work is not None:
            regs.append(work)
        qc = QuantumCircuit(*regs, name=self.name)
        grid_qubits = [[qc.find_bit(q).index for q in r] for r in grid_regs]
        self.append(
            qc,
            grid_qubits,
            qc.find_bit(tgt[0]).index,
            [qc.find_bit(q).index for q in work] if work is not None else [],
            [qc.find_bit(q).index for q in ctrl] if ctrl is not None else [],
        )
        return qc

    def summary(self) -> Dict:
        """Structural summary of the oracle."""
        return {"compiler": self.name, "work_qubits": self.num_work_qubits}
