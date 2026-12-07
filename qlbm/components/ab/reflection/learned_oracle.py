"""Lattice-aware adapter for compiled geometry membership predicates."""

from logging import Logger, getLogger
from time import perf_counter_ns

from qiskit import QuantumCircuit
from typing_extensions import override

from qlbm.components.base import LBMPrimitive
from qlbm.lattice.geometry.oracle import GeometryOracle
from qlbm.lattice.lattices.ab_lattice import ABLattice
from qlbm.tools.exceptions import CircuitException


class ABLearnedGeometryOracle(LBMPrimitive):
    """Adapt a compiled membership predicate to lattice owned registers.

    Uses ABLattice workspace accessors and boundary validation.
    The constructor mirrors upstream's logging and eager circuit creation.
    """

    def __init__(
        self,
        lattice: ABLattice,
        oracle: GeometryOracle,
        target_obstacle_index: int = 0,
        additional_control_qubits: tuple[int, ...] = (),
        logger: Logger = getLogger("qlbm"),
    ) -> None:
        super().__init__(logger)
        self.lattice = lattice
        self.oracle = oracle
        self.target_obstacle_index = target_obstacle_index
        self.additional_control_qubits = additional_control_qubits
        self.logger.info(f"Creating circuit {str(self)}...")
        start = perf_counter_ns()
        self.circuit = self.create_circuit()
        self.logger.info(
            f"Creating circuit {str(self)} took {perf_counter_ns() - start} (ns)"
        )

    @override
    def create_circuit(self) -> QuantumCircuit:
        """Append the predicate on validated lattice owned registers."""
        if tuple(self.oracle.grid_bits) != tuple(
            len(self.lattice.grid_index(d)) for d in range(self.lattice.num_dims)
        ):
            raise CircuitException("Oracle and lattice grid widths differ.")
        circuit = self.lattice.circuit.copy_empty_like()
        self.oracle.append(
            circuit,
            [self.lattice.grid_index(d) for d in range(self.lattice.num_dims)],
            self.lattice.ancillae_obstacle_index(self.target_obstacle_index)[0],
            self.lattice.ancillae_oracle_index(),
            self.additional_control_qubits,
        )
        return circuit

    @override
    def __str__(self) -> str:
        return f"[Primitive ABLearnedGeometryOracle with lattice {self.lattice}]"
