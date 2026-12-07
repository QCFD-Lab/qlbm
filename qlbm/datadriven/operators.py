"""Compatibility adapters delegating to the existing ABQLBM implementation.

Prefer ABLattice(boundary_oracles=...) and ABQLBM(use_agnostic_bcs=True).
Only one boundary type is currently supported, mixed regions require separate
interface and overlap validation.
"""

from collections.abc import Mapping
from logging import Logger, getLogger

from qlbm.components.ab.ab import ABQLBM
from qlbm.components.ab.encodings import ABEncodingType
from qlbm.components.ab.reflection import ABZoneAgnosticReflectionOperator
from qlbm.lattice.lattices.ab_lattice import ABLattice
from qlbm.lattice.spacetime.properties_base import LatticeDiscretization
from qlbm.tools.exceptions import LatticeException

from .oracles import CompiledOracle


def make_ab_lattice(
    nx_bits: int, ny_bits: int, logger: Logger = getLogger("qlbm")
) -> ABLattice:
    """Build a geometry free binary D2Q9 lattice."""
    return ABLattice(
        {
            "lattice": {
                "dim": {"x": 2**nx_bits, "y": 2**ny_bits},
                "velocities": "d2q9",
            },
            "geometry": [],
        },
        logger=logger,
    )


class DataDrivenABLayout:
    """Compatibility view of an immutable lattice owned oracle register layout."""

    def __init__(self, lattice: ABLattice, oracles: Mapping[str, CompiledOracle]):
        if (
            lattice.has_multiple_geometries()
            or any(lattice.shapes.values())
            or lattice.num_marker_qubits
            or lattice.has_accumulation_register()
        ):
            raise LatticeException(
                "Construct a geometry free lattice for learned boundaries."
            )
        if not oracles:
            raise LatticeException("At least one learned boundary oracle is required.")
        if (
            lattice.get_encoding() != ABEncodingType.AB
            or lattice.discretization != LatticeDiscretization.D2Q9
        ):
            raise LatticeException("Learned boundaries require D2Q9.")
        # Do not modify the caller's lattice after circuits may have been built.
        self.lattice = ABLattice(
            {
                "lattice": {
                    "dim": dict(
                        zip(("x", "y"), (n + 1 for n in lattice.num_gridpoints))
                    ),
                    "velocities": "d2q9",
                },
                "geometry": [],
            },
            boundary_oracles=oracles,
        )
        self.oracles = self.lattice.boundary_oracles
        self.grid_bits = tuple(len(self.lattice.grid_index(d)) for d in range(2))
        self.circuit = self.lattice.circuit
        self.sr_register = (
            self.lattice.ancilla_object_register[0] if "specular" in oracles else None
        )

    @property
    def num_qubits(self) -> int:
        """Total lattice circuit width."""
        return self.circuit.num_qubits

    def grid_qubits(self) -> list[list[int]]:
        """Little endian coordinate registers."""
        return [self.lattice.grid_index(d) for d in range(2)]

    def velocity_qubits(self) -> list[int]:
        """Binary velocity register."""
        return self.lattice.velocity_index()

    def lattice_qubits(self) -> list[int]:
        """All lattice qubits, including oracle work."""
        return list(range(self.num_qubits))

    def a_o(self) -> int:
        """Object flag."""
        return self.lattice.ancillae_obstacle_index(0)[0]

    def sr_qubits(self) -> list[int]:
        """Directional specular flags."""
        if self.sr_register is None:
            raise LatticeException("No specular flags in this lattice.")
        return self.lattice.ancillae_obstacle_index()[1:]

    def work_qubits(self) -> list[int]:
        """Clean oracle workspace."""
        return self.lattice.ancillae_oracle_index()

    def physical_qubits(self) -> list[int]:
        """Grid and velocity indices."""
        return self.lattice.grid_index() + self.velocity_qubits()

    def ancilla_qubits(self) -> list[int]:
        """All nonphysical qubits."""
        physical = set(self.physical_qubits())
        return [q for q in range(self.num_qubits) if q not in physical]

    def apply_oracle(self, qc, boundary, target, controls=()) -> None:
        """Delegate membership evaluation to the compiled oracle."""
        self.oracles[boundary].append(
            qc, self.grid_qubits(), target, self.work_qubits(), controls
        )


class DataDrivenZAReflectionOperator(ABZoneAgnosticReflectionOperator):
    """Compatibility name for the existing reflection operator with learned input."""

    def __init__(
        self, layout: DataDrivenABLayout, logger: Logger = getLogger("qlbm")
    ) -> None:
        self.layout = layout
        super().__init__(layout.lattice, logger=logger)


class DataDrivenABQLBM(ABQLBM):
    """Compatibility name for the existing ABQLBM with learned input."""

    def __init__(
        self, layout: DataDrivenABLayout, logger: Logger = getLogger("qlbm")
    ) -> None:
        self.layout = layout
        super().__init__(layout.lattice, use_agnostic_bcs=True, logger=logger)
