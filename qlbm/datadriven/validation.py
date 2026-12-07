"""Independent small grid oracle verification and boundary diagnostics."""

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector

from qlbm.lattice.geometry.oracle import GeometryOracle

from .metrics import classification_metrics, link_metrics

__all__ = ["classification_metrics", "link_metrics", "verify_oracle_basis"]


def verify_oracle_basis(
    oracle: GeometryOracle,
    expected: np.ndarray,
    num_controls: int = 1,
    *,
    max_qubits: int = 16,
    max_input_bits: int = 8,
) -> dict[str, float | int]:
    """Check every clean work input, including both target values and controls.

    Parameters
    ----------
    oracle : GeometryOracle
        Compiled Boolean membership predicate.
    expected : np.ndarray
        Independent Boolean truth grid, indexed by coordinate in x/y order.
        Do not derive this exclusively from the compiler being tested.
    num_controls : int
        Additional positive controls, enumerated exhaustively.
    max_qubits : int
        Memory guard for the complete statevector width.
    max_input_bits : int
        Work guard for exhaustive coordinate/control/target enumeration.

    Returns
    -------
    dict
        Phase sensitive maximum amplitude error and number of tested inputs.
        Comparing every column also checks coherent extension by linearity.
    """
    expected = np.asarray(expected)
    if expected.dtype != np.bool_ or expected.shape != tuple(
        2**n for n in oracle.grid_bits
    ):
        raise ValueError(
            "expected must be an independent Boolean grid of matching shape."
        )
    if not isinstance(num_controls, int) or num_controls < 0:
        raise ValueError("num_controls must be a nonnegative integer.")
    target = sum(oracle.grid_bits) + num_controls
    if target + 1 > max_input_bits:
        raise ValueError("Exhaustive verification exceeds the input-bit budget.")
    circuit = oracle.standalone_circuit(num_controls)
    if circuit.num_qubits > max_qubits:
        raise ValueError("Exhaustive verification exceeds the statevector budget.")
    circuit = transpile(
        circuit,
        basis_gates=["u", "cx"],
        optimization_level=0,
        qubits_initially_zero=False,
    )
    error = 0.0
    for index in range(2 ** (target + 1)):
        offset = 0
        coords = []
        for width in oracle.grid_bits:
            coords.append((index >> offset) & (2**width - 1))
            offset += width
        enabled = ((index >> offset) & (2**num_controls - 1)) == 2**num_controls - 1
        output_index = index ^ (int(expected[tuple(coords)] and enabled) << target)
        initial = np.zeros(2**circuit.num_qubits, dtype=complex)
        initial[index] = 1.0
        actual = Statevector(initial).evolve(circuit).data
        actual[output_index] -= 1.0
        error = max(error, float(np.max(np.abs(actual))))
    return {"tested_basis_states": 2 ** (target + 1), "max_amplitude_error": error}
