"""Reversible threshold geometry membership circuits."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from qlbm.components.common.boolean_synthesis import (
    mcx_cx_cost,
)
from qlbm.components.common.polynomial_arithmetic import (
    IntPolynomial,
    fourier_accumulator,
    polynomial_range_bound,
    signed_register_width,
)
from qlbm.lattice.geometry.oracle import GeometryOracle as CompiledOracle


class PolynomialThresholdOracle(CompiledOracle):
    r"""Oracle for :math:`f(\boldsymbol{x}) = [p(\boldsymbol{x}) \geq 0]` with an integer polynomial of degree at most 2.

    The accumulator holds :math:`-p - 1` in two's complement. Its sign qubit is copied
    to the target with a (multi-)controlled X and the accumulator is uncomputed.

    Parameters
    ----------
    poly : IntPolynomial
        The decision polynomial (possibly with :class:`qiskit.circuit.Parameter` coefficients).
    grid_bits : Sequence[int]
        Grid qubits per dimension.
    acc_bits : int | None
        Accumulator width. Inferred from the polynomial if ``None``, must be given for parametric polynomials.
    wraparound : bool
        If ``True`` (and ``acc_bits`` is inferred), the accumulator is shrunk below the overflow free width
        as long as the sign qubit of :math:`(-p-1) \bmod 2^m` still equals :math:`[p \geq 0]` on *every*
        grid point, i.e., checked exhaustively. The decision function on the grid is unchanged.
    """

    name = "threshold"

    def __init__(
        self,
        poly: IntPolynomial,
        grid_bits: Sequence[int],
        acc_bits: int | None = None,
        wraparound: bool = True,
    ):
        if poly.num_dims != len(grid_bits):
            raise ValueError("Polynomial and grid dimensions must match.")
        self.poly = poly
        self.validate_grid_bits(grid_bits)
        self.grid_bits = tuple(grid_bits)
        self._q = poly.negated_minus_one()
        if acc_bits is None:
            if poly.is_parametric:
                raise ValueError(
                    "acc_bits must be provided for parametric polynomials."
                )
            lo, hi = polynomial_range_bound(self._q, self.grid_bits)
            acc_bits = signed_register_width([lo, hi])
            if wraparound and int(np.prod([2**n for n in self.grid_bits])) <= 2**22:
                acc_bits = self._minimal_wraparound_width(acc_bits)
        if not isinstance(acc_bits, (int, np.integer)) or acc_bits < 1 or acc_bits > 62:
            raise ValueError("Accumulator width must be an integer in [1, 62].")
        self.acc_bits = int(acc_bits)
        if not poly.is_parametric and not self._sign_bit_matches(self.acc_bits):
            raise ValueError(
                f"An accumulator of {self.acc_bits} qubits does not reproduce the decision function on the grid."
            )
        self.use_temp = len(self._quadratic_keys()) > 0
        self._block, self.stats = fourier_accumulator(
            self._q, self.grid_bits, self.acc_bits, use_temp=self.use_temp
        )

    def _grid_q(self) -> np.ndarray:
        axes = [np.arange(2**n) for n in self.grid_bits]
        mesh = np.meshgrid(*axes, indexing="ij")
        coords = np.stack([m.ravel() for m in mesh], axis=1)
        return self._q.evaluate(coords)

    def _sign_bit_matches(self, m: int) -> bool:
        if int(np.prod([2**n for n in self.grid_bits])) > 2**22:
            lo, hi = polynomial_range_bound(self._q, self.grid_bits)
            return -(2 ** (m - 1)) <= lo and hi <= 2 ** (m - 1) - 1
        q = self._grid_q()
        return bool(
            np.array_equal(((q % 2**m) >> (m - 1)) & 1, (q < 0).astype(np.int64))
        )

    def _minimal_wraparound_width(self, m: int) -> int:
        while m > 2 and self._sign_bit_matches(m - 1):
            m -= 1
        return m

    def _quadratic_keys(self):
        from qlbm.components.common.polynomial_arithmetic import bit_expansion

        return [k for k in bit_expansion(self._q, self.grid_bits) if len(k) == 2]

    @property
    def num_work_qubits(self) -> int:
        """Accumulator qubits plus an optional temporary qubit."""
        return self.acc_bits + (1 if self.use_temp else 0)

    def evaluate(self, coords: np.ndarray) -> np.ndarray:
        """``p(coords) >= 0``."""
        coords = self.validate_coordinates(coords)
        return self.poly.evaluate(coords) >= 0

    def append(self, qc, grid_qubits, target, work, controls=()):
        """Compute, copy the sign qubit, uncompute."""
        self.validate_layout(qc, grid_qubits, target, work, controls)
        grid = [q for dim in grid_qubits for q in dim]
        block_qubits = grid + list(work[: self.num_work_qubits])
        sign = work[self.acc_bits - 1]
        qc.compose(self._block, qubits=block_qubits, inplace=True)
        if controls:
            qc.mcx([sign] + list(controls), target)
        else:
            qc.cx(sign, target)
        qc.compose(self._block.inverse(), qubits=block_qubits, inplace=True)

    def assign_parameters(self, values: Dict) -> "PolynomialThresholdOracle":
        """Numeric oracle with the same accumulator width for parametric polynomials."""
        return PolynomialThresholdOracle(
            self.poly.bind(values), self.grid_bits, self.acc_bits
        )

    def estimated_cx(self, num_controls: int = 0) -> float:
        """Estimated CX count of compute + copy + uncompute."""
        m = self.acc_bits
        qft_cx = 2 * (m * (m - 1) // 2) + 3 * (m // 2)
        block = (
            qft_cx
            + 2 * self.stats.num_cphase
            + 6 * self.stats.num_ccphase
            + 6 * self.stats.num_toffoli
        )
        return 2 * block + mcx_cx_cost(1 + num_controls)

    def summary(self) -> Dict:
        """Accumulator width and gate statistics."""
        return {
            **super().summary(),
            "polynomial": str(self.poly),
            "acc_bits": self.acc_bits,
            "cphase": self.stats.num_cphase,
            "ccphase": self.stats.num_ccphase,
            "toffoli": self.stats.num_toffoli,
        }
