r"""Reversible integer arithmetic for threshold oracles.

Threshold classifiers (logistic regression on polynomial features, threshold
neural networks) decide :math:`f(\boldsymbol{x}) = [p(\boldsymbol{x}) \geq 0]`
for an integer polynomial :math:`p` of degree at most two in the grid coordinates.

We realize such decisions with a single Fourier basis accumulator of
:math:`m` qubits holding :math:`q = -p - 1` in two's complement, so that its most
significant qubit is exactly :math:`f`. Expanding the coordinates into their bits,

.. math::

    q(\boldsymbol{x}) = c_0 + \sum_v c_v b_v + \sum_{v < w} c_{vw} b_v b_w,

and adding a constant :math:`c` to the accumulator in the Fourier basis applies the
phase :math:`2\pi c\, 2^t / 2^m` to accumulator qubit :math:`t`. Linear bit terms become
controlled phases, bit products become doubly controlled phases (realized with one
temporary Toffoli target when cheaper), and rotations that are multiples of
:math:`2\pi` are dropped. No multiplier or copy registers are needed, in contrast to
the :class:`.YMonomial` oracle of :mod:`qlbm.components.ab.reflection`, and all
angles can be :class:`qiskit.circuit.Parameter` expressions so that the geometry can
be updated by rebinding parameters without resynthesizing the circuit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi
from numbers import Integral
from types import MappingProxyType
from typing import Dict, Iterable, List, Sequence, Tuple, TypeAlias

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterExpression
from qiskit.synthesis import synth_qft_full

Coefficient: TypeAlias = int | ParameterExpression
Monomial = Tuple[int, ...]
"""Sorted tuple of coordinate indices: ``()`` constant, ``(d,)`` linear, ``(d, e)`` quadratic."""


@dataclass
class IntPolynomial:
    """An integer polynomial of degree at most 2 in the grid coordinates.

    Attributes
    ----------
    terms : Dict[Monomial, Coefficient]
        Coefficients keyed by monomials, e.g. ``{(0, 0): 1, (1, 1): 1, (0,): -30, (): 161}``.
    num_dims : int
        Number of coordinates.
    """

    terms: Dict[Monomial, Coefficient] = field(default_factory=dict)
    num_dims: int = 2

    def __post_init__(self):
        """Normalize monomial keys."""
        if not isinstance(self.num_dims, int) or self.num_dims < 1:
            raise ValueError("num_dims must be a positive integer.")
        if any(
            not isinstance(d, int) or d < 0 or d >= self.num_dims
            for k in self.terms
            for d in k
        ):
            raise ValueError("Polynomial monomials contain invalid dimensions.")
        if any(
            not isinstance(v, (Integral, ParameterExpression))
            for v in self.terms.values()
        ):
            raise ValueError(
                "Polynomial coefficients must be integers or symbolic expressions."
            )
        normalized: Dict[Monomial, Coefficient] = {}
        for k, value in self.terms.items():
            key = tuple(sorted(k))
            normalized[key] = normalized.get(key, 0) + value
        self.terms = MappingProxyType(normalized)  # type: ignore[assignment]
        if any(len(k) > 2 for k in self.terms):
            raise ValueError("Only polynomials of degree <= 2 are supported.")

    def __reduce__(self):
        """Restore through validation while keeping coefficients read-only.

        MappingProxyType deliberately blocks mutation but is not directly
        picklable. Persist a plain copy and rebuild the proxy in __post_init__.
        """
        return type(self), (dict(self.terms), self.num_dims)

    @property
    def is_parametric(self) -> bool:
        """Whether any coefficient is a symbolic parameter."""
        return any(isinstance(v, ParameterExpression) for v in self.terms.values())

    @property
    def degree(self) -> int:
        """Polynomial degree."""
        return max([len(k) for k, v in self.terms.items() if not _is_zero(v)] + [0])

    def evaluate(self, coords: np.ndarray) -> np.ndarray:
        """Evaluate the (numeric) polynomial at integer coordinates of shape ``(M, d)``."""
        if self.is_parametric:
            raise ValueError(
                "Bind parameters before evaluating a parametric polynomial."
            )
        coords = np.asarray(coords)
        if (
            coords.ndim != 2
            or coords.shape[1] != self.num_dims
            or not np.issubdtype(coords.dtype, np.integer)
        ):
            raise ValueError("Coordinates must be a 2D integer array.")
        # A conservative absolute bound prevents NumPy int64 intermediate overflow.
        maxima = [
            max(abs(int(coords[:, d].min())), abs(int(coords[:, d].max())))
            if len(coords)
            else 0
            for d in range(self.num_dims)
        ]
        bound = 0
        for mono, coef in self.terms.items():
            term_bound = abs(int(coef))
            for d in mono:
                term_bound *= maxima[d]
            bound += term_bound
        if bound > np.iinfo(np.int64).max:
            raise ValueError("Polynomial evaluation exceeds the supported int64 range.")
        c = coords.astype(np.int64)
        out = np.zeros(len(c), dtype=np.int64)
        for mono, coef in self.terms.items():
            term = np.full(len(c), int(coef), dtype=np.int64)
            for d in mono:
                term = term * c[:, d]
            out += term
        return out

    def negated_minus_one(self) -> "IntPolynomial":
        r"""The polynomial :math:`-p - 1`, whose sign bit equals :math:`[p \\geq 0]`."""
        terms = {k: -v for k, v in self.terms.items()}
        terms[()] = terms.get((), 0) - 1
        return IntPolynomial(terms, self.num_dims)

    def bind(self, values: Dict) -> "IntPolynomial":
        """Bind parameters to integer values."""
        expected = {
            p
            for v in self.terms.values()
            if isinstance(v, ParameterExpression)
            for p in v.parameters
        }
        if set(values) != expected:
            raise ValueError("Provide exactly all polynomial parameters.")
        for value in values.values():
            if not isinstance(value, Integral) and (
                not np.isfinite(value) or not float(value).is_integer()
            ):
                raise ValueError(
                    "Parameter bindings must be finite integers, rounding is not allowed."
                )
        out: Dict[Monomial, Coefficient] = {}
        for k, v in self.terms.items():
            if isinstance(v, ParameterExpression):
                bound = v.bind({p: values[p] for p in v.parameters if p in values})
                value = float(bound)
                if (
                    not np.isfinite(value)
                    or not value.is_integer()
                    or abs(value) > 2**53
                ):
                    raise ValueError(
                        "Bound coefficients must be exactly representable finite integers."
                    )
                out[k] = int(value)
            else:
                out[k] = v
        return IntPolynomial(out, self.num_dims)

    def __str__(self) -> str:
        """Readable polynomial string."""
        names = "xyz"
        parts = []
        for mono, coef in sorted(
            self.terms.items(), key=lambda kv: (-len(kv[0]), kv[0])
        ):
            if _is_zero(coef):
                continue
            var = "*".join(names[d] for d in mono)
            parts.append(f"{coef}{('*' + var) if var else ''}")
        return " + ".join(parts) if parts else "0"


def _is_zero(v: Coefficient) -> bool:
    return (not isinstance(v, ParameterExpression)) and int(v) == 0


def bit_expansion(
    poly: IntPolynomial, grid_bits: Sequence[int]
) -> Dict[Tuple[int, ...], Coefficient]:
    """Multilinear expansion of a polynomial over the little endian bits of the coordinates.

    Returns
    -------
    Dict[Tuple[int, ...], Coefficient]
        Coefficients keyed by sorted tuples of global bit indices (length 0, 1 or 2),
        where bit ``i`` of coordinate ``d`` has global index ``sum(grid_bits[:d]) + i``.
    """
    offsets = np.concatenate([[0], np.cumsum(grid_bits)]).astype(int)
    out: Dict[Tuple[int, ...], Coefficient] = {}

    def add(key: Tuple[int, ...], value: Coefficient) -> None:
        key = tuple(sorted(key))
        out[key] = out.get(key, 0) + value

    for mono, coef in poly.terms.items():
        if _is_zero(coef):
            continue
        if len(mono) == 0:
            add((), coef)
        elif len(mono) == 1:
            d = mono[0]
            for i in range(grid_bits[d]):
                add((offsets[d] + i,), coef * 2**i)
        elif mono[0] == mono[1]:
            d = mono[0]
            for i in range(grid_bits[d]):
                add((offsets[d] + i,), coef * 4**i)
                for j in range(i + 1, grid_bits[d]):
                    add((offsets[d] + i, offsets[d] + j), coef * 2 ** (i + j + 1))
        else:
            d, e = mono
            for i in range(grid_bits[d]):
                for j in range(grid_bits[e]):
                    add((offsets[d] + i, offsets[e] + j), coef * 2 ** (i + j))
    return {k: v for k, v in out.items() if not _is_zero(v)}


def signed_register_width(values: Iterable[int]) -> int:
    """Smallest two's complement width that represents all ``values`` (at least 2)."""
    vals = np.asarray(list(values), dtype=np.int64)
    lo, hi = int(vals.min()), int(vals.max())
    m = 2
    while not (-(2 ** (m - 1)) <= lo and hi <= 2 ** (m - 1) - 1):
        m += 1
    return m


def polynomial_range_bound(
    poly: IntPolynomial, grid_bits: Sequence[int]
) -> Tuple[int, int]:
    """Exact range of a numeric polynomial on the grid for grids up to 2**22 points or a safe interval bound."""
    total = int(np.prod([2**n for n in grid_bits]))
    if total <= 2**22:
        axes = [np.arange(2**n) for n in grid_bits]
        mesh = np.meshgrid(*axes, indexing="ij")
        coords = np.stack([m.ravel() for m in mesh], axis=1)
        vals = poly.evaluate(coords)
        return int(vals.min()), int(vals.max())
    lo = hi = 0
    for mono, coef in poly.terms.items():
        c = int(coef)
        mag = 1
        for d in mono:
            mag *= 2 ** grid_bits[d] - 1
        lo += min(0, c * mag)
        hi += max(0, c * mag)
    return lo, hi


def _phase_angles(coef: Coefficient, m: int) -> List[Tuple[int, Coefficient | float]]:
    """Fourier-basis phases ``(t, angle)`` that add ``coef`` to an ``m``-qubit register."""
    angles: List[Tuple[int, Coefficient | float]] = []
    if isinstance(coef, ParameterExpression):
        for t in range(m):
            angles.append((t, 2 * pi * coef * (2**t) / 2**m))
        return angles
    c = int(coef) % 2**m
    for t in range(m):
        r = (c * 2**t) % 2**m
        if r != 0:
            angles.append((t, 2 * pi * r / 2**m))
    return angles


@dataclass
class AccumulatorStats:
    """Gate statistics of an accumulator block."""

    num_phase: int = 0
    num_cphase: int = 0
    num_ccphase: int = 0
    num_toffoli: int = 0


def fourier_accumulator(
    poly: IntPolynomial,
    grid_bits: Sequence[int],
    acc_bits: int,
    use_temp: bool = True,
    temp_threshold: int = 4,
    clean_start: bool = True,
) -> Tuple[QuantumCircuit, AccumulatorStats]:
    """Circuit adding ``poly(x) mod 2**acc_bits`` into a zeroed accumulator.

    The circuit acts on ``sum(grid_bits)`` grid qubits (little endian, dimension by
    dimension), followed by ``acc_bits`` accumulator qubits and, if ``use_temp``, one
    temporary qubit that is returned clean.

    Parameters
    ----------
    poly : IntPolynomial
        Polynomial to add.
    grid_bits : Sequence[int]
        Number of qubits per coordinate.
    acc_bits : int
        Accumulator width.
    use_temp : bool
        Whether a temporary qubit is available for bit products.
    temp_threshold : int
        Minimum number of accumulator rotations for which a product term uses the temporary Toffoli target
        (2 Toffolis plus controlled phases) instead of doubly controlled phases.
    clean_start : bool
        If ``True`` the accumulator is assumed to start in ``|0>``, for which the opening QFT
        equals a layer of Hadamard gates (saving ``m(m-1)/2`` controlled phases). The inverse
        circuit then ends with Hadamards and is exact whenever the accumulator holds ``poly(x)``.

    Returns
    -------
    Tuple[QuantumCircuit, AccumulatorStats]
        The accumulator circuit and gate statistics.
    """
    n_grid = int(sum(grid_bits))
    num_qubits = n_grid + acc_bits + (1 if use_temp else 0)
    qc = QuantumCircuit(num_qubits, name="acc")
    acc = list(range(n_grid, n_grid + acc_bits))
    temp = n_grid + acc_bits if use_temp else None
    stats = AccumulatorStats()

    if clean_start:
        qc.h(acc)
    else:
        qc.compose(synth_qft_full(acc_bits), qubits=acc, inplace=True)
    for key, coef in sorted(
        bit_expansion(poly, grid_bits).items(), key=lambda kv: (len(kv[0]), kv[0])
    ):
        angles = _phase_angles(coef, acc_bits)
        if not angles:
            continue
        if len(key) == 0:
            for t, theta in angles:
                qc.p(theta, acc[t])
                stats.num_phase += 1
        elif len(key) == 1:
            for t, theta in angles:
                qc.cp(theta, key[0], acc[t])
                stats.num_cphase += 1
        else:
            if temp is not None and len(angles) >= temp_threshold:
                qc.ccx(key[0], key[1], temp)
                for t, theta in angles:
                    qc.cp(theta, temp, acc[t])
                qc.ccx(key[0], key[1], temp)
                stats.num_toffoli += 2
                stats.num_cphase += len(angles)
            else:
                for t, theta in angles:
                    qc.mcp(theta, [key[0], key[1]], acc[t])
                    stats.num_ccphase += 1
    qc.compose(synth_qft_full(acc_bits, inverse=True), qubits=acc, inplace=True)
    return qc, stats
