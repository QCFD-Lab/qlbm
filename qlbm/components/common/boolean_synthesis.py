r"""Reversible logic synthesis for learned Boolean functions.

This module contains the logic simplification layer that turns learned decision
functions into exclusive sum of products (ESOP) covers, which are realized as
sequences of multi controlled X gates targeting a single qubit.

The central routine is :func:`xor_trie_cover`, a cost-aware dynamic program over
a binary trie of the input variables. For every trie node :math:`u` and parity
:math:`s \in \{0, 1\}` it computes the minimum of

.. math::

    J(u, s) = \min\Big(\sum_{c \in \mathrm{ch}(u)} J(c, s),\;
    \lambda\, \mathrm{cost}(\mathrm{cube}(u)) + \sum_{c \in \mathrm{ch}(u)} J(c, 1-s)\Big),

where the second option toggles the whole dyadic cube of :math:`u` with a single
multi controlled X gate and represents the complement inside the cube. At
leaves, :math:`J` equals the weight of the training labels that disagree with the
represented value. With :math:`\lambda \to 0` and hard labels this yields a
minimum cost *exact* XOR cover within the trie class (don't-cares are free);
with finite :math:`\lambda` it becomes a cost regularized learner.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

Cube = Tuple[Tuple[int, int], ...]
"""A product term: sorted tuple of ``(variable_index, required_bit)`` pairs."""


def mcx_cx_cost(num_controls: int) -> int:
    """CX count of a multi-controlled X gate in Qiskit 2.1 when one auxiliary qubit is available.

    Measured by transpiling ``mcx`` to ``["cx", "u"]`` at optimization level 0:
    ``0, 1, 6, 12, 18, ...`` for ``0, 1, 2, 3, 4, ...`` controls.
    """
    if num_controls <= 0:
        return 0
    if num_controls == 1:
        return 1
    return 6 * (num_controls - 1)


def cube_cost(cube: Cube, extra_controls: int = 0) -> float:
    """Estimated CX cost of toggling a cube with ``extra_controls`` additional controls.

    A zero control cube (a bare X gate) is assigned a small positive cost to break ties.
    """
    k = len(cube) + extra_controls
    return 0.25 if k == 0 else float(mcx_cx_cost(k))


def esop_cost(cubes: Sequence[Cube], extra_controls: int = 0) -> float:
    """Estimated CX cost of an ESOP."""
    return float(sum(cube_cost(c, extra_controls) for c in cubes))


def cancel_pairs(cubes: Sequence[Cube]) -> List[Cube]:
    """Remove pairs of identical cubes, which cancel under XOR."""
    counts = Counter(cubes)
    return sorted(c for c, n in counts.items() if n % 2 == 1)


def evaluate_esop(cubes: Sequence[Cube], bits: np.ndarray) -> np.ndarray:
    """Evaluate an ESOP on a batch of assignments.

    Parameters
    ----------
    cubes : Sequence[Cube]
        The ESOP.
    bits : np.ndarray
        Boolean array of shape ``(M, V)`` with variable assignments.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(M,)``.
    """
    out = np.zeros(bits.shape[0], dtype=bool)
    for cube in cubes:
        term = np.ones(bits.shape[0], dtype=bool)
        for var, val in cube:
            term &= bits[:, var] == bool(val)
        out ^= term
    return out


def coords_to_bits(coords: np.ndarray, grid_bits: Sequence[int]) -> np.ndarray:
    """Little endian binary expansion of integer coordinates.

    Variable ``offset[d] + i`` is bit ``i`` of coordinate ``d``, with ``offset[d] = sum(grid_bits[:d])``.
    """
    cols = []
    for d, n in enumerate(grid_bits):
        for i in range(n):
            cols.append((coords[:, d] >> i) & 1)
    return np.stack(cols, axis=1).astype(bool)


# ──────────────────────────────────────────────────────────────────────────────
# Cost-aware XOR trie cover
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class TrieCover:
    """Result of :func:`xor_trie_cover`.

    Attributes
    ----------
    cubes : List[Cube]
        The ESOP over the original variable indices.
    objective : float
        Optimal value of error + lambda * cost.
    error : float
        Total weight of misclassified samples.
    cost : float
        Estimated CX cost of the cover.
    order : Tuple[int, ...]
        Variable split order (most significant first).
    """

    cubes: List[Cube]
    objective: float
    error: float
    cost: float
    order: Tuple[int, ...]


def xor_trie_cover(
    w0: np.ndarray,
    w1: np.ndarray,
    order: Sequence[int],
    lam: float = 1e-6,
    *,
    exact: bool = False,
) -> TrieCover:
    """Cost regularized minimum XOR cover of a weighted Boolean function over a binary trie.

    Parameters
    ----------
    w0 : np.ndarray
        Flat array of length ``2**V``; entry ``i`` holds the weight of samples labeled ``0`` at assignment ``i``.
        Assignments are indexed in the *original* little endian variable order: bit ``v`` of ``i`` is variable ``v``.
    w1 : np.ndarray
        Same as ``w0`` for samples labeled ``1``.
    order : Sequence[int]
        Split order of the variables. ``order[0]`` is split at the root.
    lam : float
        Trade-off between training error and CX cost. Small values give exact covers.

    Returns
    -------
    TrieCover
        The optimal cover within the trie class.
    """
    num_vars = len(order)
    if sorted(order) != list(range(num_vars)) or num_vars > 22:
        raise ValueError("order must be a bit permutation of at most 22 variables.")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and nonnegative.")
    w0, w1 = np.asarray(w0), np.asarray(w1)
    if (
        w0.ndim != 1
        or w1.ndim != 1
        or not np.isfinite(w0).all()
        or not np.isfinite(w1).all()
        or (w0 < 0).any()
        or (w1 < 0).any()
    ):
        raise ValueError("Weights must be finite nonnegative vectors.")
    if exact and np.any((w0 > 0) & (w1 > 0)):
        raise ValueError("Conflicting positive-weight labels prevent exact synthesis.")
    if len(w0) != 2**num_vars or len(w1) != 2**num_vars:
        raise ValueError("Weight arrays must have length 2**len(order).")

    # Re-index assignments so that order[0] is the most significant bit.
    idx = np.arange(2**num_vars)
    trie_index = np.zeros_like(idx)
    for pos, var in enumerate(order):
        trie_index |= ((idx >> var) & 1) << (num_vars - 1 - pos)
    e0 = np.zeros(2**num_vars)
    e1 = np.zeros(2**num_vars)
    # Representing value s at a leaf costs the weight of the opposite label.
    e0[trie_index] = w1  # f = 0 misclassifies label-1 samples
    e1[trie_index] = w0  # f = 1 misclassifies label-0 samples

    if exact:
        e0 = np.where(e0 > 0, np.inf, 0.0)
        e1 = np.where(e1 > 0, np.inf, 0.0)

    def depth_cost(depth: int) -> float:
        return (1.0 if exact else lam) * (0.25 if depth == 0 else mcx_cx_cost(depth))

    # Leaves (depth = num_vars): J(s) = min(E_s, c + E_{1-s}).
    c_leaf = depth_cost(num_vars)
    j0 = np.minimum(e0, c_leaf + e1)
    j1 = np.minimum(e1, c_leaf + e0)
    choices: List[Tuple[np.ndarray, np.ndarray]] = [None] * (num_vars + 1)  # type: ignore[list-item]
    choices[num_vars] = (c_leaf + e1 < e0, c_leaf + e0 < e1)

    for depth in range(num_vars - 1, -1, -1):
        s0 = j0.reshape(-1, 2).sum(axis=1)
        s1 = j1.reshape(-1, 2).sum(axis=1)
        c = depth_cost(depth)
        use0 = c + s1 < s0
        use1 = c + s0 < s1
        j0 = np.where(use0, c + s1, s0)
        j1 = np.where(use1, c + s0, s1)
        choices[depth] = (use0, use1)

    objective = float(j0[0])

    # Top-down reconstruction. Every trie node is a contiguous block in trie order,
    # so the represented function is recovered with an XOR difference array.
    cubes: List[Cube] = []
    diff = np.zeros(2**num_vars + 1, dtype=np.uint8)
    nodes = np.array([0])
    parity = np.array([0])
    for depth in range(num_vars + 1):
        use0, use1 = choices[depth]
        toggle = np.where(parity == 0, use0[nodes], use1[nodes])
        block = 2 ** (num_vars - depth)
        for node in nodes[toggle]:
            cubes.append(
                tuple(
                    sorted(
                        (order[pos], int((node >> (depth - 1 - pos)) & 1))
                        for pos in range(depth)
                    )
                )
            )
        np.bitwise_xor.at(diff, nodes[toggle] * block, 1)
        np.bitwise_xor.at(diff, (nodes[toggle] + 1) * block, 1)
        if depth == num_vars:
            break
        parity = np.repeat(parity ^ toggle, 2)
        nodes = np.stack([2 * nodes, 2 * nodes + 1], axis=1).ravel()

    values_trie = np.bitwise_xor.accumulate(diff[:-1]).astype(bool)
    error = float(np.sum(np.where(values_trie, e1, e0)))
    cubes = cancel_pairs(cubes)
    cost = esop_cost(cubes)
    return TrieCover(cubes, objective, error, cost, tuple(order))


def grid_weights_to_flat(w: np.ndarray, grid_bits: Sequence[int]) -> np.ndarray:
    """Flatten a 2D weight grid ``w[x, y]`` into the little endian variable indexing of :func:`xor_trie_cover`."""
    nx, ny = grid_bits
    flat = np.zeros(2 ** (nx + ny))
    x, y = np.meshgrid(np.arange(2**nx), np.arange(2**ny), indexing="ij")
    flat[(x | (y << nx)).ravel()] = w.ravel()
    return flat


def grid_variable_orders(grid_bits: Sequence[int]) -> Dict[str, Tuple[int, ...]]:
    """Candidate split orders for a 2D grid: interleaved (x first / y first) and sequential (x then y / y then x)."""
    nx, ny = grid_bits
    xs = [i for i in range(nx - 1, -1, -1)]
    ys = [nx + i for i in range(ny - 1, -1, -1)]

    def interleave(a, b):
        out = []
        for k in range(max(len(a), len(b))):
            if k < len(a):
                out.append(a[k])
            if k < len(b):
                out.append(b[k])
        return tuple(out)

    return {
        "xy-interleaved": interleave(xs, ys),
        "yx-interleaved": interleave(ys, xs),
        "x-then-y": tuple(xs + ys),
        "y-then-x": tuple(ys + xs),
    }


def best_grid_cover(
    w0_grid: np.ndarray,
    w1_grid: np.ndarray,
    lam: float = 1e-6,
    orders: Sequence[str] | None = None,
    *,
    exact: bool = False,
) -> TrieCover:
    """Run :func:`xor_trie_cover` for several variable orders of a 2D grid and return the best cover."""
    if (
        w0_grid.shape != w1_grid.shape
        or w0_grid.ndim != 2
        or any(s < 2 or s & (s - 1) for s in w0_grid.shape)
    ):
        raise ValueError("Weight grids must have equal power-of-two 2D shapes.")
    grid_bits = tuple(int(np.log2(s)) for s in w0_grid.shape)
    candidates = grid_variable_orders(grid_bits)
    names = orders if orders is not None else list(candidates)
    w0 = grid_weights_to_flat(w0_grid, grid_bits)
    w1 = grid_weights_to_flat(w1_grid, grid_bits)
    best = None
    for name in names:
        cover = xor_trie_cover(w0, w1, candidates[name], lam, exact=exact)
        if best is None or cover.objective < best.objective - 1e-12:
            best = cover
    assert best is not None
    return best


def boolean_table_cover(
    w0: np.ndarray,
    w1: np.ndarray,
    num_vars: int,
    lam: float = 1e-6,
    max_orders: int = 24,
    *,
    exact: bool = False,
) -> TrieCover:
    """Minimum XOR cover of a small Boolean function (e.g. a network output layer), trying several variable orders."""
    from itertools import islice, permutations

    best = None
    for order in islice(permutations(range(num_vars)), max_orders):
        cover = xor_trie_cover(w0, w1, order, lam, exact=exact)
        if best is None or cover.objective < best.objective - 1e-12:
            best = cover
    assert best is not None
    return best


# ──────────────────────────────────────────────────────────────────────────────
# Integer ranges
# ──────────────────────────────────────────────────────────────────────────────


def _prefix_cubes_below(c: int, n: int, var_offset: int) -> List[Cube]:
    """Cubes whose XOR is the indicator of ``[0, c)`` on an ``n``-bit register."""
    cubes: List[Cube] = []
    if c >= 2**n:
        return [tuple()]
    for i in range(n):
        if (c >> i) & 1:
            top = (c >> i) ^ 1  # bits i..n-1 with bit i cleared
            cubes.append(
                tuple((var_offset + i + k, (top >> k) & 1) for k in range(n - i))
            )
    return cubes


def _aligned_cubes(a: int, b: int, n: int, var_offset: int) -> List[Cube]:
    """Disjoint dyadic aligned decomposition of ``[a, b]``."""
    cubes: List[Cube] = []
    while a <= b:
        k = 0
        while k < n and a % (2 ** (k + 1)) == 0 and a + 2 ** (k + 1) - 1 <= b:
            k += 1
        cubes.append(
            tuple((var_offset + k + j, ((a >> k) >> j) & 1) for j in range(n - k))
        )
        a += 2**k
    return cubes


def range_cubes(a: int, b: int, n: int, var_offset: int = 0) -> List[Cube]:
    """Low cost ESOP of the indicator of the integer interval ``[a, b]`` on an ``n``-bit little endian register.

    Compares the aligned disjoint decomposition with the XOR of two prefix decompositions
    (``[0, b+1) XOR [0, a)``, with cancellation) and returns the cheaper one.
    """
    if a > b:
        return []
    a = max(a, 0)
    b = min(b, 2**n - 1)
    aligned = _aligned_cubes(a, b, n, var_offset)
    prefix = cancel_pairs(
        _prefix_cubes_below(b + 1, n, var_offset)
        + _prefix_cubes_below(a, n, var_offset)
    )
    return aligned if esop_cost(aligned) <= esop_cost(prefix) else prefix
