"""Classical utils geometry learning."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from qlbm.components.common.polynomial_arithmetic import IntPolynomial
from qlbm.datadriven.dataset import grid_coords

MONOMIALS_2D = {1: [(0,), (1,), ()], 2: [(0, 0), (0, 1), (1, 1), (0,), (1,), ()]}


def _weighted_error(pred: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * (pred != labels)))


def best_integer_threshold(
    values: np.ndarray, labels: np.ndarray, weights: np.ndarray
) -> Tuple[int, float]:
    r"""Optimal integer bias :math:`b` for the rule :math:`[v + b \geq 0]`.

    The threshold is placed in the middle of the gap between consecutive distinct values,
    which maximizes the margin on unseen grid points.

    Returns
    -------
    Tuple[int, float]
        The bias and the weighted training error.
    """
    order = np.argsort(values, kind="stable")
    v = values[order]
    pos_w = np.where(labels[order], weights[order], 0.0)
    neg_w = np.where(labels[order], 0.0, weights[order])
    uniq, start = np.unique(v, return_index=True)
    # Threshold tau at uniq[k]: positive iff v >= uniq[k].
    cum_pos = np.concatenate([[0.0], np.cumsum(pos_w)])
    cum_neg = np.concatenate([[0.0], np.cumsum(neg_w)])
    total_neg = cum_neg[-1]
    idx = np.concatenate([start, [len(v)]])
    errors = cum_pos[idx] + (total_neg - cum_neg[idx])
    k = int(np.argmin(errors))
    if k == 0:
        tau = int(uniq[0])
    elif k == len(uniq):
        tau = int(uniq[-1]) + 1
    else:
        tau = int(np.floor((int(uniq[k - 1]) + int(uniq[k])) / 2)) + 1
    return -tau, float(errors[k])


def _monomial_matrix(coords: np.ndarray, degree: int) -> np.ndarray:
    c = coords.astype(np.float64)
    cols = []
    for mono in MONOMIALS_2D[degree]:
        col = np.ones(len(c))
        for d in mono:
            col = col * c[:, d]
        cols.append(col)
    return np.stack(cols, axis=1)


def _monomial_matrix_int(coords: np.ndarray, degree: int) -> np.ndarray:
    c = coords.astype(np.int64)
    cols = []
    for mono in MONOMIALS_2D[degree]:
        col = np.ones(len(c), dtype=np.int64)
        for d in mono:
            col = col * c[:, d]
        cols.append(col)
    return np.stack(cols, axis=1)


def quantize_polynomial(
    real_coefs: np.ndarray, degree: int, coef_bits: int
) -> np.ndarray:
    """Scale real raw coordinate coefficients so the leading degree coefficients use ``coef_bits`` bits, then round."""
    monos = MONOMIALS_2D[degree]
    lead = np.array([len(m) == degree for m in monos])
    nonbias = np.array([len(m) > 0 for m in monos])
    ref = (
        np.max(np.abs(real_coefs[lead]))
        if np.any(np.abs(real_coefs[lead]) > 1e-12)
        else np.max(np.abs(real_coefs[nonbias]))
    )
    if ref < 1e-15:
        return np.zeros(len(monos), dtype=np.int64)
    scale = (2**coef_bits - 1) / ref
    return np.round(real_coefs * scale).astype(np.int64)


def raw_polynomial_from_function(
    fn, grid_bits: Tuple[int, int], degree: int, seed: int = 0
) -> np.ndarray:
    """Recover raw coordinate coefficients of a polynomial valued function by exact least squares."""
    rng = np.random.default_rng(seed)
    coords = grid_coords(grid_bits)
    sel = coords[rng.choice(len(coords), size=min(len(coords), 400), replace=False)]
    a = _monomial_matrix(sel, degree)
    coefs, *_ = np.linalg.lstsq(a, fn(sel), rcond=None)
    return coefs


def polynomial_from_coefs(coefs: np.ndarray, degree: int) -> IntPolynomial:
    """Build an :class:`.IntPolynomial` from integer coefficients ordered as ``MONOMIALS_2D[degree]``."""
    return IntPolynomial({m: int(c) for m, c in zip(MONOMIALS_2D[degree], coefs)}, 2)


def normalized_features(
    coords: np.ndarray, grid_bits: Tuple[int, int], degree: int
) -> np.ndarray:
    """Monomial features of coordinates mapped to ``[-1, 1]``"""
    u = np.stack(
        [
            (coords[:, d] - (2 ** grid_bits[d] - 1) / 2) / (2 ** grid_bits[d] / 2)
            for d in range(2)
        ],
        axis=1,
    )
    return _monomial_matrix(u, degree)[:, :-1]
