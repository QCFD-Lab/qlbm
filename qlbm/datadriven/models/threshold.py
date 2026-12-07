"""Classical threshold geometry learning."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from qlbm.components.common.oracles import (
    PolynomialThresholdOracle,
)

from ._utils import (
    _monomial_matrix_int,
    _weighted_error,
    best_integer_threshold,
    normalized_features,
    polynomial_from_coefs,
    quantize_polynomial,
    raw_polynomial_from_function,
)
from .base import GeometryModel


def refine_polynomial(
    coefs: np.ndarray,
    degree: int,
    coords: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    max_passes: int = 3,
    steps: Sequence[int] = (1, -1, 2, -2),
) -> Tuple[np.ndarray, float]:
    """Quantization-aware refinement: coordinate search on integer coefficients with exact bias re-optimization."""
    mono = _monomial_matrix_int(coords, degree)
    coefs = coefs.astype(np.int64).copy()

    def score(c):
        values = mono[:, :-1] @ c[:-1]
        bias, err = best_integer_threshold(values, labels, weights)
        return bias, err

    bias, best = score(coefs)
    coefs[-1] = bias
    for _ in range(max_passes):
        improved = False
        for j in range(len(coefs) - 1):
            for s in steps:
                trial = coefs.copy()
                trial[j] += s
                if not np.any(trial[:-1]):
                    continue
                b, e = score(trial)
                if e < best - 1e-12:
                    trial[-1] = b
                    coefs, best, improved = trial, e, True
        if not improved:
            break
    return coefs, best


def reduce_by_gcd(coefs: np.ndarray) -> np.ndarray:
    r"""Divide the non-constant coefficients by their GCD :math:`g` and adjust the bias.

    Since :math:`v = g v'` on integer points, :math:`[v + b \geq 0] = [v' - \lceil -b/g \rceil \geq 0]`,
    so the decision function is unchanged on the whole grid while the accumulator shrinks.
    """
    coefs = coefs.astype(np.int64).copy()
    g = int(np.gcd.reduce(np.abs(coefs[:-1]))) if np.any(coefs[:-1]) else 0
    if g > 1:
        coefs[:-1] //= g
        coefs[-1] = -int(np.ceil(-coefs[-1] / g))
    return coefs


def max_margin_direction(
    z: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    max_constraints: int = 40_000,
    seed: int = 0,
) -> Tuple[np.ndarray, float] | None:
    r"""Hard margin separator in feature space by linear programming.

    Solves :math:`\max t` subject to :math:`s_i(w^\top z_i + b) \geq t`, :math:`\|w\|_\infty \leq 1`,
    :math:`t \leq 1` over samples with positive weight (labels :math:`s_i = \pm 1`). If the data are separable
    by a polynomial threshold function, the optimum has :math:`t > 0` and a margin that survives integer rounding
    at moderate precision. Otherwise it minimizes the worst violation. Returns ``None`` if the LP fails.
    """
    from scipy.optimize import linprog

    idx = np.nonzero(weights > 0)[0]
    if len(idx) > max_constraints:
        idx = np.random.default_rng(seed).choice(
            idx, size=max_constraints, replace=False
        )
    zs = z[idx]
    s = np.where(labels[idx], 1.0, -1.0)
    n, f = zs.shape
    # Variables: w (f), b, t. Constraints: -s (w.z + b) + t <= 0.
    a_ub = np.hstack([-s[:, None] * zs, -s[:, None], np.ones((n, 1))])
    b_ub = np.zeros(n)
    c = np.zeros(f + 2)
    c[-1] = -1.0
    bounds = [(-1.0, 1.0)] * f + [(None, None), (None, 1.0)]
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return None
    return res.x[:f], float(res.x[f])


def sparse_separator_direction(
    z: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    max_constraints: int = 40_000,
    seed: int = 0,
) -> Tuple[np.ndarray, float] | None:
    r"""Sparsest hard-margin separator: :math:`\min \|w\|_1` subject to :math:`s_i(w^	op z_i + b) \geq 1`.

    The L1 objective favors separators with few monomials (e.g. :math:`x^2 - y` instead of a dense quadric), which
    quantize to small integers and therefore to narrow accumulators. Returns ``None`` if the data are not separable.
    """
    from scipy.optimize import linprog

    idx = np.nonzero(weights > 0)[0]
    if len(idx) > max_constraints:
        idx = np.random.default_rng(seed).choice(
            idx, size=max_constraints, replace=False
        )
    zs = z[idx]
    s = np.where(labels[idx], 1.0, -1.0)
    n, f = zs.shape
    # Variables: w+ (f), w- (f), b. Constraints: -s (w.z + b) <= -1.
    a_ub = np.hstack([-s[:, None] * zs, s[:, None] * zs, -s[:, None]])
    b_ub = -np.ones(n)
    c = np.concatenate([np.ones(2 * f), [0.0]])
    bounds = [(0, None)] * (2 * f) + [(None, None)]
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return None
    return res.x[:f] - res.x[f : 2 * f], float(res.x[-1])


class PolynomialThresholdModel(GeometryModel):
    r"""Logistic regression on polynomial features, quantized to an integer threshold function.

    The decision function :math:`[p(x, y) \geq 0]` with integer :math:`p` of degree ``degree``
    is compiled into a Fourier accumulator threshold oracle whose cost is polynomial in the
    number of grid qubits, independent of the size of :math:`\Omega`.
    """

    family = "Polynomial threshold (LR)"

    def __init__(
        self,
        degree: int = 2,
        coef_bits: int = 4,
        C: float = 100.0,
        refine: bool = True,
        max_margin: bool = True,
        enumerate_small: bool = True,
    ):
        super().__init__()
        self.enumerate_small = enumerate_small
        self.degree = degree
        self.coef_bits = coef_bits
        self.C = C
        self.refine = refine
        self.max_margin = max_margin

    def _fit(self, dataset):
        from sklearn.linear_model import LogisticRegression

        feats = normalized_features(dataset.coords, dataset.grid_bits, self.degree)
        mu, sd = feats.mean(axis=0), feats.std(axis=0) + 1e-12
        z = (feats - mu) / sd
        clf = LogisticRegression(C=self.C, max_iter=5000)
        clf.fit(z, dataset.labels, sample_weight=dataset.weights)
        directions = {"logistic": (clf.coef_[0], clf.intercept_[0])}
        if self.max_margin:
            lp = max_margin_direction(z, dataset.labels, dataset.weights)
            if lp is not None:
                directions["max-margin LP"] = lp
            sparse = sparse_separator_direction(z, dataset.labels, dataset.weights)
            if sparse is not None:
                directions["sparse LP"] = sparse

        mono = _monomial_matrix_int(dataset.coords, self.degree)
        tol = 1e-9 * float(dataset.weights.sum())
        best = None
        for source, (w, b) in directions.items():

            def decision(coords, w=w, b=b):
                f = normalized_features(coords, dataset.grid_bits, self.degree)
                return ((f - mu) / sd) @ w + b

            real = raw_polynomial_from_function(
                decision, dataset.grid_bits, self.degree
            )
            # Precision search: the smallest coefficient precision that attains the best training error
            # (after GCD reduction) minimizes the accumulator width and hence the oracle cost.
            for bits in range(1, self.coef_bits + 1):
                coefs = quantize_polynomial(real, self.degree, bits)
                if self.refine:
                    coefs, _ = refine_polynomial(
                        coefs,
                        self.degree,
                        dataset.coords,
                        dataset.labels,
                        dataset.weights,
                    )
                else:
                    coefs[-1], _ = best_integer_threshold(
                        mono[:, :-1] @ coefs[:-1], dataset.labels, dataset.weights
                    )
                coefs = reduce_by_gcd(coefs)
                err = _weighted_error(
                    mono @ coefs >= 0, dataset.labels, dataset.weights
                )
                width = PolynomialThresholdOracle(
                    polynomial_from_coefs(coefs, self.degree), dataset.grid_bits
                ).acc_bits
                key = (err, width, bits)
                if (
                    best is None
                    or key[0] < best[0][0] - tol
                    or (abs(key[0] - best[0][0]) <= tol and key[1:] < best[0][1:])
                ):
                    best = (key, coefs, source)
        # Small-integer enumeration: polynomials with coefficients in {-1, 0, 1} and an exactly optimized bias.
        # These are the cheapest possible accumulators and recover simple shapes such as y < x^2 exactly.
        if self.enumerate_small:
            from itertools import product

            nonbias = mono[:, :-1]
            for combo in product((-1, 0, 1), repeat=nonbias.shape[1]):
                if not any(combo):
                    continue
                c = np.array(combo, dtype=np.int64)
                bias, err = best_integer_threshold(
                    nonbias @ c, dataset.labels, dataset.weights
                )
                if best is not None and err > best[0][0] + tol:
                    continue
                coefs = np.concatenate([c, [bias]])
                width = PolynomialThresholdOracle(
                    polynomial_from_coefs(coefs, self.degree), dataset.grid_bits
                ).acc_bits
                key = (err, width, 0)
                if (
                    best is None
                    or key[0] < best[0][0] - tol
                    or (abs(key[0] - best[0][0]) <= tol and key[1:] < best[0][1:])
                ):
                    best = (key, coefs, "small-integer enumeration")
        assert best is not None
        self.selected_bits = best[0][2]
        self.coefs = best[1]
        self.direction_source = best[2]
        self.polynomial = polynomial_from_coefs(self.coefs, self.degree)

    def _compile(self):
        return PolynomialThresholdOracle(self.polynomial, self.grid_bits)

    def label(self):
        """Label with degree and precision."""
        return f"PTF(deg={self.degree}, bits={self.coef_bits})"
