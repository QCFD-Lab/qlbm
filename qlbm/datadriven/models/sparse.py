"""Sparse integer polynomial separators with a strict term budget."""

from itertools import combinations

import numpy as np

from qlbm.components.common.oracles import PolynomialThresholdOracle

from ._utils import _monomial_matrix_int, best_integer_threshold, polynomial_from_coefs
from ._validation import integer_option, observations
from .base import GeometryModel
from .threshold import reduce_by_gcd


class SparsePolynomialModel(GeometryModel):
    """Search degree 2 supports, fit directions and refine integer coefficients.

    ``max_terms`` counts all nonzero terms, including the bias. The bit budget
    bounds nonconstant coefficient magnitudes. The fitted bias can be larger.
    Selection minimizes weighted training error, then estimated circuit cost.
    This is bounded support search, not a guarantee of the globally optimal
    integer polynomial. No held-out accuracy is implied by the training score.
    """

    family = "Sparse integer polynomial"

    def __init__(self, max_terms: int = 6, coefficient_bits: int = 8):
        super().__init__()
        self.max_terms = integer_option("max_terms", max_terms, 1, 6)
        self.coefficient_bits = integer_option(
            "coefficient_bits", coefficient_bits, 1, 12
        )

    def _fit(self, dataset):
        from sklearn.linear_model import LogisticRegression

        coords, labels, weights = observations(dataset)
        self.training_coords_ = coords
        mono = _monomial_matrix_int(coords, 2)
        limit = 2**self.coefficient_bits - 1
        best: tuple[tuple[float, float, int], np.ndarray] | None = None

        def consider(c):
            nonlocal best
            c = reduce_by_gcd(c)
            terms = int(np.count_nonzero(c))
            if terms > self.max_terms:
                return
            oracle = PolynomialThresholdOracle(
                polynomial_from_coefs(c, 2), self.grid_bits
            )
            error = float(weights @ ((mono @ c >= 0) != labels))
            key = (round(error, 14), oracle.estimated_cx(), terms)
            if best is None or key < best[0]:
                best = (key, c.copy())

        for label in (False, True):
            c = np.zeros(6, dtype=np.int64)
            c[-1] = 1 if label else -1
            consider(c)
        if np.unique(labels).size > 1:
            scales = np.maximum(np.max(np.abs(mono[:, :5]), axis=0), 1)
            for size in range(1, min(5, self.max_terms) + 1):
                for support in combinations(range(5), size):
                    cols = list(support)
                    fit = LogisticRegression(C=100, max_iter=1000).fit(
                        mono[:, cols] / scales[cols],
                        labels,
                        sample_weight=weights * len(weights),
                    )
                    direction = fit.coef_[0] / scales[cols]
                    if np.max(np.abs(direction)) < 1e-15:
                        continue
                    for bits in range(1, self.coefficient_bits + 1):
                        c = np.zeros(6, dtype=np.int64)
                        c[cols] = np.rint(
                            direction / np.max(np.abs(direction)) * (2**bits - 1)
                        ).astype(np.int64)
                        c[-1], error = best_integer_threshold(
                            mono[:, :5] @ c[:5], labels, weights
                        )
                        for _ in range(2):
                            improved = False
                            for j in cols:
                                for delta in (-1, 1):
                                    trial = c.copy()
                                    trial[j] += delta
                                    if abs(trial[j]) > limit:
                                        continue
                                    trial[-1], e = best_integer_threshold(
                                        mono[:, :5] @ trial[:5], labels, weights
                                    )
                                    if e < error - 1e-14:
                                        c, error, improved = trial, e, True
                            if not improved:
                                break
                        consider(c)
        assert best is not None
        self.coefs = best[1]
        self.polynomial = polynomial_from_coefs(self.coefs, 2)
        self.training_error_ = best[0][0]

    def _compile(self):
        return PolynomialThresholdOracle(self.polynomial, self.grid_bits)
