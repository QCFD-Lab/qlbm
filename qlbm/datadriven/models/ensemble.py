"""Classical ensemble geometry learning."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from qlbm.components.common.boolean_synthesis import (
    boolean_table_cover,
)
from qlbm.components.common.oracles import (
    CompositeOracle,
    PolynomialThresholdOracle,
    RectangleUnionOracle,
)

from ._utils import (
    _monomial_matrix_int,
    normalized_features,
    polynomial_from_coefs,
    quantize_polynomial,
    raw_polynomial_from_function,
)
from .base import GeometryModel
from .threshold import reduce_by_gcd
from .tree import tree_positive_rectangles


class RandomForestModel(GeometryModel):
    """Random forest with hard majority voting over an odd number of trees."""

    family = "Random forest"

    def __init__(
        self,
        n_estimators: int = 5,
        max_depth: int | None = 8,
        max_leaf_nodes: int | None = None,
        max_features: int | None = None,
        max_samples: float | None = 0.7,
        random_state: int = 0,
    ):
        super().__init__()
        if n_estimators < 1 or n_estimators > 12 or n_estimators % 2 == 0:
            raise ValueError(
                "Use an odd number of trees between 1 and 11, output tables are exponential."
            )
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_leaf_nodes=max_leaf_nodes,
            max_features=max_features,
            max_samples=max_samples,
            random_state=random_state,
            bootstrap=True,
        )

    def _fit(self, dataset):
        from sklearn.ensemble import RandomForestClassifier

        self.forest = RandomForestClassifier(**self.params)
        self.forest.fit(dataset.coords, dataset.labels, sample_weight=dataset.weights)

    def _compile(self):
        k = len(self.forest.estimators_)
        members = [
            RectangleUnionOracle(
                tree_positive_rectangles(t, self.grid_bits, self.forest.classes_),
                self.grid_bits,
            )
            for t in self.forest.estimators_
        ]
        patterns = np.arange(2**k)
        votes = np.sum(np.stack([(patterns >> j) & 1 for j in range(k)]), axis=0)
        majority = votes > k // 2
        cover = boolean_table_cover(
            (~majority).astype(float), majority.astype(float), k, exact=True
        )
        return CompositeOracle(members, cover.cubes, label="forest")

    def label(self):
        """Label with number of trees and depth."""
        return (
            f"RF(trees={self.params['n_estimators']}, depth={self.params['max_depth']})"
        )


def _sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


class ThresholdNetworkModel(GeometryModel):
    r"""One hidden layer neural network compiled to hard threshold neurons.

    Training uses sigmoid units with an annealed slope on normalized coordinates. After training,
    every hidden neuron :math:`h_j = [p_j(x, y) \geq 0]` is converted to an integer polynomial
    (linear or quadratic features), quantized, and refined. The output layer is replaced by the
    optimal Boolean function of the hidden bits (weighted majority per activation pattern,
    unseen patterns are don't-cares) and synthesized as a minimum XOR cover.
    """

    family = "Threshold neural network"

    def __init__(
        self,
        n_hidden: int = 4,
        features: str = "linear",
        coef_bits: int = 4,
        epochs: int = 2500,
        lr: float = 0.05,
        restarts: int = 4,
        l2: float = 1e-4,
        refine: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.n_hidden = n_hidden
        self.features = features
        self.degree = 1 if features == "linear" else 2
        self.coef_bits = coef_bits
        self.epochs = epochs
        self.lr = lr
        self.restarts = restarts
        self.l2 = l2
        self.refine = refine
        self.seed = seed

    # -- training -------------------------------------------------------------
    def _train_float(self, feats, labels, weights, rng, pos_points):
        n, f = feats.shape
        h = self.n_hidden
        w_norm = weights / weights.sum()
        W = rng.normal(0, 1.0, size=(h, f))
        if self.degree == 1:
            dirs = rng.normal(size=(h, 2))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            W[:, :2] = 3 * dirs
            anchors = pos_points[rng.choice(len(pos_points), size=h)]
            b = -np.sum(W[:, :2] * anchors, axis=1) + 0.5 * rng.normal(size=h)
        else:
            # Quadratic features order: u^2, uv, v^2, u, v (no constant). Initialize as discs.
            anchors = pos_points[rng.choice(len(pos_points), size=h)]
            kappa, r = 4.0, 0.35
            W[:] = 0.0
            W[:, 0] = -kappa
            W[:, 2] = -kappa
            W[:, 3] = 2 * kappa * anchors[:, 0]
            W[:, 4] = 2 * kappa * anchors[:, 1]
            W += 0.3 * rng.normal(size=W.shape)
            b = kappa * (r**2 - np.sum(anchors**2, axis=1))
        a = rng.normal(0, 1.0, size=h)
        c = 0.0
        params = [W, b, a, c]
        m = [np.zeros_like(np.asarray(p, dtype=float)) for p in params]
        v = [np.zeros_like(np.asarray(p, dtype=float)) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8
        loss = np.inf
        for it in range(1, self.epochs + 1):
            beta = 1.0 + 9.0 * it / self.epochs
            z = feats @ W.T + b
            hid = _sigmoid(beta * z)
            o = _sigmoid(hid @ a + c)
            o = np.clip(o, 1e-7, 1 - 1e-7)
            loss = -np.sum(w_norm * (labels * np.log(o) + (1 - labels) * np.log(1 - o)))
            do = w_norm * (o - labels)
            ga = hid.T @ do + self.l2 * a
            gc = np.sum(do)
            dh = np.outer(do, a) * beta * hid * (1 - hid)
            gW = dh.T @ feats + self.l2 * W
            gb = dh.sum(axis=0)
            grads = [gW, gb, ga, gc]
            for i, g in enumerate(grads):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g * g
                step = (
                    self.lr
                    * (m[i] / (1 - b1**it))
                    / (np.sqrt(v[i] / (1 - b2**it)) + eps)
                )
                params[i] = params[i] - step
            W, b, a, c = params
        return W, b, a, c, loss

    def _hidden_values(self, coefs: np.ndarray, mono: np.ndarray) -> np.ndarray:
        return mono @ coefs.T

    @staticmethod
    def _pattern_error(
        hidden_bits: np.ndarray, labels, weights
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        k = hidden_bits.shape[1]
        codes = (hidden_bits.astype(np.int64) << np.arange(k)).sum(axis=1)
        w1 = np.bincount(codes, weights * labels, minlength=2**k)
        w0 = np.bincount(codes, weights * ~labels, minlength=2**k)
        return float(np.minimum(w0, w1).sum()), w0, w1

    def _fit(self, dataset):
        rng = np.random.default_rng(self.seed)
        feats = normalized_features(dataset.coords, dataset.grid_bits, self.degree)
        labels = dataset.labels.astype(float)
        weights = dataset.weights
        u = feats[:, :2] if self.degree == 1 else feats[:, 3:5]
        pos_points = u[dataset.labels] if dataset.labels.any() else u
        best = None
        for _ in range(self.restarts):
            W, b, a, c, loss = self._train_float(
                feats, labels, weights, rng, pos_points
            )
            if best is None or loss < best[-1]:
                best = (W, b, a, c, loss)
        W, b, a, c, _ = best  # type: ignore[misc]
        self.float_params = (W, b, a, c)

        mono = _monomial_matrix_int(dataset.coords, self.degree)
        coefficient_rows = []
        reals = []
        for j in range(self.n_hidden):

            def neuron(coords, j=j):
                return (
                    normalized_features(coords, dataset.grid_bits, self.degree) @ W[j]
                    + b[j]
                )

            real = raw_polynomial_from_function(
                neuron, dataset.grid_bits, self.degree, seed=j
            )
            reals.append(real)
            coefficient_rows.append(
                quantize_polynomial(real, self.degree, self.coef_bits)
            )
        coefs = np.array(coefficient_rows, dtype=np.int64)

        if self.refine:
            coefs = self._refine(coefs, mono, dataset.labels, weights)
            coefs = self._minimize_precision(
                coefs, reals, mono, dataset.labels, weights
            )
        self.coefs = np.array([reduce_by_gcd(c) for c in coefs], dtype=np.int64)
        hidden = self._hidden_values(self.coefs, mono) >= 0
        _, w0, w1 = self._pattern_error(hidden, dataset.labels, weights)
        self.output_table = (w0, w1)

    def _refine(self, coefs, mono, labels, weights, rounds: int = 3):
        values = self._hidden_values(coefs, mono)
        hidden = values >= 0
        best, _, _ = self._pattern_error(hidden, labels, weights)
        nonbias = mono[:, :-1]
        for _ in range(rounds):
            improved = False
            for j in range(len(coefs)):
                raw = nonbias @ coefs[j, :-1]
                qs = np.unique(
                    np.quantile(raw, np.linspace(0, 1, 129)).astype(np.int64)
                )
                candidates = np.unique(
                    np.concatenate([-qs, coefs[j, -1] + np.arange(-8, 9)])
                )
                for bias in candidates:
                    hidden[:, j] = raw + bias >= 0
                    err, _, _ = self._pattern_error(hidden, labels, weights)
                    if err < best - 1e-12:
                        best, coefs[j, -1], improved = err, bias, True
                hidden[:, j] = raw + coefs[j, -1] >= 0
            if not improved:
                break
        return coefs

    def _minimize_precision(self, coefs, reals, mono, labels, weights):
        """Lower each neuron's coefficient precision while the training error does not increase."""
        hidden = self._hidden_values(coefs, mono) >= 0
        best, _, _ = self._pattern_error(hidden, labels, weights)
        tol = 1e-9 * float(weights.sum())
        nonbias = mono[:, :-1]
        for j in range(len(coefs)):
            for bits in range(1, self.coef_bits):
                trial = quantize_polynomial(reals[j], self.degree, bits)
                if not np.any(trial[:-1]):
                    continue
                raw = nonbias @ trial[:-1]
                qs = np.unique(
                    np.quantile(raw, np.linspace(0, 1, 129)).astype(np.int64)
                )
                candidates = np.unique(
                    np.concatenate([-qs, trial[-1] + np.arange(-8, 9)])
                )
                chosen = None
                for bias in candidates:
                    hidden[:, j] = raw + bias >= 0
                    err, _, _ = self._pattern_error(hidden, labels, weights)
                    if err <= best + tol and (chosen is None or err < chosen[0]):
                        chosen = (err, bias)
                if chosen is not None:
                    trial[-1] = chosen[1]
                    coefs[j] = trial
                    best = min(best, chosen[0])
                    break
            hidden[:, j] = self._hidden_values(coefs[j : j + 1], mono)[:, 0] >= 0
        return coefs

    def _compile(self):
        members = [
            PolynomialThresholdOracle(
                polynomial_from_coefs(c, self.degree), self.grid_bits
            )
            for c in self.coefs
        ]
        w0, w1 = self.output_table
        cover = boolean_table_cover(w0, w1, self.n_hidden, lam=1e-6)
        return CompositeOracle(members, cover.cubes, label="threshold-network")

    def label(self):
        """Label with width, features and precision."""
        return f"TNN(h={self.n_hidden}, {self.features}, bits={self.coef_bits})"
