"""A binary weight, binary activation network over coordinate bits."""

import numpy as np

from qlbm.components.common.boolean_synthesis import (
    best_grid_cover,
    boolean_table_cover,
)
from qlbm.components.common.oracles import CompositeOracle, ESOPOracle
from qlbm.datadriven.dataset import grid_coords

from ._validation import coordinate_bits, integer_option, observations, positive_option
from .base import GeometryModel


class BinarizedNetworkModel(GeometryModel):
    """Train binary neurons using straight through gradients and Adam.

    Inputs and hidden activations are -1/+1. Weights are strictly -1/+1 and
    biases are integers. Zero preactivation selects +1. Forward training uses
    these exact discrete semantics. Derivatives use a clipped straight through
    approximation. The best training snapshot is retained across restarts.
    A bounded discrete refinement follows training. Each hidden predicate and 
    the output are synthesized exactly as Boolean covers, then composed with 
    compute/uncompute. Synthesis is grid enumerative.
    """

    family = "Binarized network"

    def __init__(
        self,
        hidden_width: int = 4,
        epochs: int = 500,
        lr: float = 0.03,
        restarts: int = 3,
        random_state: int = 0,
    ):
        super().__init__()
        self.hidden_width = integer_option("hidden_width", hidden_width, 1, 10)
        self.epochs = integer_option("epochs", epochs, 1, 100_000)
        self.lr = positive_option("lr", lr)
        self.restarts = integer_option("restarts", restarts, 1, 20)
        self.random_state = integer_option("random_state", random_state, 0, 2**32 - 1)

    def _fit(self, dataset):
        coords, labels, weights = observations(dataset)
        self.training_coords_ = coords
        x = 2.0 * coordinate_bits(coords, self.grid_bits) - 1
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.restarts):
            h = self.hidden_width
            params = [
                rng.uniform(-0.8, 0.8, (x.shape[1], h)),
                np.zeros(h),
                rng.uniform(-0.8, 0.8, h),
                np.zeros(1),
            ]
            moments = [np.zeros_like(p) for p in params]
            variances = [np.zeros_like(p) for p in params]
            for epoch in range(1, self.epochs + 1):
                w = np.where(params[0] >= 0, 1, -1)
                b = np.floor(params[1]).astype(np.int64)
                v = np.where(params[2] >= 0, 1, -1)
                c = int(np.floor(params[3][0]))
                pre = x @ w + b
                hidden = np.where(pre >= 0, 1, -1)
                logits = hidden @ v + c
                error = float(weights @ ((logits >= 0) != labels))
                loss = float(weights @ (np.logaddexp(0, logits) - labels * logits))
                key = (round(error, 14), loss)
                if best is None or key < best[0]:
                    best = (key, w.copy(), b.copy(), v.copy(), c)
                dl = (0.5 * (1 + np.tanh(logits / 2)) - labels) * weights
                dh = dl[:, None] * v * (np.abs(pre) <= 1)
                grads = [
                    x.T @ dh * (np.abs(params[0]) <= 1),
                    dh.sum(axis=0),
                    hidden.T @ dl * (np.abs(params[2]) <= 1),
                    np.array([dl.sum()]),
                ]
                for j, grad in enumerate(grads):
                    moments[j] = 0.9 * moments[j] + 0.1 * grad
                    variances[j] = 0.999 * variances[j] + 0.001 * grad**2
                    params[j] -= (
                        self.lr
                        * (moments[j] / (1 - 0.9**epoch))
                        / (np.sqrt(variances[j] / (1 - 0.999**epoch)) + 1e-8)
                    )
                params[0] = np.clip(params[0], -1, 1)
                params[2] = np.clip(params[2], -1, 1)
                params[1] = np.clip(params[1], -x.shape[1] - 1, x.shape[1] + 1)
                params[3] = np.clip(params[3], -h - 1, h + 1)
        assert best is not None
        # Discrete local refinement addresses plateaus in straight-through
        # training without changing the binary forward model.
        state = [best[1].copy(), best[2].copy(), best[3].copy(), np.array([best[4]])]
        score = best[0]
        for _ in range(3):
            improved = False
            for part in range(4):
                for index in np.ndindex(state[part].shape):
                    for delta in (0,) if part in (0, 2) else (-1, 1):
                        trial = [p.copy() for p in state]
                        if part in (0, 2):
                            trial[part][index] *= -1
                        else:
                            trial[part][index] += delta
                            limit = (
                                x.shape[1] + 1 if part == 1 else self.hidden_width + 1
                            )
                            if abs(trial[part][index]) > limit:
                                continue
                        hidden = np.where(x @ trial[0] + trial[1] >= 0, 1, -1)
                        logits = hidden @ trial[2] + trial[3][0]
                        key = (
                            round(float(weights @ ((logits >= 0) != labels)), 14),
                            float(
                                weights @ (np.logaddexp(0, logits) - labels * logits)
                            ),
                        )
                        if key < score:
                            state, score, improved = trial, key, True
            if not improved:
                break
        best = (score, state[0], state[1], state[2], int(state[3][0]))
        self.training_error_ = best[0][0]
        (
            self.hidden_weights_,
            self.hidden_biases_,
            self.output_weights_,
            self.output_bias_,
        ) = best[1:]

    def network_predict(self, coords):
        """Evaluate the learned discrete network independently of its oracle."""
        coords = self.oracle.validate_coordinates(coords)
        x = 2 * coordinate_bits(coords, self.grid_bits) - 1
        hidden = np.where(x @ self.hidden_weights_ + self.hidden_biases_ >= 0, 1, -1)
        return hidden @ self.output_weights_ + self.output_bias_ >= 0

    def _compile(self):
        coords = grid_coords(self.grid_bits)
        x = 2 * coordinate_bits(coords, self.grid_bits) - 1
        labels = x @ self.hidden_weights_ + self.hidden_biases_ >= 0
        shape = tuple(2**n for n in self.grid_bits)
        members = []
        for j in range(self.hidden_width):
            mask = labels[:, j].reshape(shape)
            cover = best_grid_cover(
                (~mask).astype(float), mask.astype(float), exact=True
            )
            members.append(ESOPOracle(cover.cubes, self.grid_bits))
        patterns = (
            np.arange(2**self.hidden_width)[:, None] >> np.arange(self.hidden_width)
        ) & 1
        outputs = (2 * patterns - 1) @ self.output_weights_ + self.output_bias_ >= 0
        cover = boolean_table_cover(
            (~outputs).astype(float),
            outputs.astype(float),
            self.hidden_width,
            exact=True,
        )
        return CompositeOracle(members, cover.cubes, label="binarized-network")
