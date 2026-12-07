"""Optional neural geometry teachers with independently measurable distillation.

The deployed quantum oracle is an explicit grid distilled Boolean predicate.
Neural inference is never hidden inside a quantum oracle cost estimate.
"""

from __future__ import annotations

from typing import Self

import numpy as np

from qlbm.components.common.boolean_synthesis import best_grid_cover
from qlbm.components.common.oracles import ESOPOracle
from qlbm.datadriven.dataset import grid_coords

from ._validation import integer_option, observations, positive_option
from .base import GeometryModel


def raster_signed_distances(dataset) -> np.ndarray:
    """Periodic cell center distance surrogate, positive inside the solid.

    Require complete, unambiguous, positive weight labels and both phases.
    Distances are to opposite phase cell centers, not an inferred continuous
    interface. Tile before the Euclidean distance transform to respect periodic
    boundaries. Sparse observations cannot supply this geometric supervision.
    """
    from ..geometry import signed_raster_distance

    w0, w1 = dataset.weight_grids()
    if np.any(w0 + w1 == 0) or np.any((w0 > 0) & (w1 > 0)):
        raise ValueError(
            "Raster distances require a fully observed, unambiguous mask. " \
            "Supply signed_distances for sparse data."
        )
    mask = w1 > 0
    if mask.all() or not mask.any():
        raise ValueError(
            "A constant mask has no defined periodic interface. " \
            "Supply signed_distances or use occupancy training."
        )
    field = signed_raster_distance(mask)
    return field[dataset.coords[:, 0], dataset.coords[:, 1]]


class NeuralGeometryModel(GeometryModel):
    """Common weighted training and bounded full grid distillation lifecycle.

    ``mode='occupancy'`` fits logits from Boolean labels. ``signed_distance``
    fits positive inside distances supplied to ``fit`` in grid-cell units, or
    derives an explicitly approximate raster field from complete observations.
    ``predict`` always evaluates the compiled student. ``teacher_values`` and
    ``teacher_predict`` evaluate the neural teacher. Exact distillation preserves
    the teacher's sign everywhere on the finite grid, not the true geometry.
    """

    family = "Neural geometry teacher"
    architecture = "mlp"

    def __init__(
        self,
        *,
        mode: str = "occupancy",
        width: int = 32,
        depth: int = 3,
        epochs: int = 300,
        lr: float = 1e-3,
        batch_size: int = 1024,
        random_state: int = 0,
        max_grid_points: int = 65536,
        distillation_exact: bool = True,
        distillation_penalty: float = 1e-6,
    ):
        super().__init__()
        if mode not in ("occupancy", "signed_distance"):
            raise ValueError("mode must be occupancy or signed_distance.")
        if not isinstance(distillation_exact, bool):
            raise ValueError("distillation_exact must be Boolean.")
        self.mode = mode
        self.width = integer_option("width", width, 2, 256)
        self.depth = integer_option("depth", depth, 1, 8)
        self.epochs = integer_option("epochs", epochs, 1, 100_000)
        self.lr = positive_option("lr", lr)
        self.batch_size = integer_option("batch_size", batch_size, 1, 65536)
        self.random_state = integer_option("random_state", random_state, 0, 2**32 - 1)
        self.max_grid_points = integer_option(
            "max_grid_points", max_grid_points, 4, 2**20
        )
        self.distillation_exact = distillation_exact
        self.distillation_penalty = positive_option(
            "distillation_penalty", distillation_penalty
        )

    def fit(self, dataset, *, signed_distances: np.ndarray | None = None) -> Self:
        """Train and compile; distance arrays align with all original observations."""
        self._pending_distances = signed_distances
        try:
            return super().fit(dataset)
        finally:
            self._pending_distances = None

    def _targets(self, dataset, keep):
        if self.mode == "occupancy":
            if self._pending_distances is not None:
                raise ValueError("signed_distances require mode='signed_distance'.")
            self.distance_source_ = "none (occupancy labels)"
            return dataset.labels[keep].astype(np.float32)
        if self._pending_distances is None:
            distances = raster_signed_distances(dataset)
            self.distance_source_ = "periodic raster cell-center surrogate"
        else:
            distances = np.asarray(self._pending_distances, dtype=float)
            self.distance_source_ = "supplied distances"
        if distances.shape != dataset.labels.shape or not np.isfinite(distances).all():
            raise ValueError(
                "signed_distances must be finite and match all dataset labels."
            )
        if np.any((distances[keep] >= 0) != dataset.labels[keep]):
            raise ValueError("Distance sign must match labels: positive/zero is solid.")
        targets = (distances[keep] / max(2**n for n in self.grid_bits)).astype(
            np.float32
        )
        if not np.isfinite(targets).all():
            raise ValueError("Distances exceed the finite float32 training range.")
        return targets

    def _make_network(self):
        from ._neural_backend import DistanceNetwork

        return DistanceNetwork(self.width, self.depth)

    def _normalized(self, coords):
        return (
            2
            * coords.astype(np.float32)
            / np.array([2**n - 1 for n in self.grid_bits], dtype=np.float32)
            - 1
        ).astype(np.float32)

    def _fit(self, dataset):
        if 2 ** sum(dataset.grid_bits) > self.max_grid_points:
            raise ValueError(
                "Grid exceeds max_grid_points. Distillation is an explicit bounded grid operation."
            )
        coords, labels, weights = observations(dataset)
        self.training_coords_ = coords
        self._training_labels, self._training_weights = labels, weights
        targets = self._targets(dataset, dataset.weights > 0)
        try:
            import torch
            import torch.nn.functional as functional
        except ImportError as exc:
            raise ImportError(
                "Neural models require the optional dependency: pip install 'qlbm[datadriven-neural]'."
            ) from exc

        x = torch.from_numpy(self._normalized(coords))
        y = torch.from_numpy(targets)
        w = torch.tensor(weights, dtype=torch.float32)
        self.loss_history_ = []
        # Preserve the caller's CPU RNG. The portable implementation trains on CPU.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.random_state)
            self.network_ = self._make_network()
            optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.lr)
            self.network_.train()
            for _ in range(self.epochs):
                order = torch.randperm(len(x))
                epoch_loss = 0.0
                for idx in order.split(self.batch_size):
                    optimizer.zero_grad()
                    output = (
                        self.network_(x[idx], all_outputs=True)
                        if self.architecture == "adaptive"
                        else self.network_(x[idx])[:, None]
                    )
                    target = y[idx, None].expand_as(output)
                    losses = (
                        functional.binary_cross_entropy_with_logits(
                            output, target, reduction="none"
                        )
                        if self.mode == "occupancy"
                        else (output - target).square()
                    )
                    loss = (losses.mean(dim=1) * w[idx]).sum() / w[idx].sum()
                    if not torch.isfinite(loss):
                        raise ValueError(
                            "Neural training produced a nonfinite loss. Reduce lr or rescale distances."
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.network_.parameters(),
                        max_norm=10.0,
                        error_if_nonfinite=True,
                    )
                    optimizer.step()
                    epoch_loss += float(loss.detach()) * float(w[idx].sum())
                self.loss_history_.append(epoch_loss)
            self.network_.eval()
        self.parameter_count_ = sum(p.numel() for p in self.network_.parameters())
        all_coords = grid_coords(self.grid_bits)
        self._calibrate(all_coords)
        self.teacher_mask_ = (self._evaluate(all_coords) >= 0).reshape(
            tuple(2**n for n in self.grid_bits)
        )
        teacher_train = self._evaluate(coords) >= 0
        self.fit_report_ = {
            "teacher_training_error": float(weights @ (teacher_train != labels)),
            "parameter_count": self.parameter_count_,
            "final_training_loss": self.loss_history_[-1],
            "distance_source": self.distance_source_,
            "grid_points": len(all_coords),
        }

    def _calibrate(self, coords):
        """Hook for finite grid adaptive evaluation calibration."""

    def _evaluate(self, coords, *, depth=None, all_outputs=False):
        import torch

        if len(coords) == 0:
            return np.empty((0, self.depth)) if all_outputs else np.empty(0)
        values = []
        with torch.no_grad():
            for start in range(0, len(coords), self.batch_size):
                batch = torch.from_numpy(
                    self._normalized(coords[start : start + self.batch_size])
                )
                output = (
                    self.network_(batch, depth=depth, all_outputs=all_outputs)
                    if self.architecture == "adaptive"
                    else self.network_(batch)
                )
                values.append(output.numpy())
        result = np.concatenate(values)
        if not np.isfinite(result).all():
            raise ValueError("Teacher produced nonfinite predictions.")
        return result

    def _compile(self):
        mask = self.teacher_mask_
        cover = best_grid_cover(
            (~mask).astype(float),
            mask.astype(float),
            lam=self.distillation_penalty,
            exact=self.distillation_exact,
        )
        oracle = ESOPOracle(cover.cubes, self.grid_bits)
        self.fit_report_["distillation_disagreement"] = float(
            np.mean(oracle.mask() != mask)
        )
        self.fit_report_["student_training_error"] = float(
            self._training_weights
            @ (oracle.evaluate(self.training_coords_) != self._training_labels)
        )
        return oracle

    def teacher_values(self, coords: np.ndarray) -> np.ndarray:
        """Return teacher logits or distances normalized by the largest grid axis."""
        coords = self.oracle.validate_coordinates(coords)
        return self._evaluate(coords)

    def teacher_predict(self, coords: np.ndarray) -> np.ndarray:
        """Return teacher membership, independently of the compiled student."""
        return self.teacher_values(coords) >= 0

    def acquisition_scores(self, coords: np.ndarray) -> np.ndarray:
        """Rank small margins highly. These scores are not calibrated probabilities."""
        return 1 / (1 + np.abs(self.teacher_values(coords)))

    def complexity(self):
        """Report teacher size/error separately from deployed oracle costs."""
        return {**super().complexity(), **self.fit_report_}


class SignedDistanceModel(NeuralGeometryModel):
    """Smooth MLP distance teacher distilled to a Boolean geometry oracle."""

    family = "Signed distance teacher (distilled)"

    def __init__(self, **kwargs):
        super().__init__(mode="signed_distance", **kwargs)


class SirenGeometryModel(NeuralGeometryModel):
    """SIREN sine representation adapted to 2D occupancy or signed distance.

    Reference: Sitzmann et al., NeurIPS 2020, arXiv:2006.09661.
    """

    family = "SIREN geometry (distilled)"
    architecture = "siren"

    def __init__(self, omega: float = 30.0, **kwargs):
        super().__init__(**kwargs)
        self.omega = positive_option("omega", omega)

    def _make_network(self):
        from ._neural_backend import SirenNetwork

        return SirenNetwork(self.width, self.depth, self.omega)


class HashGridGeometryModel(NeuralGeometryModel):
    """Instant NGP style trainable multiresolution hash encoding in 2D.

    Reference: Mueller et al., SIGGRAPH 2022, arXiv:2201.05989. This portable
    PyTorch implementation does not include the original fused CUDA kernels,
    renderer, 3D benchmarks or their performance claims.
    """

    family = "Hash-grid geometry (distilled)"
    architecture = "hash-grid"

    def __init__(
        self,
        levels: int = 4,
        features: int = 2,
        table_size: int = 4096,
        base_resolution: int = 4,
        max_resolution: int = 64,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.encoding_options = {
            "levels": integer_option("levels", levels, 1, 16),
            "features": integer_option("features", features, 1, 8),
            "table_size": integer_option("table_size", table_size, 1, 2**20),
            "base_resolution": integer_option(
                "base_resolution", base_resolution, 1, 65536
            ),
            "max_resolution": integer_option(
                "max_resolution", max_resolution, 1, 65536
            ),
        }
        if max_resolution < base_resolution or levels * features * table_size > 2**22:
            raise ValueError(
                "Require max_resolution >= base_resolution and a hash table budget <= 2**22 scalars."
            )

    def _make_network(self):
        from ._neural_backend import HashGridNetwork

        return HashGridNetwork(self.width, self.depth, **self.encoding_options)


class AdaptiveDepthGeometryModel(NeuralGeometryModel):
    """SAND style residual tails and a calibrated spatial depth map in 2D.

    Reference: Yang et al., 2026 preprint, arXiv:2604.25936. A dyadic 2D spatial
    partition replaces the paper's 3D octree. Calibration enumerates the finite
    deployment grid: every chosen depth must preserve the full network sign at
    every point in its cell, and near boundaries also meet ``depth_tolerance``.
    Far homogeneous cells use a stored field value and no network evaluation.
    These guarantees apply only to discrete grid queries, not continuous space.
    """

    family = "Adaptive depth geometry (SAND style, distilled)"
    architecture = "adaptive"

    def __init__(self, depth_tolerance: float = 0.01, cell_size: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.depth_tolerance = positive_option("depth_tolerance", depth_tolerance)
        self.cell_size = integer_option("cell_size", cell_size, 1, 256)

    def _make_network(self):
        from ._neural_backend import AdaptiveDepthNetwork

        return AdaptiveDepthNetwork(self.width, self.depth)

    def _calibrate(self, coords):
        outputs = super()._evaluate(coords, all_outputs=True)
        shape = tuple(2**n for n in self.grid_bits)
        fields = outputs.reshape(*shape, self.depth)
        mask = fields[:, :, -1] >= 0
        near = np.zeros(shape, dtype=bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                near |= mask != np.roll(mask, (dx, dy), axis=(0, 1))
        self.depth_map_ = np.full(shape, self.depth, dtype=np.int64)
        self.constant_map_ = np.zeros(shape, dtype=np.float32)

        def partition(x0, x1, y0, y1):
            box = np.s_[x0:x1, y0:y1]
            block = mask[box]
            mixed = block.any() and not block.all()
            if mixed and max(x1 - x0, y1 - y0) > self.cell_size:
                xs = [x0, (x0 + x1) // 2, x1] if x1 - x0 > 1 else [x0, x1]
                ys = [y0, (y0 + y1) // 2, y1] if y1 - y0 > 1 else [y0, y1]
                for a, b in zip(xs[:-1], xs[1:]):
                    for c, d in zip(ys[:-1], ys[1:]):
                        partition(a, b, c, d)
                return
            if not near[box].any() and not mixed:
                self.depth_map_[box] = 0
                self.constant_map_[box] = fields[
                    (x0 + x1 - 1) // 2, (y0 + y1 - 1) // 2, -1
                ]
                return
            values = fields[box].reshape(-1, self.depth)
            full = values[:, -1:]
            allowed = ((values >= 0) == (full >= 0)) & (
                (np.abs(values - full) <= self.depth_tolerance)
                | ~near[box].ravel()[:, None]
            )
            # Choose a depth valid for every point. Intermediate depths need not
            # be monotone, so max(first_valid_depth) would be unsound.
            depth = int(np.flatnonzero(allowed.all(axis=0))[0]) + 1
            self.depth_map_[box] = depth

        partition(0, shape[0], 0, shape[1])
        self.mean_evaluation_depth_ = float(self.depth_map_.mean())

    def _evaluate(self, coords, *, depth=None, all_outputs=False):
        if depth is not None or all_outputs:
            return super()._evaluate(coords, depth=depth, all_outputs=all_outputs)
        levels = self.depth_map_[coords[:, 0], coords[:, 1]]
        values = self.constant_map_[coords[:, 0], coords[:, 1]].copy()
        for level in np.unique(levels):
            if level:
                selected = levels == level
                values[selected] = super()._evaluate(coords[selected], depth=int(level))
        return values

    def full_teacher_values(self, coords):
        """Evaluate all tails for independent adaptive depth verification."""
        coords = self.oracle.validate_coordinates(coords)
        return super()._evaluate(coords)

    def complexity(self):
        """Add classical evaluation depth without claiming quantum speedup."""
        return {
            **super().complexity(),
            "mean_teacher_depth": self.mean_evaluation_depth_,
        }
