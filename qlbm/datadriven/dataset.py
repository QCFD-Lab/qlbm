"""Validated observations of solid domain membership."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class GeometryDataset:
    """Labeled grid samples used to train a geometry classifier.

    Attributes
    ----------
    grid_bits : Tuple[int, int]
        Number of grid qubits per dimension.
    coords : np.ndarray
        Integer sample coordinates of shape ``(M, 2)``.
    labels : np.ndarray
        Boolean labels (``True`` = solid) of shape ``(M,)``.
    weights : np.ndarray
        Non-negative sample weights of shape ``(M,)``. Zero weight marks a don't-care.
    description : str
        Short description of how the dataset was generated.
    """

    grid_bits: Tuple[int, int]
    coords: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    description: str = ""
    certified_dont_care: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate and own the observation arrays independently of the caller."""
        self.coords = np.array(self.coords, copy=True)
        self.labels = np.array(self.labels, copy=True)
        self.weights = np.array(self.weights, dtype=float, copy=True)
        if self.certified_dont_care is not None:
            self.certified_dont_care = np.array(self.certified_dont_care, copy=True)
        self.validate()
        for array in (self.coords, self.labels, self.weights, self.certified_dont_care):
            if array is not None:
                array.setflags(write=False)

    def validate(self) -> None:
        """Reject malformed observations, repeated samples aggregate by weight."""
        if len(self.grid_bits) != 2 or any(
            not isinstance(n, (int, np.integer)) or n < 1 or n > 30
            for n in self.grid_bits
        ):
            raise ValueError("grid_bits must contain two integer widths in [1, 30].")
        if (
            self.coords.ndim != 2
            or self.coords.shape[1] != 2
            or not np.issubdtype(self.coords.dtype, np.integer)
        ):
            raise ValueError("coords must be an integer array of shape (M, 2).")
        if self.labels.shape != (len(self.coords),) or self.labels.dtype != np.bool_:
            raise ValueError("labels must be a Boolean array of shape (M,).")
        if (
            self.weights.shape != self.labels.shape
            or not np.isfinite(self.weights).all()
            or (self.weights < 0).any()
        ):
            raise ValueError("weights must be finite, nonnegative and match labels.")
        if not len(self.labels) or not np.any(self.weights > 0):
            raise ValueError("At least one positive-weight observation is required.")
        if (self.coords < 0).any() or any(
            (self.coords[:, d] >= 2**n).any() for d, n in enumerate(self.grid_bits)
        ):
            raise ValueError("Sample coordinates fall outside the grid.")
        if self.certified_dont_care is not None:
            dc = self.certified_dont_care
            if dc.dtype != np.bool_ or dc.shape != tuple(2**n for n in self.grid_bits):
                raise ValueError("Certified don't-cares must be a Boolean grid mask.")
            if np.any(dc[self.coords[:, 0], self.coords[:, 1]] & (self.weights > 0)):
                raise ValueError(
                    "Positive weight observations cannot be certified don't-cares."
                )

    @classmethod
    def from_samples(cls, grid_bits, coords, labels, weights=None):
        """Create observations without completing unknown grid labels."""
        return cls(
            tuple(grid_bits),
            coords,
            labels,
            np.ones(len(labels)) if weights is None else weights,
        )

    @classmethod
    def from_mask(cls, mask: np.ndarray):
        """Create fully observed labels, no implicit don't-care optimization."""
        mask = np.asarray(mask)
        bits = mask_grid_bits(mask)
        return cls(bits, grid_coords(bits), mask.ravel(), np.ones(mask.size))

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.labels)

    def weight_grids(self) -> Tuple[np.ndarray, np.ndarray]:
        """Accumulate the total weight of solid (``W1``) and fluid (``W0``) labels at every grid point."""
        if sum(self.grid_bits) > 22:
            raise ValueError("Dense training tables are limited to 2**22 grid points.")
        shape = (2 ** self.grid_bits[0], 2 ** self.grid_bits[1])
        w1 = np.zeros(shape)
        w0 = np.zeros(shape)
        np.add.at(
            w1, (self.coords[:, 0], self.coords[:, 1]), self.weights * self.labels
        )
        np.add.at(
            w0, (self.coords[:, 0], self.coords[:, 1]), self.weights * ~self.labels
        )
        return w0, w1


def grid_coords(grid_bits: Tuple[int, int]) -> np.ndarray:
    """All integer grid coordinates as an array of shape ``(2**nx * 2**ny, 2)`` in ``mask.ravel()`` order."""
    nx, ny = grid_bits
    xx, yy = np.meshgrid(np.arange(2**nx), np.arange(2**ny), indexing="ij")
    return np.stack([xx.ravel(), yy.ravel()], axis=1)


def sample_data(mask, train):
    """Build observations only for the selected flat grid indices."""
    bits = mask_grid_bits(mask)
    indices = np.arange(mask.size)[train] if isinstance(train, slice) else np.asarray(train)
    if indices.dtype == np.bool_:
        indices = np.arange(mask.size)[indices]
    labels = mask.ravel()[indices]
    coords = np.column_stack(np.unravel_index(np.where(indices < 0, indices + mask.size, indices), mask.shape))
    return GeometryDataset.from_samples(bits, coords, labels)


def mask_grid_bits(mask: np.ndarray) -> tuple[int, int]:
    """Validate a Boolean geometry grid and return its register widths."""
    if (
        mask.dtype != np.bool_
        or mask.ndim != 2
        or any(s < 2 or s & (s - 1) for s in mask.shape)
    ):
        raise ValueError(
            "mask must be Boolean with power of 2 2D dimensions >= 2."
        )
    return (
        int(mask.shape[0]).bit_length() - 1,
        int(mask.shape[1]).bit_length() - 1,
    )
