"""Shared validation for models."""

import numpy as np


def integer_option(name: str, value: int, low: int, high: int) -> int:
    """Validate bounded integer configuration."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not low <= value <= high
    ):
        raise ValueError(f"{name} must be an integer in [{low}, {high}].")
    return int(value)


def positive_option(name: str, value: float) -> float:
    """Require a finite positive scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite positive number.")
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return result


def observations(dataset):
    """Copy effective observations with safely normalized relative weights."""
    if sum(dataset.grid_bits) > 20:
        raise ValueError("These research models support at most 20 total grid bits.")
    keep = dataset.weights > 0
    weights = dataset.weights[keep].copy()
    weights /= weights.max()
    weights /= weights.sum()
    return dataset.coords[keep].copy(), dataset.labels[keep].copy(), weights


def coordinate_bits(coords: np.ndarray, grid_bits) -> np.ndarray:
    """Return little endian coordinate bits in the oracle variable order."""
    return np.column_stack(
        [(coords[:, d] >> b) & 1 for d, n in enumerate(grid_bits) for b in range(n)]
    )
