"""Compatibility imports for the common circuit layer."""

from qlbm.components.common.polynomial_arithmetic import (
    AccumulatorStats,
    IntPolynomial,
    bit_expansion,
    fourier_accumulator,
    polynomial_range_bound,
    signed_register_width,
)

__all__ = [
    "IntPolynomial",
    "bit_expansion",
    "signed_register_width",
    "polynomial_range_bound",
    "AccumulatorStats",
    "fourier_accumulator",
]
