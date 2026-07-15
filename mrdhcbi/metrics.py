"""Correctness / capacity metrics for MRDHCBI."""

from __future__ import annotations

import numpy as np


def bit_error_rate(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of differing bits between two equal-length bit vectors."""
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    if a.size != b.size:
        raise ValueError("bit vectors must have equal length")
    return float(np.mean(a != b))


def pixel_error_rate(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of differing pixels between two images."""
    return float(np.mean(np.asarray(a) != np.asarray(b)))


def embedding_rate(image_shape: tuple[int, int]) -> int:
    """Per-hider capacity in bits (one bit per original pixel)."""
    x_rows, y_cols = image_shape
    return x_rows * y_cols
