"""(k, n) visual-cryptography basis matrices (Eqs. 1-4).

The paper uses a (2, 3) threshold.  Both basis matrices have identical row
Hamming weight ``W`` so that a single share leaks nothing; the Boolean OR of
any ``k`` rows separates white (weight ``u``) from black (weight ``v``) with a
threshold ``d`` in between.
"""

from __future__ import annotations

import numpy as np


def basis_matrices(k: int, n: int):
    """Return ``(B0, B1, m, W, d)`` for the (k, n) threshold.

    * ``B0`` - white-pixel basis (all rows identical), shape ``(n, m)``.
    * ``B1`` - black-pixel basis (rows distinct), shape ``(n, m)``.
    * ``m``  - columns per pixel block; ``W`` - per-row Hamming weight.
    * ``d``  - recovery threshold (``u < d <= v``).
    """
    if (k, n) == (2, 3):
        m, w, d = 3, 1, 1.5
        b0 = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.uint8)
        b1 = np.eye(3, dtype=np.uint8)
        return b0, b1, m, w, d
    raise NotImplementedError(f"only (2, 3) VC is implemented, got (k={k}, n={n})")
