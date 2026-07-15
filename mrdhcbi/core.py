"""Core MRDHCBI stages: encrypt, embed, extract, recover.

Pixel blocks are laid out horizontally: a binary image of shape ``(X, Y)``
becomes a ciphertext share of shape ``(X, Y * m)``, where columns
``y*m : (y+1)*m`` hold the block for original pixel ``(x, y)``.

Bit indexing uses a single row-major convention, ``p = x * Y + y``, shared by
:func:`embed_data` and :func:`extract_data` so the round trip is consistent.
"""

from __future__ import annotations

import numpy as np

from .vc import basis_matrices


def _prn(key: int, size: int) -> np.ndarray:
    """Reproducible pseudorandom binary sequence keyed on ``key``."""
    return np.random.default_rng(key).integers(0, 2, size=size, dtype=np.uint8)


def encrypt_image(bi: np.ndarray, k: int, n: int, seed: int | None = None) -> list[np.ndarray]:
    """Encrypt a binary image into ``n`` ciphertext shares (Eqs. 1-4).

    ``bi`` must contain only 0 (white) / 1 (black).  ``seed`` fixes the
    per-pixel column permutations for reproducibility; recovery does not depend
    on it.
    """
    bi = np.asarray(bi, dtype=np.uint8)
    if not np.isin(bi, (0, 1)).all():
        raise ValueError("binary image must contain only 0 and 1")
    b0, b1, m, _, _ = basis_matrices(k, n)
    x_rows, y_cols = bi.shape
    rng = np.random.default_rng(seed)
    shares = [np.zeros((x_rows, y_cols * m), dtype=np.uint8) for _ in range(n)]
    for x in range(x_rows):
        for y in range(y_cols):
            b = b1 if bi[x, y] else b0
            permuted = b[:, rng.permutation(m)]
            for i in range(n):
                shares[i][x, y * m : (y + 1) * m] = permuted[i]
    return shares


def embed_data(share: np.ndarray, secret: np.ndarray, key: int, k: int, n: int) -> np.ndarray:
    """Embed ``secret`` bits into one ciphertext share (Eq. 5).

    ``rd = secret XOR PRN(key)``; where ``rd == 0`` the block's first element is
    flipped, otherwise the block is left unchanged.  Capacity is ``X * Y`` bits.
    """
    _, _, m, _, _ = basis_matrices(k, n)
    x_rows, ym = share.shape
    y_cols = ym // m
    total = x_rows * y_cols

    secret = np.asarray(secret, dtype=np.uint8).ravel()
    if secret.size > total:
        raise ValueError(f"secret length {secret.size} exceeds capacity {total}")
    sd = np.zeros(total, dtype=np.uint8)
    sd[: secret.size] = secret
    rd = sd ^ _prn(key, total)

    marked = share.copy()
    for x in range(x_rows):
        for y in range(y_cols):
            if rd[x * y_cols + y] == 0:
                c1 = y * m
                marked[x, c1] = 1 - share[x, c1]
    return marked


def extract_data(
    marked_shares: list[np.ndarray], keys: list[int], k: int, n: int
):
    """Extract each share's secret and restore the ciphertext shares (Eqs. 6-7).

    Returns ``(secrets, restored)`` where ``secrets[s]`` is the bit vector from
    share ``s`` and ``restored[s]`` is its losslessly restored ciphertext.
    """
    _, _, m, w, _ = basis_matrices(k, n)
    x_rows, ym = marked_shares[0].shape
    y_cols = ym // m
    total = x_rows * y_cols

    secrets: list[np.ndarray] = []
    restored: list[np.ndarray] = []
    for marked, key in zip(marked_shares, keys):
        rd = np.ones(total, dtype=np.uint8)
        cbi = marked.copy()
        for x in range(x_rows):
            for y in range(y_cols):
                c1 = y * m
                h = int(marked[x, c1 : c1 + m].sum())
                if h != w:
                    rd[x * y_cols + y] = 0
                    cbi[x, c1] = 1 - marked[x, c1]
        secrets.append(rd ^ _prn(key, total))
        restored.append(cbi)
    return secrets, restored


def recover_image(restored_shares: list[np.ndarray], k: int, n: int) -> np.ndarray:
    """Recover the original binary image from ``k`` restored shares (Eq. 8)."""
    _, _, m, _, d = basis_matrices(k, n)
    x_rows, ym = restored_shares[0].shape
    y_cols = ym // m
    out = np.zeros((x_rows, y_cols), dtype=np.uint8)
    for x in range(x_rows):
        for y in range(y_cols):
            c1 = y * m
            obi = np.zeros(m, dtype=np.uint8)
            for share in restored_shares:
                obi |= share[x, c1 : c1 + m]
            out[x, y] = 1 if obi.sum() >= d else 0
    return out
