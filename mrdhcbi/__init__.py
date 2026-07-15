"""Multi-Party RDH in Ciphertext Binary Images via visual cryptography.

A pure-Python + NumPy implementation of:

    B. Chen, J. Yu, B. Feng, W. Lu, J. Cai,
    "Multi-Party Reversible Data Hiding in Ciphertext Binary Images Based on
    Visual Cryptography," IEEE Signal Processing Letters, 32:1560-1564, 2025.
    doi:10.1109/LSP.2025.3557273

Multiple data hiders independently embed secrets into ciphertext shares of a
binary image; the original is recovered losslessly from any ``k`` of ``n``
marked shares.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import core, metrics, vc

__version__ = "0.1.0"


def bytes_to_bits(data: bytes) -> np.ndarray:
    """Encode bytes as an MSB-first uint8 bit array."""
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Decode an MSB-first bit array (length a multiple of 8) into bytes."""
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    if bits.size % 8:
        raise ValueError("bit array length must be a multiple of 8")
    return np.packbits(bits).tobytes()


@dataclass
class MRDHCBIScheme:
    """A configured (``k``, ``n``)-threshold MRDHCBI scheme."""

    k: int = 2
    n: int = 3

    def encrypt(self, bi, seed=None):
        """Owner: encrypt a binary image into ``n`` ciphertext shares."""
        return core.encrypt_image(bi, self.k, self.n, seed)

    def embed(self, share, secret, key):
        """Data hider: embed ``secret`` bits into one share."""
        return core.embed_data(share, secret, key, self.k, self.n)

    def extract(self, marked_shares, keys):
        """Receiver: recover each secret and restore the shares."""
        return core.extract_data(marked_shares, keys, self.k, self.n)

    def recover(self, restored_shares):
        """Receiver: recover the original binary image from ``k`` shares."""
        return core.recover_image(restored_shares, self.k, self.n)

    def capacity(self, image_shape) -> int:
        """Per-hider embedding capacity in bits."""
        return metrics.embedding_rate(image_shape)


__all__ = [
    "MRDHCBIScheme",
    "bits_to_bytes",
    "bytes_to_bits",
    "core",
    "metrics",
    "vc",
]
