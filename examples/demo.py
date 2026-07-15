"""End-to-end (2, 3)-threshold MRDHCBI demo on a synthetic binary image."""

from __future__ import annotations

import numpy as np

from mrdhcbi import MRDHCBIScheme, bits_to_bytes, bytes_to_bits, metrics


def make_binary_image(x: int = 64, y: int = 64) -> np.ndarray:
    img = np.zeros((x, y), dtype=np.uint8)
    img[x // 4 : 3 * x // 4, y // 4 : 3 * y // 4] = 1
    for i in range(min(x, y)):
        img[i, i] = 1
    return img


def main() -> None:
    bi = make_binary_image()
    scheme = MRDHCBIScheme(k=2, n=3)
    shares = scheme.encrypt(bi, seed=7)
    print(f"binary image {bi.shape}, per-hider capacity {scheme.capacity(bi.shape)} bits")

    # Each of the 3 data hiders embeds an independent message.
    keys = [1001, 2002, 3003]
    messages = [f"hider-{i}-data".encode() for i in range(3)]
    marked = []
    for i, share in enumerate(shares):
        bits = bytes_to_bits(messages[i])
        marked.append(scheme.embed(share, bits, keys[i]))
        print(f"  share {i}: embedded {bits.size} bits")

    # Receiver uses only shares 0 and 2 (k=2 of n=3).
    have = [0, 2]
    secrets, restored = scheme.extract([marked[i] for i in have], [keys[i] for i in have])
    for j, i in enumerate(have):
        nbits = bytes_to_bits(messages[i]).size
        assert bits_to_bytes(secrets[j][:nbits]) == messages[i]
        assert np.array_equal(restored[j], shares[i])
    print(f"recovered secrets + restored ciphertext from shares {have}: OK")

    bi_out = scheme.recover(restored)
    per = metrics.pixel_error_rate(bi, bi_out)
    print(f"lossless recovery: {np.array_equal(bi_out, bi)} (pixel error rate {per})")


if __name__ == "__main__":
    main()
