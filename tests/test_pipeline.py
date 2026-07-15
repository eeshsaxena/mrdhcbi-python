import itertools

import numpy as np
import pytest

from mrdhcbi import MRDHCBIScheme, bits_to_bytes, bytes_to_bits, metrics


def test_encrypt_shape_and_security(binary_image):
    scheme = MRDHCBIScheme()
    shares = scheme.encrypt(binary_image, seed=0)
    x, y = binary_image.shape
    assert len(shares) == 3
    for s in shares:
        assert s.shape == (x, y * 3)
        # every pixel block has weight W=1 -> individual share reveals nothing
        blocks = s.reshape(x, y, 3).sum(axis=2)
        assert np.all(blocks == 1)


def test_full_pipeline_lossless_all_pairs(binary_image):
    scheme = MRDHCBIScheme()
    x, y = binary_image.shape
    cap = scheme.capacity(binary_image.shape)
    shares = scheme.encrypt(binary_image, seed=7)

    keys = [1001, 2002, 3003]
    rng = np.random.default_rng(42)
    secrets = [rng.integers(0, 2, cap, dtype=np.uint8) for _ in range(3)]
    marked = [scheme.embed(shares[i], secrets[i], keys[i]) for i in range(3)]

    # any k=2 of the n=3 marked shares must recover everything
    for idx in itertools.combinations(range(3), 2):
        subset = [marked[i] for i in idx]
        subkeys = [keys[i] for i in idx]
        recovered_secrets, restored = scheme.extract(subset, subkeys)
        for j, i in enumerate(idx):
            assert np.array_equal(recovered_secrets[j], secrets[i])
            assert np.array_equal(restored[j], shares[i])
        bi_out = scheme.recover(restored)
        assert np.array_equal(bi_out, binary_image)


def test_one_bit_per_pixel_capacity(binary_image):
    scheme = MRDHCBIScheme()
    assert scheme.capacity(binary_image.shape) == binary_image.size


def test_over_capacity_rejected(binary_image):
    scheme = MRDHCBIScheme()
    share = scheme.encrypt(binary_image, seed=1)[0]
    too_long = np.zeros(binary_image.size + 1, dtype=np.uint8)
    with pytest.raises(ValueError):
        scheme.embed(share, too_long, key=5)


def test_bytes_message_roundtrip(binary_image):
    scheme = MRDHCBIScheme()
    shares = scheme.encrypt(binary_image, seed=3)
    message = b"hi!"
    bits = bytes_to_bits(message)
    marked = scheme.embed(shares[0], bits, key=99)
    secrets, _ = scheme.extract([marked], [99])
    assert bits_to_bytes(secrets[0][: bits.size]) == message


def test_reject_non_binary_image():
    scheme = MRDHCBIScheme()
    with pytest.raises(ValueError):
        scheme.encrypt(np.array([[0, 2], [1, 0]], dtype=np.uint8))


def test_bit_error_rate_zero_on_match(binary_image):
    scheme = MRDHCBIScheme()
    shares = scheme.encrypt(binary_image, seed=2)
    cap = scheme.capacity(binary_image.shape)
    secret = np.random.default_rng(0).integers(0, 2, cap, dtype=np.uint8)
    marked = scheme.embed(shares[0], secret, key=11)
    secrets, _ = scheme.extract([marked], [11])
    assert metrics.bit_error_rate(secrets[0], secret) == 0.0
