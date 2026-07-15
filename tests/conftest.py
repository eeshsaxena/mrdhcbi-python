import numpy as np
import pytest


@pytest.fixture
def binary_image():
    """32x32 binary image: a filled rectangle plus a diagonal (deterministic)."""
    x, y = 32, 32
    img = np.zeros((x, y), dtype=np.uint8)
    img[8:24, 8:24] = 1
    for i in range(x):
        img[i, i] = 1
    return img
