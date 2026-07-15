import numpy as np
import pytest

from mrdhcbi import vc


def test_basis_matrices_23():
    b0, b1, m, w, d = vc.basis_matrices(2, 3)
    assert m == 3 and w == 1 and d == 1.5
    # equal per-row weight (security: a single share leaks nothing)
    assert b0.sum(axis=1).tolist() == [1, 1, 1]
    assert b1.sum(axis=1).tolist() == [1, 1, 1]


def test_white_vs_black_or_weights():
    b0, b1, _, _, _ = vc.basis_matrices(2, 3)
    # OR of any 2 rows: white -> weight 1 (u), black -> weight 2 (v)
    for i in range(3):
        for j in range(i + 1, 3):
            assert int((b0[i] | b0[j]).sum()) == 1
            assert int((b1[i] | b1[j]).sum()) == 2


def test_unsupported_threshold():
    with pytest.raises(NotImplementedError):
        vc.basis_matrices(3, 5)
