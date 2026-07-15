# mrdhcbi (Python)

A pure-Python + NumPy implementation of:

> B. Chen, J. Yu, B. Feng, W. Lu, J. Cai,
> **"Multi-Party Reversible Data Hiding in Ciphertext Binary Images Based on Visual Cryptography"**,
> *IEEE Signal Processing Letters*, vol. 32, pp. 1560-1564, 2025.
> DOI: [10.1109/LSP.2025.3557273](https://doi.org/10.1109/LSP.2025.3557273)

A runnable Python port (a companion MATLAB version lives in
[`mrdhcbi-matlab`](https://github.com/eeshsaxena/mrdhcbi-matlab)). Multiple data
hiders independently embed secrets into ciphertext shares of a binary image;
the original is recovered **losslessly** from any `k` of `n` marked shares.

## Overview

```
Owner        : binary image --[visual cryptography (k,n)]--> n ciphertext shares
Data hider i : share i + secret_i --[embed]--> marked share i
Receiver     : any k marked shares --[extract]--> secrets + restored shares
                                   --[recover]--> original binary image (lossless)
```

- **Visual cryptography (k, n)** - each pixel expands into an `m`-column block
  via basis matrices `B0`/`B1` with equal row Hamming weight `W`, so a single
  share leaks nothing. The Boolean OR of any `k` restored blocks separates
  white (weight `u`) from black (weight `v`) at threshold `d`.
- **Embedding** (Eq. 5) - `rd = secret XOR PRN(key)`; where `rd == 0` the block's
  first element is flipped, giving **one bit per original pixel** per hider.
- **Extraction** (Eqs. 6-7) - a block whose weight differs from `W` decodes
  `rd = 0` and is restored by flipping its first element back.

The paper's setting is the **(2, 3)** threshold, which is what this package
implements.

## Install

```bash
pip install -e .
```

Requires Python >= 3.9 and NumPy. Test with `pip install -e .[test] && pytest`.

## Quick start

```python
import numpy as np
from mrdhcbi import MRDHCBIScheme, bytes_to_bits, bits_to_bytes

scheme = MRDHCBIScheme(k=2, n=3)
bi = (np.random.rand(64, 64) > 0.5).astype(np.uint8)  # binary image

# Owner: encrypt into 3 shares.
shares = scheme.encrypt(bi, seed=7)

# Data hider: embed a secret into a share.
bits = bytes_to_bits(b"hello")
marked = scheme.embed(shares[0], bits, key=1001)

# Receiver: extract + restore, then recover the image from any k=2 shares.
secrets, restored = scheme.extract([marked], [1001])
assert bits_to_bytes(secrets[0][:bits.size]) == b"hello"
```

See [`examples/demo.py`](examples/demo.py) for a full 3-hider, 2-of-3 walkthrough.

## Package layout

| Module | Implements |
|--------|------------|
| `mrdhcbi.vc` | (k, n) visual-cryptography basis matrices (Eqs. 1-4) |
| `mrdhcbi.core` | `encrypt_image`, `embed_data` (Eq. 5), `extract_data` (Eqs. 6-7), `recover_image` (Eq. 8) |
| `mrdhcbi.metrics` | bit / pixel error rate, embedding rate |
| `mrdhcbi.MRDHCBIScheme` | high-level (k, n) orchestration |

## Verified

`tests/test_pipeline.py` verifies, over every C(3, 2) share combination:
each hider's secret is recovered bit-exact, every ciphertext share is restored
losslessly, and the original binary image is recovered pixel-for-pixel.
`tests/test_vc.py` checks the security property (equal row weights) and the
white/black OR-weight separation.

## Reference

```bibtex
@article{chen2025mrdhcbi,
  author  = {Chen, Bing and Yu, Jingkun and Feng, Bingwen and Lu, Wei and Cai, Jun},
  title   = {Multi-Party Reversible Data Hiding in Ciphertext Binary Images
             Based on Visual Cryptography},
  journal = {IEEE Signal Processing Letters},
  year    = {2025},
  volume  = {32},
  pages   = {1560--1564},
  doi     = {10.1109/LSP.2025.3557273}
}
```
