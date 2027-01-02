"""Named, order-independent RNG streams.

Every stochastic event (one agent's action in one phase, one tie-break, one
opponent reply...) gets its own generator derived from (seed, *keys), so results
do not depend on how work is batched or on any global RNG.
"""
import hashlib

import numpy as np


def derive_seed(seed: int, *keys) -> int:
    text = repr((int(seed),) + tuple(str(k) for k in keys)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def derive_rng(seed: int, *keys) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(derive_seed(seed, *keys)))
