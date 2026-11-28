import random
import zlib

import numpy as np


def set_seed(n: int) -> None:
    random.seed(n)
    np.random.seed(n)
    try:
        import torch
        torch.manual_seed(n)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(n)
    except Exception:
        pass


def stable_hash(*parts) -> int:
    """Process-independent int hash (python's hash() is salted)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode())
