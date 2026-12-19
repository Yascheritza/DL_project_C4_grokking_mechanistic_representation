"""Independent, repeatable random streams. Do not perturb the caller's RNGs."""

import random
from contextlib import contextmanager

import numpy as np
import torch


def stream(random_state: int, name: str, index: int = 0) -> int:
    """Derive a stable seed independent of call order and Python hash randomization."""
    if not isinstance(random_state, int) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer")
    names = (
        "model",
        "train",
        "test",
        "shuffle",
        "stream",
        "update",
        "metrics",
        "labels",
        "callback",
    )
    seq = np.random.SeedSequence(random_state, spawn_key=(names.index(name), index))
    return int(seq.generate_state(1, dtype=np.uint64)[0]) % (2**63 - 1)


@contextmanager
def isolated(seed: int, device: torch.device):
    """Cover Python, NumPy global RNG and PyTorch CPU plus the selected accelerator."""
    py, numpy = random.getstate(), np.random.get_state()
    mps = device.type == "mps"
    cuda = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    if mps:
        state = torch.mps.get_rng_state()
    with torch.random.fork_rng(devices=cuda):
        try:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            if cuda:
                with torch.cuda.device(cuda[0]):
                    torch.cuda.manual_seed(seed)
            if mps:
                torch.mps.manual_seed(seed)
            yield
        finally:
            random.setstate(py)
            np.random.set_state(numpy)
            if mps:
                torch.mps.set_rng_state(state)
