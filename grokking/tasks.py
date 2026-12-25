"""Pure CPU data generators. Targets at ignored positions equal -100."""

import random
from dataclasses import dataclass

import torch
from torch import Generator, Tensor

from .randomness import stream


@dataclass
class Batch:
    tokens: Tensor
    targets: Tensor
    carries: Tensor | None = None

    def select(self, index) -> "Batch":
        return Batch(
            self.tokens[index],
            self.targets[index],
            None if self.carries is None else self.carries[index],
        )


def modular(p: int, operation: str, random_state: int, fraction: float) -> tuple[Batch, Tensor]:
    """Lexicographic (a,b,=) grid and the original Python-shuffle train mask."""
    if p < 2 or not 0 < int(fraction * p * p) < p * p:
        raise ValueError("Need p >= 2 and nonempty train and test splits")
    x, y = torch.cartesian_prod(torch.arange(p), torch.arange(p)).T
    if operation == "rand":
        z = torch.randint(
            p, x.shape, generator=Generator().manual_seed(stream(random_state, "labels"))
        )
    elif operation == "asym_poly":
        z = (x * x + x * y + y) % p
    else:
        z = {"add": x + y, "subtract": x - y, "x2xyy2": x * x + x * y + y * y}[operation] % p
    order = list(range(len(x)))
    random.Random(random_state).shuffle(order)
    mask = torch.zeros(len(x), dtype=torch.bool)
    mask[order[: int(fraction * len(x))]] = True
    return Batch(torch.stack([x, y, torch.full_like(x, p)], 1), z), mask


def digits(n: int, rng: Generator, digits: int = 5) -> Batch:
    """Teacher forcing. The '=' position predicts the leading carry."""
    if digits < 1:
        raise ValueError("digits must be positive")
    x, y = torch.randint(10, (2, n, digits), generator=rng)
    ans = torch.zeros(n, digits + 1, dtype=torch.long)
    carry = torch.zeros_like(ans)
    for i in range(digits):
        total = x[:, -1 - i] + y[:, -1 - i] + carry[:, i]
        ans[:, -1 - i], carry[:, i + 1] = total % 10, total // 10
    ans[:, 0] = carry[:, -1]
    sign = torch.full((n, 1), 10)
    tokens = torch.cat([x, sign, y, sign + 1, ans], 1)
    target = torch.full_like(tokens, -100)
    target[:, -(digits + 2) : -1] = ans
    return Batch(tokens, target, carry)


def skip(n: int, rng: Generator, length: int, classes: int, force: int | None = None) -> Batch:
    """Predict the class of the one marked token, independently of position."""
    x = torch.randint(2, classes + 2, (n, length + 2), generator=rng)
    x[:, 0], x[:, -1] = 0, 1
    y = torch.randint(classes, (n,), generator=rng)
    if force is not None:
        if not 0 <= force < classes:
            raise ValueError("Invalid forced class")
        y.fill_(force)
    x[torch.arange(n), torch.randint(1, length + 1, (n,), generator=rng)] = classes + 2 + y
    return Batch(x, y)


def induction(
    n: int, rng: Generator, length: int, vocab: int, span: int, repeats: int, cutoff: int = 0
) -> Batch:
    """Copy one substring into each later interval. Score only predictable transitions."""
    if repeats < 2 or span < 2 or span * repeats > length - 1 or cutoff < 0:
        raise ValueError("Need repeats, span >= 2 and repeats * span < length; cutoff >= 0")
    x = torch.randint(1, vocab, (n, length), generator=rng)
    x[:, 0] = 0
    y = torch.full_like(x, -100)
    width = (length - 1) // repeats
    rows = torch.arange(n)[:, None]
    for i in range(repeats):
        start = 1 + i * width + torch.randint(width - span + 1, (n, 1), generator=rng)
        cols = start + torch.arange(span)
        if i == 0:
            source = x[rows, cols]
        else:
            x[rows, cols] = source
            y[rows, cols[:, :-1]] = source[:, 1:]
    y[:, :cutoff] = -100
    if not (y != -100).any(1).all():
        raise ValueError("cutoff removed all targets in a sequence")
    return Batch(x, y)
