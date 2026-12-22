"""Small causal transformer with paper-compatible state keys and scoped hooks."""

from contextlib import contextmanager
from math import sqrt
from typing import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def weight(*shape: int, scale: int) -> nn.Parameter:
    return nn.Parameter(torch.randn(*shape) / sqrt(scale))


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, head_dim: int, context: int, induction: bool):
        super().__init__()
        scale = head_dim if induction else width
        self.W_K, self.W_Q, self.W_V = (
            weight(heads, head_dim, width, scale=scale) for _ in range(3)
        )
        self.W_O = weight(width, heads * head_dim, scale=width)
        self.register_buffer("mask", torch.ones(context, context).tril())
        self.hook_k, self.hook_q, self.hook_v = (nn.Identity() for _ in range(3))
        self.hook_attn_pre, self.hook_attn = nn.Identity(), nn.Identity()
        self.hook_z, self.hook_result = nn.Identity(), nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        length = x.size(1)
        k = self.hook_k(torch.einsum("btd,hfd->bhtf", x, self.W_K))
        q = self.hook_q(torch.einsum("btd,hfd->bhtf", x, self.W_Q))
        v = self.hook_v(torch.einsum("btd,hfd->bhtf", x, self.W_V))
        scores = q @ k.transpose(-2, -1) / sqrt(k.size(-1))
        masked = scores.masked_fill(self.mask[:length, :length] == 0, -torch.inf)
        probs = self.hook_attn(self.hook_attn_pre(masked).softmax(-1))
        z = self.hook_z(probs @ v)
        if self.hook_result._forward_hooks:
            out = self.W_O.reshape(x.size(-1), *self.W_K.shape[:2])
            return self.hook_result(torch.einsum("bhtf,dhf->bhtd", z, out)).sum(1)
        return F.linear(z.transpose(1, 2).flatten(2), self.W_O)


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int, activation: str):
        super().__init__()
        self.W_in = weight(hidden, width, scale=width)
        self.b_in = nn.Parameter(torch.zeros(hidden))
        self.W_out = weight(width, hidden, scale=width)
        self.b_out = nn.Parameter(torch.zeros(width))
        self.activation = {"relu": F.relu, "gelu": F.gelu, "square": torch.square}[activation.lower()]
        self.hook_pre, self.hook_post = nn.Identity(), nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        h = self.hook_pre(F.linear(x, self.W_in, self.b_in))
        return F.linear(self.hook_post(self.activation(h)), self.W_out, self.b_out)


class Block(nn.Module):
    def __init__(self, width: int, hidden: int, activation: str, norm: bool, **attention):
        super().__init__()
        self.attn = Attention(width, **attention)
        self.mlp = MLP(width, hidden, activation) if hidden else None
        self.ln1 = nn.LayerNorm(width) if norm else nn.Identity()
        self.ln2 = nn.LayerNorm(width) if norm and hidden else nn.Identity()
        self.hook_resid_pre, self.hook_resid_mid, self.hook_resid_post = (
            nn.Identity() for _ in range(3)
        )
        self.hook_attn_out, self.hook_mlp_out = nn.Identity(), nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        a = self.attn(self.ln1(self.hook_resid_pre(x)))
        x = self.hook_resid_mid(x + self.hook_attn_out(a))
        if self.mlp is not None:
            x = x + self.hook_mlp_out(self.mlp(self.ln2(x)))
        return self.hook_resid_post(x)


class Transformer(nn.Module):
    """Use hidden=0 for attention-only."""

    def __init__(
        self,
        vocab: int,
        context: int,
        outputs: int,
        width: int = 128,
        heads: int = 4,
        layers: int = 1,
        hidden: int | None = None,
        head_dim: int | None = None,
        activation: str = "relu",
        norm: bool = False,
        sine: bool = False,
        induction: bool = False,
    ):
        super().__init__()
        if min(width, heads, layers) < 1 or (head_dim is None and width % heads):
            raise ValueError(
                "Use positive dimensions and width divisible by heads, or set head_dim"
            )
        self.embed, self.pos_embed, self.unembed = nn.Module(), nn.Module(), nn.Module()
        self.embed.W_E = weight(width, vocab, scale=width)
        if sine:
            angle = torch.arange(context)[:, None] / 10000 ** (
                torch.arange((width + 1) // 2) / width
            )
            pos = torch.stack([angle.cos(), angle.sin()], -1).flatten(1)[:, :width]
            self.pos_embed.register_buffer("W_pos", pos / sqrt(width))
        else:
            self.pos_embed.W_pos = weight(context, width, scale=width)
        self.blocks = nn.ModuleList(
            Block(
                width,
                4 * width if hidden is None else hidden,
                activation,
                norm,
                heads=heads,
                head_dim=head_dim or width // heads,
                context=context,
                induction=induction,
            )
            for _ in range(layers)
        )
        self.unembed.W_U = weight(width, outputs, scale=outputs)

    def forward(self, tokens: Tensor) -> Tensor:
        x = F.embedding(tokens, self.embed.W_E.T) + self.pos_embed.W_pos[: tokens.size(1)]
        for block in self.blocks:
            x = block(x)
        return self.readout(x)

    def readout(self, x: Tensor) -> Tensor:
        return x @ self.unembed.W_U


class SkipLookup(nn.Module):
    """The small QK/OV alternative from SkipTrigramOld."""

    def __init__(self, vocab: int, outputs: int, **kwargs):
        super().__init__()
        self.QK = weight(vocab, scale=vocab)
        self.OV = weight(vocab, outputs, scale=vocab)

    def forward(self, tokens: Tensor) -> Tensor:
        return torch.einsum("bt,btv->bv", self.QK[tokens].softmax(-1), self.OV[tokens])


@contextmanager
def capture(model: nn.Module, *names: str, gradients: bool = False) -> Iterator[dict]:
    """Capture selected activations and optional gradients. Leave other hooks intact."""
    cache, handles = {}, []

    def record(name):
        def hook(module, inputs, output):
            cache[name] = output.detach()
            if gradients and output.requires_grad:
                output.register_hook(lambda g: cache.update({name + "_grad": g.detach()}))

        return hook

    try:
        for name in names or [n for n, _ in model.named_modules() if ".hook_" in n]:
            handles.append(model.get_submodule(name).register_forward_hook(record(name)))
        yield cache
    finally:
        for handle in handles:
            handle.remove()
