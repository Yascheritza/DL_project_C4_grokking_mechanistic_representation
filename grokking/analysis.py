"""Real orthonormal Fourier analysis of modular addition. All projections use CPU doubles."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Callable, Iterable

import torch
from torch import Tensor
from torch.nn import functional as F

from .engine import Run, check_run, evaluating, load
from .model import Transformer, capture
from .tasks import modular


def basis(p: int) -> Tensor:
    """Rows: DC, cos(1), sin(1), ... . Nyquist has no sine for even p."""
    phase = 2 * torch.pi * torch.arange(p, dtype=torch.float64) / p
    rows = [torch.ones_like(phase)]
    for k in range(1, p // 2 + 1):
        rows.append((k * phase).cos())
        if 2 * k != p:
            rows.append((k * phase).sin())
    return F.normalize(torch.stack(rows), dim=1)


def fft2d(x: Tensor, b: Tensor) -> Tensor:
    """Transform the leading p² grid in lexicographic order, preserving trailing axes."""
    p = len(b)
    return torch.einsum("ia,jb,abk->ijk", b, b, x.to(b).reshape(p, p, -1)).reshape_as(x)


def top_terms(x: Tensor, k: int = 10) -> list[dict]:
    """Largest coefficients of a single p × p transformed map and their energy shares."""
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise ValueError("Expected a square coefficient matrix")
    energy = x.flatten().square()
    share = energy / energy.sum().clamp_min(1e-30)
    indices = energy.argsort(descending=True)[:k]
    return [
        dict(
            row=i // len(x),
            col=i % len(x),
            value=float(x.flatten()[i]),
            share=float(share[i]),
            cumulative=float(cum),
        )
        for i, cum in zip(indices.tolist(), share[indices].cumsum(0))
    ]


def clusters(acts: Tensor, b: Tensor, threshold: float = 0.85) -> dict:
    """Fraction of centered energy in each frequency's linear and quadratic terms."""
    p = len(b)
    a = acts.to(b)
    coeff = fft2d(a - a.mean(0), b).reshape(p, p, -1)
    energy = coeff.square()
    total = energy.sum((0, 1))
    fractions = []
    for k in range(1, p // 2 + 1):
        sl = slice(2 * k - 1, 2 * k + 1)
        power = energy[sl, sl].sum((0, 1)) + energy[0, sl].sum(0) + energy[sl, 0].sum(0)
        fractions.append(power / total.clamp_min(1e-30))
    scores = torch.stack(fractions)
    best, idx = scores.max(0)
    raw = torch.where(total > 0, idx + 1, -1)
    return dict(
        neuron_spectrum=coeff,
        explained=scores,
        neuron_frac_explained=best,
        neuron_freqs_original=raw,
        neuron_freqs=torch.where(best >= threshold, raw, -1),
    )


def scores(z: Tensor, y: Tensor) -> tuple[float, float]:
    return float(F.cross_entropy(z, y)), float((z.argmax(-1) == y).double().mean())


def projections(
    logits: Tensor, train: Tensor, keys: Iterable[int], *, all_frequencies: bool = True
) -> dict:
    """Project onto cos/sin(k(a+b)) and normalized cos(k(a+b-c)) separately."""
    z = logits.detach().cpu().double()
    train = train.cpu()
    p = z.size(1)
    if (
        z.shape != (p * p, p)
        or train.shape != (p * p,)
        or train.dtype != torch.bool
        or not train.any()
        or train.all()
    ):
        raise ValueError("Expected (p², p) logits and nontrivial boolean train mask")
    b = basis(p)
    x = torch.arange(p)
    y = (x[:, None] + x).flatten() % p
    keys = sorted(set(map(int, keys)))
    if not keys or keys[0] < 1 or keys[-1] > p // 2:
        raise ValueError("Select frequencies between 1 and p//2")
    # Average over all pairs with the same sum. Every sum occurs p times.
    means = torch.zeros(p, p, dtype=z.dtype).index_add_(0, y, z) / p
    result = {"key_freqs": keys}
    restricted = torch.zeros_like(means)
    cube = torch.zeros_like(means)
    coeffs, excluded = [], []
    for k in range(1, p // 2 + 1):
        rows = b[2 * k - 1 : 2 * k + 1]
        plane = rows.T @ (rows @ means)
        direction = b[2 * k - 1][(x[:, None] - x) % p] / p
        coef = (direction * means).sum() * p
        coeffs.append(coef)
        line = coef * direction
        if k in keys:
            restricted += plane
            cube += line
        if all_frequencies or k in keys:
            excluded.append(k)
            for label, part in [("2D", plane), ("3D", line)]:
                loss, acc = scores(z[train] - part[y[train]], y[train])
                result.setdefault("excluded_loss_" + label, []).append(loss)
                result.setdefault("excluded_acc_" + label, []).append(acc)
    result["frequencies"] = excluded
    result["cos_coeffs"] = torch.stack(coeffs)
    result["cos_sim"] = result["cos_coeffs"] / z.norm().clamp_min(1e-30)
    for label, part in [("2D", restricted), ("3D", cube)]:
        loss, acc = scores(z[train] - part[y[train]], y[train])
        result[f"excluded_loss_{label}_full"] = loss
        result[f"excluded_acc_{label}_full"] = acc
    trig = restricted[y]
    trig += (z - trig).mean(0)
    for label, mask in [("train", train), ("test", ~train), ("all", slice(None))]:
        result[label + "_loss"], result[label + "_acc"] = scores(z[mask], y[mask])
        suffix = "" if label == "all" else "_" + label
        result["trig_loss" + suffix], result["trig_acc" + suffix] = scores(trig[mask], y[mask])
    result["ratio"] = result["test_loss"] / result["trig_loss"] if result["trig_loss"] else None
    return result


@contextmanager
def ablate(run: Run, layer: int, component: str = "block", *, head: int | None = None):
    """Temporarily bypass a block or zero an attention, head or MLP contribution."""
    model = run.model
    if not isinstance(model, Transformer) or not -len(model.blocks) <= layer < len(model.blocks):
        raise ValueError("Select an existing Transformer layer")
    block = model.blocks[layer]
    if component != "head" and head is not None:
        raise ValueError("Only component='head' accepts a head index")
    if component == "block":
        target = block
    elif component == "attention":
        target = block.hook_attn_out
    elif component == "mlp" and block.mlp is not None:
        target = block.hook_mlp_out
    elif component == "head":
        if head is None or not 0 <= head < block.attn.W_Q.shape[0]:
            raise ValueError("Select an existing attention head")
        target = block.attn.hook_z
    else:
        raise ValueError("Choose block, attention, head or an existing mlp")

    def intervene(module, inputs, output):
        if component == "block":
            return inputs[0]
        if component == "head":
            result = output.clone()
            result[:, head] = 0
            return result
        return torch.zeros_like(output)

    handle = target.register_forward_hook(intervene)
    try:
        yield run
    finally:
        handle.remove()


@torch.no_grad()
def analyze_run(
    run: Run,
    keys: Iterable[int] | None = None,
    *,
    threshold: float = 0.85,
    plot: bool = True,
    details: bool = True,
    all_frequencies: bool = True,
    chunk: int = 512,
    layer: int = -1,
) -> dict:
    """Cluster neurons in one block (last by default), always project final logits."""
    c, m = run.config, run.model
    if c.get("custom_data"):
        raise ValueError("Custom datasets need an explicit grid for projections()")
    if c["task"] != "modular" or c["params"]["operation"] != "add":
        raise ValueError("These projections assume addition modulo p")
    transformer = isinstance(m, Transformer)
    if not transformer and (details or keys is None):
        raise ValueError("Custom models require details=False and explicit frequency keys")
    if transformer:
        if not -len(m.blocks) <= layer < len(m.blocks):
            raise ValueError("Invalid Transformer layer index")
        layer %= len(m.blocks)
        block = m.blocks[layer]
    grid, train = modular(**c["params"], random_state=c["random_state"])
    p = c["params"]["p"]
    b = basis(p)
    device = next(m.parameters()).device
    names = [f"blocks.{layer}.{suffix}" for suffix in (
        "mlp.hook_post", "mlp.hook_pre", "attn.hook_attn", "attn.hook_attn_pre"
    )]
    need_acts = details or keys is None
    if need_acts and block.mlp is None:
        raise ValueError("Automatic clustering requires an MLP")
    zs, post, pre, attn, scores_a = [], [], [], [], []
    with evaluating(m):
        with capture(m, *names) if need_acts else nullcontext() as cache:
            for tokens in grid.tokens.split(chunk):
                logits = m(tokens.to(device))
                if logits.ndim == 3:
                    logits = logits[:, -1]
                if logits.ndim != 2 or logits.shape[1] < p:
                    raise ValueError("Expected [batch, classes] or [batch, tokens, classes] with at least p classes")
                zs.append(logits[:, :p].cpu())
                if need_acts:
                    post.append(cache[names[0]][:, -1].cpu().clone())
                    if details:
                        pre.append(cache[names[1]][:, -1].cpu().clone())
                        attn.append(cache[names[2]][:, :, -1, :].cpu().clone())
                        scores_a.append(cache[names[3]][:, :, -1, 0].cpu().clone())
    z = torch.cat(zs).double()
    out = {}
    if need_acts:
        acts = torch.cat(post)
        groups = clusters(acts, b, threshold)
        if keys is None:
            raw = groups["neuron_freqs_original"]
            keys = raw[raw > 0].unique().tolist()
            if not keys:
                raise ValueError("No varying neurons. Supply keys explicitly.")
        if details:
            out.update(
                groups, neuron_acts=acts, neuron_pre=torch.cat(pre), attention=torch.cat(attn)
            )
    out.update(projections(z, train, keys, all_frequencies=all_frequencies))
    params = {name: float(w.cpu().double().square().sum()) for name, w in m.named_parameters()}
    out.update(
        step=run.step,
        sum_sq_weights=params,
        total_weights=sum(params.values()),
    )
    if transformer:
        out["layer"] = layer
        e = m.embed.W_E[:, :p].cpu().double()
        out["fourier_embedding"] = (e @ b.T).norm(dim=0)
    if details:
        a = block.attn
        weights = m.unembed.W_U[:, :p].T @ block.mlp.W_out
        out.update(
            logits=z,
            train_mask=train,
            labels=grid.targets,
            basis=b,
            fourier_logits=fft2d(z, b).norm(dim=1).reshape(p, p),
            W_L=weights.cpu(),
            fourier_readout=b @ weights.cpu().double(),
            direct_readout=layer == len(m.blocks) - 1,
        )
        if layer == 0 and isinstance(block.ln1, torch.nn.Identity):
            resid = (m.embed.W_E[:, -1] + m.pos_embed.W_pos[2]).cpu().double()
            qk = torch.einsum("d,hfd,hfm,mv->hv", resid, a.W_Q.cpu().double(), a.W_K.cpu().double(), e)
            o = a.W_O.reshape(a.W_O.size(0), *a.W_V.shape[:2]).permute(1, 0, 2)
            out.update(W_attn=qk, fourier_attention=qk @ b.T,
                       W_neur=(block.mlp.W_in @ o @ a.W_V @ m.embed.W_E[:, :p]).cpu())
        else:
            # Contextual keys and queries depend on both operands.
            out["score_spectrum"] = fft2d(torch.cat(scores_a), b).reshape(p, p, -1).permute(2, 0, 1)
    if plot:
        from .plots import snapshot

        out["figures"] = snapshot(out)
    return out


def trajectory(
    runs: Iterable[Run], keys: Iterable[int], *, plot: bool = True, all_frequencies: bool = True,
    layer: int = -1,
) -> list[dict]:
    """Use one fixed set of frequencies, one model pass per checkpoint."""
    keys = list(keys)
    rows = [
        analyze_run(r, keys, layer=layer, details=False, plot=False, all_frequencies=all_frequencies)
        for r in runs
    ]
    if plot:
        from .plots import progress

        progress(rows)
    return rows


def checkpoints(
    folder: str | Path,
    *,
    device: str = "auto",
    keys=None,
    model_factory: Callable | None = None,
    layer: int = -1,
    plot: bool = True,
    all_frequencies: bool = True,
) -> list[dict]:
    """Analyze a directory of saved weights without running the optimizer."""
    files = sorted(Path(folder).glob("step_*.pt"))
    if not files:
        raise FileNotFoundError("No step_*.pt snapshots")
    last = load(files[-1], device, model_factory=model_factory)

    def checked_runs():
        for path in files:
            run = last if path == files[-1] else load(path, device, model_factory=model_factory)
            check_run(last, run.run_id, run.config)
            yield run

    if keys is None:
        keys = analyze_run(last, layer=layer, plot=False, details=False, all_frequencies=False)["key_freqs"]
    return trajectory(
        checked_runs(), keys, plot=plot, all_frequencies=all_frequencies, layer=layer
    )


def project_term(values: Tensor, first: int, second: int, b: Tensor) -> Tensor:
    """Project a p² × ... tensor onto a single separable real Fourier component."""
    direction = torch.outer(b[first], b[second]).flatten()
    flat = values.to(b).reshape(len(direction), -1)
    return (direction[:, None] * (direction @ flat)).reshape_as(values)


def sum_components(
    values: Tensor, frequency: int, b: Tensor, *, coefficients: bool = False
) -> Tensor:
    """Separate cos and sin projections on x+y. Nyquist returns only cosine."""
    p = len(b)
    if not 1 <= frequency <= p // 2:
        raise ValueError("Invalid frequency")
    x = torch.arange(p, device=b.device)
    sums = (x[:, None] + x).flatten() % p
    dirs = b[2 * frequency - 1 : 2 * frequency + 1, sums] / p**0.5
    coefs = dirs @ values.to(b).reshape(p * p, -1)
    if coefficients:
        return coefs.reshape(len(dirs), *values.shape[1:])
    return (dirs[:, :, None] * coefs[:, None, :]).reshape(len(dirs), *values.shape)


def save_analysis(result: dict | list, path: str | Path) -> None:
    """Persist tensors and scalar metrics only. Regenerate figures on demand."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(result, dict):
        result = {k: v for k, v in result.items() if k != "figures"}
    torch.save(result, path)


def load_analysis(path: str | Path) -> dict | list:
    """Read metrics without constructing a model."""
    return torch.load(path, weights_only=True, map_location="cpu")
