"""Real orthonormal Fourier analysis of modular arithmetic. All projections use CPU doubles."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Callable, Iterable

import torch
from torch import Tensor
from torch.nn import functional as F

from .engine import Run, check_run, evaluating, initial_snapshot, load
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


def frequency_power(energy: Tensor) -> Tensor:
    """Sum each sine/cosine pair on the diagonal and axes, excluding DC."""
    powers = []
    for k in range(1, len(energy) // 2 + 1):
        sl = slice(2 * k - 1, 2 * k + 1)
        powers.append(energy[sl, sl].sum((0, 1)) + energy[0, sl].sum(0) + energy[sl, 0].sum(0))
    return torch.stack(powers)


def clusters(acts: Tensor, b: Tensor, threshold: float = 0.85) -> dict:
    """Fraction of centered energy in each frequency's linear and quadratic terms."""
    p = len(b)
    a = acts.to(b)
    coeff = fft2d(a - a.mean(0), b).reshape(p, p, -1)
    energy = coeff.square()
    total = energy.sum((0, 1))
    scores = frequency_power(energy) / total.clamp_min(1e-30)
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
    result["ratio"] = result["test_loss"] / result["trig_loss_test"] if result["trig_loss_test"] else None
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
    if not rows:
        raise ValueError("Provide at least one run")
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


def first_step(rows, key, threshold=0.1, *, above=False):
    for row in rows:
        reached = row[key] >= threshold if above else row[key] <= threshold
        if reached:
            return row["step"]
    return None


def lock_step(steps, overlaps):
    start = None
    for step, overlap in reversed(list(zip(steps, overlaps, strict=True))):
        if overlap != 1:
            break
        start = step
    return start


def freq_energy_map(fourier_logits):
    energy = fourier_logits.double().square()
    energy[0, 0] = 0
    total = float(energy.sum())
    return {
        k: power / total if total > 1e-30 else 0.0
        for k, power in enumerate(frequency_power(energy).tolist(), 1)
    }


def lab_frequencies(result):
    """Select post-hoc addition frequencies consistently for all LAB conditions."""
    freq = result["neuron_freqs"]
    clean = sorted(freq[freq > 0].unique().tolist())
    energy = freq_energy_map(result["fourier_logits"])
    strong = [k for k, share in energy.items() if share >= 0.02]
    if clean:
        keys, source = clean, "neurons>=0.85"
    elif strong:
        keys, source = strong, "logits>=2%"
    else:
        keys, source = sorted(sorted(energy, key=energy.get, reverse=True)[:4]), "top4_logits"
    return dict(eval_freqs=keys, freq_source=source, K_clean=len(clean), K_logit=len(strong),
                eta_eval=sum(energy[k] for k in keys))


def _sample_interval(rows):
    gaps = {b["step"] - a["step"] for a, b in zip(rows, rows[1:])}
    if not gaps:
        return None
    return gaps.pop() if len(gaps) == 1 else "irregular"


def lab_metrics(history, curve=None):
    """Use history for standard scores and matched p-class snapshots for spectral gaps."""
    train = first_step(history, "train_loss", 1e-3)
    test = first_step(history, "test_loss", 0.1)
    start = stable = None
    exits = 0
    for row in history:
        if row["test_loss"] <= 0.1:
            if start is None:
                start = row["step"]
            if stable is None and row["step"] - start >= 1000:
                stable = start
        else:
            if start is not None and row["test_loss"] > 0.1:
                exits += 1
            start = None
    last = history[-1]
    result = dict(
        T_train=train, T_test=test, T_stable=stable,
        test_minus_train=test-train if None not in (train, test) else None,
        T_train_acc95=first_step(history, "train_acc", 0.95, above=True),
        T_acc95=first_step(history, "test_acc", 0.95, above=True),
        N_exits=exits if test is not None else None,
        max_loss_after_test=max((r["test_loss"] for r in history
                                 if test is not None and r["step"] > test), default=None),
        final_train_acc=last["train_acc"], final_test_acc=last["test_acc"],
        final_train_loss=last["train_loss"], final_test_loss=last["test_loss"],
        history_every=_sample_interval(history),
    )
    if curve is not None:
        sampled = curve if len(curve) > 1 else []
        t = first_step(sampled, "test_loss", 0.1)
        restricted = first_step(sampled, "trig_loss_test", 0.1)
        low = min((r["excluded_loss_2D_full"] for r in sampled if 500 <= r["step"] <= 2000),
                  default=None)
        late = [r for r in sampled if r["step"] >= 2000]

        def ratio(rows):
            if low is None or low <= 0 or not rows:
                return None
            return max(r["excluded_loss_2D_full"] for r in rows) / low

        result.update(
            T_test_ckpt=t, T_R=restricted,
            Delta_T=t-restricted if None not in (t, restricted) else None,
            Excl_ratio_prereg=ratio([r for r in late if r["step"] <= 12000]),
            Excl_ratio_global=ratio(late), checkpoint_every=_sample_interval(sampled),
        )
    return result


def count_for_energy(energies, target=0.85):
    values = energies.double().flatten().sort(descending=True).values
    total = energies.double().sum()
    if total <= 1e-30:
        return 0
    return min(len(values), int((values.cumsum(0) / total < target).sum()) + 1)


def top_freqs_energy(vec, thresh=0.02):
    total = float(vec.sum())
    if total <= 1e-30:
        return []
    return [k for k, v in enumerate((vec / total).tolist(), 1) if v >= thresh]


def _spectrum(weights, b):
    coeff = (b @ weights)[1:]
    # For even p the Nyquist cosine has no sine partner.
    if len(b) % 2 == 0:
        coeff = F.pad(coeff, (0, 0, 0, 1))
    return coeff.reshape(len(b) // 2, 2, -1).square().sum((1, 2))


@torch.no_grad()
def readout_energy(model, b, layer=-1):
    w_u = model.unembed.W_U[:, :len(b)].cpu().double()
    w_out = model.blocks[layer].mlp.W_out.cpu().double()
    return _spectrum(w_u.T @ w_out, b)


def _pair_energy(z, b):
    p = len(b)
    f_map = fft2d(z - z.mean(0), b).norm(dim=1).reshape(p, p)
    energy = f_map.square()
    energy[0, 0] = 0
    slices = [slice(0, 1)] + [slice(2*k-1, 2*k+1) for k in range(1, p//2 + 1)]
    pairs = torch.stack([torch.stack([energy[a, c].sum() for c in slices]) for a in slices])
    return f_map, pairs


@torch.no_grad()
def analyze_model(model, tokens, targets, train_mask, *, layerwise=False):
    """Analyze the final spectrum and attention, or the logit lens at every block."""
    p = int(tokens[0, -1])
    b = basis(p)
    device = model.unembed.W_U.device
    train_mask, targets = train_mask.cpu(), targets.cpu()
    blocks = [f"blocks.{i}" for i in range(len(model.blocks))]
    attention = "blocks.0.attn.hook_attn"
    names = blocks if layerwise else [attention]
    chunks = [[] for _ in names]
    attns = []
    with evaluating(model), capture(model, *names) as cache:
        for xc in tokens.split(1024):
            direct = model(xc.to(device))[:, -1, :p]
            if layerwise:
                for outputs, name in zip(chunks, names):
                    outputs.append(model.readout(cache[name])[:, -1, :p].cpu())
                torch.testing.assert_close(chunks[-1][-1], direct.cpu(), atol=1e-3, rtol=0)
            else:
                chunks[0].append(direct.cpu())
                attns.append(cache[attention][:, :, -1, :].cpu().clone())

    lens, wl = [], []
    for i, outputs in enumerate(chunks):
        z = torch.cat(outputs).double()
        f_map, pairs = _pair_energy(z, b)
        total = pairs.sum().clamp_min(1e-30)
        diag = pairs.diag()[1:]
        axis_a, axis_b = pairs[1:, 0], pairs[0, 1:]
        wl_f = readout_energy(model, b, i if layerwise else -1)
        k_pairs = count_for_energy(pairs)
        if layerwise:
            loss, acc = scores(z[~train_mask], targets[~train_mask])
            lens.append(dict(
                layer=i, test_loss=loss, test_acc=acc, pair_E=pairs,
                diag_only_pct=float(diag.sum() / total) * 100,
                axes_only_pct=float((axis_a.sum() + axis_b.sum()) / total) * 100,
                K_2d_85=k_pairs, diag_freqs=(torch.where(diag / total >= 0.02)[0] + 1).tolist(),
            ))
            wl.append(dict(
                layer=i, energy_vec=wl_f, total_norm=float(wl_f.sum().sqrt()),
                K_WL_85=count_for_energy(wl_f), top_freqs=top_freqs_energy(wl_f, 0.03),
            ))
    if layerwise:
        return {"lens": lens, "wl": wl}

    we_f = _spectrum(model.embed.W_E[:, :p].cpu().double().T, b)
    attention_mean = torch.cat(attns).double().mean((0, 1))
    order = pairs.flatten().argsort(descending=True).tolist()
    coords = [divmod(idx, len(pairs)) for idx in order[:k_pairs]]
    return {
        "pair_E": pairs, "f_map": f_map, "we_f": we_f, "wl_f": wl_f,
        "diag_only_share": float(diag.sum() / total),
        "diag_plus_axes_share": float((diag + axis_a + axis_b).sum() / total),
        "axis_a_share": float(axis_a.sum() / total), "axis_b_share": float(axis_b.sum() / total),
        "K_2d_pairs_85": k_pairs,
        "K_uniq_a_85": len({a for a, _ in coords if a}),
        "K_uniq_b_85": len({c for _, c in coords if c}),
        "K_WE_85": count_for_energy(we_f), "K_WL_85": count_for_energy(wl_f),
        "attn_to_a": float(attention_mean[0]), "attn_to_b": float(attention_mean[1]),
        "attn_to_eq": float(attention_mean[2]),
        "top5_pairs_(ka,kb,%)": [
            (*divmod(idx, len(pairs)), round(float(pairs.flatten()[idx] / total * 100), 1))
            for idx in order[:5]
        ],
    }


@torch.no_grad()
def logit_lens_rows(folder, tokens, targets, device):
    rows = []
    p = int(tokens[0, -1])
    files = sorted(Path(folder).glob("step_*.pt"))
    if not files:
        raise FileNotFoundError("No step_*.pt snapshots")
    reference = None
    for path in files:
        snap = load(path, device=device)
        if reference is None:
            reference = snap
        else:
            check_run(reference, snap.run_id, snap.config)
        row = {"step": snap.step}
        model = snap.model
        names = [f"blocks.{i}" for i in range(len(model.blocks))]
        chunks = [[] for _ in names]
        with capture(model, *names) as cache:
            for x in tokens.split(1024):
                model(x.to(model.unembed.W_U.device))
                for name, outputs in zip(names, chunks):
                    outputs.append(model.readout(cache[name][:, -1])[:, :p].cpu())
        for i, outputs in enumerate(chunks):
            loss, acc = scores(torch.cat(outputs).double(), targets.cpu())
            row[f"L{i}_test_loss"] = loss
            row[f"L{i}_test_acc"] = acc
        rows.append(row)
    return rows


def cached_rows(folder, cache):
    """Reuse rows only while the snapshot set and modification times still match."""
    folder, cache = Path(folder), Path(cache)
    files = sorted(folder.glob("step_*.pt"))
    if not files:
        raise FileNotFoundError(f"No step_*.pt snapshots in {folder}")
    if not cache.exists():
        return None
    timestamp = cache.stat().st_mtime_ns
    if any(path.stat().st_mtime_ns > timestamp for path in files):
        return None
    rows = load_analysis(cache)
    if [row["step"] for row in rows] == [int(f.stem[5:]) for f in files]:
        return rows
    return None


def cached_trajectory(folder, cache, keys, device, *, baseline=None):
    """Use standard checkpoints or supply the baseline for compact minibatch weights."""
    folder, cache = Path(folder), Path(cache)
    keys = sorted(set(keys))
    rows = cached_rows(folder, cache)
    source = (str(folder.resolve()), str(Path(baseline).resolve()) if baseline is not None else None)
    if rows and rows[0].get("snapshot_source") == source and all(row["key_freqs"] == keys for row in rows):
        return rows

    def snapshots():
        run = load(initial_snapshot(baseline), device=device)
        for path in sorted(folder.glob("step_*.pt")):
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            run.model.load_state_dict(ckpt["state_dict"])
            run.step = ckpt["step"]
            yield run

    if baseline is None:
        rows = checkpoints(folder, keys=keys, device=device, plot=False, all_frequencies=False)
    else:
        rows = trajectory(snapshots(), keys, plot=False, all_frequencies=False)
    rows[0]["snapshot_source"] = source
    save_analysis(rows, cache)
    return rows


def _pair_spectrum(logits):
    """Group conjugate signs into the same (|ka|, |kb|) bins as _pair_energy."""
    p = logits.size(-1)
    z = logits.cpu().double().reshape(p, p, p)
    coeff = torch.fft.fft2(z - z.mean((0, 1)), dim=(0, 1), norm="ortho")
    coeff[0, 0] = 0
    k = torch.arange(p)
    k = torch.minimum(k, p - k)
    n = p // 2 + 1
    bins = k[:, None] * n + k
    energy = torch.zeros(n * n, dtype=torch.double)
    energy.scatter_add_(0, bins.flatten(), coeff.abs().square().sum(-1).flatten())
    return coeff, bins, energy


@torch.no_grad()
def polynomial_trajectory(run, data, folder, *, show_progress=True):
    """Post-hoc projection on final 2D frequency pairs, without assuming addition."""
    from copy import deepcopy
    from tqdm.auto import tqdm

    if run.config["params"]["operation"] != "asym_poly":
        raise ValueError("Expected an asymmetric polynomial run")
    tokens, targets, train = data
    targets, train = targets.cpu(), train.cpu()
    folder = Path(folder)
    files = sorted(folder.glob("step_*.pt"), key=lambda f: int(f.stem[5:]))
    if not files or int(files[-1].stem[5:]) != run.step:
        raise FileNotFoundError(f"Missing final polynomial snapshot in {folder}")
    cache = folder / "poly_spectrum_85_v1.pt"
    rows = cached_rows(folder, cache)
    if rows and rows[0].get("run_id") == run.run_id:
        return rows

    model = deepcopy(run.model).eval()
    device = next(model.parameters()).device
    p = run.config["params"]["p"]
    rows = []
    # Start with the final snapshot so the same frequency mask applies at every step.
    for path in tqdm(reversed(files), total=len(files), desc="Спектр", disable=not show_progress):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        z = torch.cat([model(x.to(device))[:, -1, :p].cpu() for x in tokens.split(512)]).double()
        coeff, bins, energy = _pair_spectrum(z)
        k85 = count_for_energy(energy)
        if not rows:
            selected = torch.zeros_like(energy, dtype=torch.bool)
            selected[energy.argsort(descending=True)[:k85]] = True
            mask = selected[bins].unsqueeze(-1)
        coeff.mul_(mask)
        part = torch.fft.ifft2(coeff, dim=(0, 1), norm="ortho").real.reshape_as(z)
        restricted = part + z.mean(0)
        excluded = z - part
        rows.append(dict(
            step=ckpt["step"], run_id=run.run_id, K_2d_85=k85,
            eta_final=float(energy[selected].sum() / energy.sum().clamp_min(1e-30)),
            train_loss=scores(z[train], targets[train])[0],
            test_loss=scores(z[~train], targets[~train])[0],
            restricted_loss_test=scores(restricted[~train], targets[~train])[0],
            excluded_loss_train=scores(excluded[train], targets[train])[0],
        ))
    rows.reverse()
    save_analysis(rows, cache)
    return rows


@torch.no_grad()
def wd_spectrum(result):
    """Diagnose the final addition model. Never pool test pairs in the class-axis filter."""
    p = len(result["basis"])
    power = _spectrum(result["W_L"].cpu().double(), result["basis"])
    share = power / power.sum().clamp_min(1e-30)
    k = min(4, len(share))
    top = share.topk(k).indices
    neurons = result["neuron_freqs"]
    clean = sorted(neurons[neurons > 0].unique().tolist())
    # Filter each held-out example over answer classes c only. DC cannot change argmax.
    test = ~result["train_mask"]
    z = result["logits"][test].double()
    y = result["labels"][test]
    b = result["basis"]
    coeff = z @ b.T

    def accuracy(ids):
        rows = (2*ids[:, None] + torch.tensor([1, 2])).flatten()
        pred = (coeff[:, rows[rows<p]] @ b[rows[rows<p]]).argmax(-1)
        return float((pred == y).double().mean())

    gen = torch.Generator().manual_seed(42017)
    controls = torch.tensor([accuracy(torch.randperm(len(share), generator=gen)[:k])
                             for _ in range(32)], dtype=torch.double)
    return dict(clean_freqs=clean, clean_neurons=int((neurons > 0).sum()),
                top4_freqs=(top+1).tolist(), top4_share=float(share[top].sum()),
                readout_shares=share.tolist(), class_full_acc=scores(z,y)[1],
                class_top4_acc=accuracy(top), class_random_acc=float(controls.mean()),
                class_random_sd=float(controls.std()), class_clean_acc=(
                    accuracy(torch.tensor(clean)-1) if clean else None))
