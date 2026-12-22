"""Public presets. Parameters shared by all tasks live in experiment()."""

import time
from shutil import copy2
from pathlib import Path
from typing import Callable
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from . import tasks
from .analysis import scores
from .engine import (
    Data, Run, choose_device, fit, gradient_norm, initial_snapshot, linear_warmup_lr,
    load, make_data, training_progress,
)
from .model import SkipLookup, Transformer
from .randomness import isolated, stream


def experiment(
    task: str,
    params: dict,
    vocab: int,
    context: int,
    outputs: int,
    *,
    steps: int,
    width: int,
    heads: int,
    layers: int,
    random_state: int,
    lr: float,
    weight_decay: float,
    batch_size: int | None,
    size: int | None = None,
    test_size: int = 128,
    hidden: int | None = None,
    head_dim: int | None = None,
    norm: bool = False,
    activation: str = "relu",
    sine: bool = False,
    warmup: int = 10,
    cosine_decay: bool = False,
    min_lr: float = 1e-5,
    beta2: float = 0.98,
    high_precision: bool = True,
    max_grad_norm: float | None = None,
    device: str = "auto",
    model_factory: Callable = Transformer,
    data: Data | None = None,
    **fit_options,
) -> Run:
    """Build the dataset and model. See fit for plotting, callbacks and checkpoint options."""
    if task == "induction" and batch_size is None and size is None:
        raise ValueError("Streaming induction requires batch_size")
    if any(n is not None and n < 1 for n in (size, batch_size, test_size)) or warmup < 0:
        raise ValueError("Sizes must be positive and warmup nonnegative")
    network = dict(
        vocab=vocab,
        context=context,
        outputs=outputs,
        width=width,
        heads=heads,
        layers=layers,
        hidden=hidden,
        head_dim=head_dim,
        norm=norm,
        activation=activation,
        sine=sine,
        induction=task == "induction",
    )
    spec = dict(
        task=task,
        params=params,
        random_state=random_state,
        size=size,
        batch_size=batch_size,
        test_size=test_size,
    )
    kind = {Transformer: "transformer", SkipLookup: "lookup"}.get(model_factory, "custom")
    config = dict(
        **spec,
        network=network,
        lr=lr,
        weight_decay=weight_decay,
        warmup=warmup,
        beta2=beta2,
        model_type=kind,
        custom_data=data is not None,
        high_precision=high_precision,
        data=spec,
    )
    if max_grad_norm is not None:
        if not np.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive and finite")
        config["max_grad_norm"] = float(max_grad_norm)
    if cosine_decay:
        if warmup >= steps or not 0 <= min_lr <= lr:
            raise ValueError("Cosine decay requires warmup < steps and 0 <= min_lr <= lr")
        config.update(cosine_decay=True, cosine_steps=steps, min_lr=min_lr)
    with isolated(stream(random_state, "model"), torch.device("cpu")):
        model = model_factory(**network)
    return fit(
        Run(config, model.to(choose_device(device))),
        data or make_data(**spec),
        steps,
        **fit_options,
    )


def modular(
    operation: str = "add",
    p: int = 113,
    fraction: float = 0.3,
    *,
    steps: int = 1000,
    width: int = 128,
    heads: int = 4,
    layers: int = 1,
    random_state: int = 0,
    lr: float = 0.001,
    weight_decay: float = 1.0,
    batch_size: int | None = None,
    analyze: bool = False,
    analysis_layer: int = -1,
    **options,
) -> Run:
    """Train add, subtract, x2xyy2, asym_poly or rand. Optionally analyze final addition weights."""
    if analyze and options.get("hidden") == 0:
        raise ValueError("Automatic neuron clustering requires an MLP")
    if analyze and (operation != "add" or options.get("data") is not None):
        raise ValueError("Addition projections require operation='add'")
    run = experiment(
        "modular",
        dict(p=p, operation=operation, fraction=fraction),
        p + 1,
        3,
        p + 1,
        steps=steps,
        width=width,
        heads=heads,
        layers=layers,
        random_state=random_state,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        **options,
    )
    if analyze:
        from .analysis import analyze_run

        run.analysis = analyze_run(
            run,
            layer=analysis_layer,
            plot=options.get("plot", True),
        )
    return run


def addition(
    digits: int = 5,
    size: int | None = None,
    *,
    steps: int = 3000,
    batch_size: int | None = None,
    width: int = 512,
    heads: int = 4,
    layers: int = 1,
    random_state: int = 129000,
    lr: float = 0.0001,
    weight_decay: float = 0.1,
    **options,
) -> Run:
    """Decimal addition. size=None streams examples, size=700 fixes the training set."""
    return experiment(
        "digits",
        dict(digits=digits),
        12,
        3 * digits + 3,
        10,
        steps=steps,
        width=width,
        heads=heads,
        layers=layers,
        random_state=random_state,
        lr=lr,
        weight_decay=weight_decay,
        size=size,
        batch_size=64 if size is None and batch_size is None else batch_size,
        **options,
    )


def skip_trigram(
    size: int | None = None,
    *,
    length: int = 40,
    classes: int = 10,
    force: int | None = None,
    steps: int = 3000,
    batch_size: int | None = None,
    width: int = 32,
    heads: int = 1,
    layers: int = 1,
    random_state: int = 6798,
    lr: float = 0.001,
    weight_decay: float = 0.1,
    hidden: int = 0,
    head_dim: int = 8,
    **options,
) -> Run:
    """Skip Trigram with per-class diagnostics. Pass model_factory=SkipLookup for QK/OV."""
    return experiment(
        "skip",
        dict(length=length, classes=classes, force=force),
        2 * classes + 2,
        length + 2,
        classes,
        steps=steps,
        width=width,
        heads=heads,
        layers=layers,
        random_state=random_state,
        lr=lr,
        weight_decay=weight_decay,
        hidden=hidden,
        head_dim=head_dim,
        size=size,
        batch_size=256 if size is None and batch_size is None else batch_size,
        **options,
    )


def induction(
    size: int | None = None,
    *,
    length: int = 85,
    span: int = 16,
    repeats: int = 3,
    vocab: int = 128,
    cutoff: int = 0,
    steps: int = 6000,
    batch_size: int = 128,
    width: int = 48,
    heads: int = 4,
    layers: int = 2,
    random_state: int = 123,
    lr: float = 0.001,
    weight_decay: float = 1.0,
    warmup: int = 100,
    beta2: float = 0.999,
    hidden: int = 0,
    **options,
) -> Run:
    """Repeated-subsequence next-token prediction, measured in optimizer steps."""
    params = dict(length=length, span=span, repeats=repeats, vocab=vocab, cutoff=cutoff)
    return experiment(
        "induction",
        params,
        vocab,
        length,
        vocab,
        steps=steps,
        width=width,
        heads=heads,
        layers=layers,
        random_state=random_state,
        lr=lr,
        weight_decay=weight_decay,
        size=size,
        batch_size=batch_size,
        warmup=warmup,
        beta2=beta2,
        hidden=hidden,
        **options,
    )


def sweep(
    function: Callable,
    parameter: str,
    values,
    *,
    plot: bool = True,
    metric: str = "test_loss",
    output=None,
    **options,
) -> dict:
    """Vary exactly one parameter with matched randomness and independent output folders."""
    from .plots import compare

    runs = {}
    for i, value in enumerate(values):
        if isinstance(value, np.generic):
            value = value.item()
        settings = {**options, parameter: value}
        if output is not None:
            settings["output"] = Path(output) / f"run_{i:03}"
        label = f"{parameter}={value}"
        if label in runs:
            raise ValueError("Duplicate sweep value")
        runs[label] = function(**settings, plot=False)
    if plot:
        compare(runs, metric)
    return runs


def _batches(x, y, seed, size):
    """Fill the last batch from the next shuffled epoch, as in experiment 4."""
    if size is None:
        while True:
            yield x, y
    if not 0 < size <= len(x):
        raise ValueError("Invalid minibatch size")
    device = "cpu" if x.device.type == "mps" else x.device
    gen = torch.Generator(device=device).manual_seed(seed * 1000 + size)
    tail = torch.empty(0, dtype=torch.long, device=device)
    while True:
        order = torch.randperm(len(x), generator=gen, device=device)
        indices = torch.cat((tail, order))
        end = len(indices) // size * size
        for idx in indices[:end].split(size):
            yield x[idx], y[idx]
        tail = indices[end:]


def train_from_baseline(
    baseline: Path, out_dir: Path, *, device, steps, every, checkpoint_every,
    batch_size=None, fraction=None, warmup: int = 0, show_progress: bool = True,
    cosine_decay: bool = False, min_lr: float = 1e-5, track_grad_norm: bool = False,
):
    """Run minibatch addition or full-batch polynomial training with optional linear LR warmup.

    With cosine_decay, LR falls from the baseline LR to min_lr after warmup.
    Keep the original experiment-specific snapshots and metadata. Addition uses
    all p+1 outputs. Polynomial training excludes the extra '=' output.
    """
    if (batch_size is None) == (fraction is None):
        raise ValueError("Specify either batch_size or polynomial fraction")
    if steps < 0 or every <= 0 or checkpoint_every <= 0:
        raise ValueError("Expected nonnegative steps and positive evaluation/checkpoint intervals")
    if not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a nonnegative number of steps")
    baseline, out_dir = Path(baseline), Path(out_dir)
    run = load(initial_snapshot(baseline), device=device)
    baseline_id, run.run_id = run.run_id, uuid4().hex
    cfg, model = run.config, run.model
    if run.step != 0 or cfg["params"]["operation"] != "add":
        raise ValueError("Expected initial weights from modular addition")
    seed, p = cfg["random_state"], cfg["params"]["p"]
    poly = fraction is not None
    layers = len(model.blocks)
    if poly:
        cfg["params"].update(operation="asym_poly", fraction=fraction)
        filename = "poly_L2_run.pt" if layers == 2 else "poly_run.pt"
    else:
        filename = "minibatch_run.pt"
    cfg["batch_size"] = batch_size
    if cosine_decay and (warmup >= steps or not 0 <= min_lr <= cfg["lr"]):
        raise ValueError("Cosine decay requires warmup < steps and 0 <= min_lr <= lr")
    cfg.update(warmup=warmup, cosine_decay=cosine_decay, min_lr=min_lr if cosine_decay else None)
    cfg["data"].update(params=cfg["params"], batch_size=batch_size)
    grid, mask = tasks.modular(**cfg["params"], random_state=seed)
    data = (grid.tokens, grid.targets, mask)
    if batch_size is not None and not 0 < batch_size <= int(mask.sum()):
        raise ValueError("Invalid minibatch size")
    meta = out_dir / filename
    settings = dict(
        seed=seed, final_step=steps, baseline_id=baseline_id, every=every, warmup=warmup,
        cosine_decay=cosine_decay, min_lr=cfg["min_lr"], track_grad_norm=track_grad_norm,
        checkpoint_every=checkpoint_every, fraction=fraction, batch_size=batch_size,
    )
    if meta.exists():
        saved = torch.load(meta, map_location="cpu", weights_only=True)
        saved.setdefault("track_grad_norm", False)
        saved.setdefault("cosine_decay", False)
        saved.setdefault("warmup", 0)  # Earlier baseline runs always used a constant LR.
        # Legacy metadata lacks the baseline ID and sampling intervals.
        for key, value in settings.items():
            if key in saved and saved[key] != value:
                raise ValueError(f"{meta} has different {key}. Use a separate output folder.")
        run.run_id = saved.get("run_id", run.run_id)
        model.load_state_dict(saved["final_state_dict"])
        run.step, run.history = saved["final_step"], saved["history"]
        return run, data, "loaded"

    if any(out_dir.glob("step_*.pt")) or (out_dir / "run.pt").exists():
        raise FileExistsError(f"Unmatched checkpoints in {out_dir}. Use a separate output folder.")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    x, y = grid.tokens.to(device), grid.targets.to(device)
    train = mask.to(device)
    x_train, y_train = x[train], y[train]
    x_test, y_test = x[~train], y[~train]
    batches = _batches(x_train, y_train, seed, batch_size)
    betas = (0.9, cfg["beta2"])
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=betas
    )

    def logits(tokens):
        out = model(tokens)[:, -1, :p if poly else None]
        return (out.cpu() if out.device.type == "mps" else out).double()

    @torch.no_grad()
    def evaluate_split(tokens, targets):
        z = torch.cat([logits(chunk) for chunk in tokens.split(2048)]) if poly else logits(tokens)
        return scores(z, targets.to(z.device))

    start = time.time()
    with training_progress(run, steps, show_progress) as bar:
        for step in range(steps + 1):
            if step:
                model.train()
                xb, yb = next(batches)
                opt.zero_grad(set_to_none=True)
                z = logits(xb)
                F.cross_entropy(z, yb.to(z.device)).backward()
                opt.param_groups[0]["lr"] = linear_warmup_lr(
                    cfg["lr"], step, warmup, cosine_steps=steps if cosine_decay else None, min_lr=min_lr,
                )
                if track_grad_norm and (step % every == 0 or step == steps):
                    last_grad_norm = gradient_norm(model)
                opt.step()
                bar.update(1)
            if step % every == 0 or step == steps:
                model.eval()
                row = {"step": step, "lr": opt.param_groups[0]["lr"] if step or not warmup else 0.0}
                if track_grad_norm:
                    row["grad_norm"] = last_grad_norm if step else None
                if not poly:
                    row["epoch"] = step * batch_size / len(x_train)
                for split, inputs, labels in (("train", x_train, y_train), ("test", x_test, y_test)):
                    row[split + "_loss"], row[split + "_acc"] = evaluate_split(inputs, labels)
                run.history.append(row)
                bar.set_postfix(train=row["train_loss"], test=row["test_loss"],
                                lr=f"{row['lr']:.2e}", refresh=False)
            if step % checkpoint_every == 0 or step == steps:
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save({"step": step, "state_dict": state}, out_dir / f"step_{step:06d}.pt")
    run.step = steps
    if poly:
        info = dict(fraction=fraction, operation=f"(a^2 + a*b + b) mod {p}")
        if layers == 2:
            info["layers"] = layers
    else:
        info = dict(batch_size=batch_size, lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=betas)
    info.update(settings, run_id=run.run_id, final_state_dict=state, history=run.history)
    torch.save(info, meta)
    return run, data, f"trained in {(time.time() - start)/60:.1f} min"


def load_modular_run(folder, *, random_state, steps, device, every, checkpoint_every, plot=False, **options):
    """Load a completed addition experiment only if it matches the requested settings."""
    if steps < 0 or every <= 0 or checkpoint_every <= 0:
        raise ValueError("Expected nonnegative steps and positive evaluation/checkpoint intervals")
    folder = Path(folder)
    run = load(folder / "run.pt", device=device)
    cfg = run.config
    _check_modular_config(folder, cfg, run.step, random_state, steps, options)
    reports = {r["step"] for r in run.history}
    snapshots = {int(f.stem[5:]) for f in folder.glob("step_*.pt")}
    if (set(range(0, steps, every)) | {steps}) - reports:
        raise ValueError(f"Missing history entries in {folder}")
    if (set(range(0, steps, checkpoint_every)) | {steps}) - snapshots:
        raise ValueError(f"Missing snapshots in {folder}")
    return run


def _check_modular_config(folder, cfg, actual_step, random_state, steps, options, *, allow_partial=False):
    actual = {**cfg, **cfg["params"], **cfg["network"], "steps": actual_step}
    expected = dict(options, task="modular", random_state=random_state, steps=steps)
    expected.setdefault("batch_size", None)
    expected.setdefault("wd_switch", None)
    expected.setdefault("max_grad_norm", None)
    actual.setdefault("cosine_decay", False)
    expected.setdefault("cosine_decay", False)
    if expected["cosine_decay"]:
        expected.setdefault("min_lr", 1e-5)
        expected["cosine_steps"] = steps
    else:
        expected.pop("min_lr", None)
    if allow_partial and actual_step < steps:
        expected.pop("steps")
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"{folder} has {key}={actual.get(key)!r}, expected {value!r}. "
                             "Resume an unfinished run or use a separate folder.")


def reuse_modular_run(root, folder, *, random_state, steps, device, every, checkpoint_every,
                      plot=False, show_progress=True, track_grad_norm=False,
                      allow_history_only=False, load_only=False, **options):
    """Find matching full-batch runs across LAB, preferring complete runs over partial ones."""
    root, folder = Path(root), Path(folder)
    expected = dict(operation="add", p=113, fraction=0.3, width=128, heads=4, layers=1,
                    activation="relu", norm=False, hidden=None, head_dim=None, sine=False,
                    lr=1e-3, warmup=10, beta2=0.98, weight_decay=1., high_precision=True,
                    model_type="transformer", custom_data=False)
    expected.update(options)
    exclude_dirs = tuple(root / name for name in ("exp6_layernorm", "exp8_poly_L2_warmup")
                         if root / name not in folder.parents)
    target = folder / "run.pt"
    partial = None
    fallback = None
    for path in dict.fromkeys([target, *sorted(root.rglob("run.pt"))]):
        if any(directory in path.parents for directory in exclude_dirs) or not path.is_file():
            continue
        saved = torch.load(path, map_location="cpu", weights_only=True)
        cfg, done = saved.get("config", {}), saved.get("step")
        if cfg.get("task") != "modular" or done is None or done > steps or not saved.get("history"):
            continue
        try:
            _check_modular_config(path.parent, cfg, done, random_state, steps, expected, allow_partial=True)
        except ValueError:
            continue
        if done == steps:
            if (path.parent / "step_00000000.pt").exists() and (path.parent / f"step_{steps:08}.pt").exists():
                print(f"Загружено · {path.parent}")
                return load(path, device=device), path.parent, "loaded"
            if allow_history_only and fallback is None:
                fallback = path
        elif done > 0 and saved.get("optimizer") is not None and (
            allow_history_only or (path.parent / "step_00000000.pt").exists()
        ):
            if path == target or (not target.exists() and (partial is None or done > partial[0])):
                partial = (done, path)
    if fallback is not None:
        print(f"Загружено без полной траектории · {fallback.parent}")
        return load(fallback, device=device), fallback.parent, "loaded"
    if load_only:
        raise FileNotFoundError(f"No complete matching run for {folder}")
    training = dict(every=every, checkpoint_every=checkpoint_every, show_progress=show_progress,
                    track_grad_norm=track_grad_norm, plot=plot)
    if partial is not None:
        done, path = partial
        run = load(path, device=device)
        # Keep the original experiment intact when extending a shorter run.
        if path != target:
            folder.mkdir(parents=True, exist_ok=False)
            for snapshot in path.parent.glob("step_*.pt"):
                if int(snapshot.stem[5:]) <= done:
                    copy2(snapshot, folder / snapshot.name)
            run.save(target)
        print(f"Продолжаем с шага {done} · {folder}")
        fit(run, make_data(**run.config["data"]), steps-done, output=folder, **training)
        return run, folder, "resumed"
    if target.exists():
        raise ValueError(f"Incompatible run in {folder}. Choose a separate folder.")
    print(f"Обучаем · {folder}")
    run = modular(random_state=random_state, steps=steps, device=device, output=folder,
                  **options, **training)
    return run, folder, "trained"


def layernorm_run(folder, *, operation, fraction, layers, norm, random_state,
                  steps=40_000, every=100, checkpoint_every=1000, device="auto",
                  p=113, width=128, heads=4, warmup=10, show_progress=True, root=None):
    """Run one matched Pre-LN or unnormalized condition with sampled gradient norms."""
    if operation not in {"add", "asym_poly"} or layers not in (1, 2):
        raise ValueError("Choose add or asym_poly and one or two layers")
    device = str(choose_device(device))
    settings = dict(
        p=p, width=width, heads=heads, layers=layers, norm=norm, activation="relu",
        random_state=random_state, lr=1e-3, weight_decay=1.0, warmup=warmup,
        device=device, plot=False,
    )
    group = (Path(folder) / f"p{p}_w{width}_h{heads}_steps{steps}_warm{warmup}"
             / f"seed_{random_state}" / f"L{layers}_norm{int(norm)}")
    output = group / f"{operation}_f{fraction}"
    if operation == "add":
        opts = dict(settings, operation=operation, fraction=fraction, steps=steps,
                    every=every, checkpoint_every=checkpoint_every)
        run, output, _ = reuse_modular_run(
            root if root is not None else folder, output, **opts,
            show_progress=show_progress, track_grad_norm=True,
        )
        grid, mask = tasks.modular(p, operation, random_state, fraction)
        data = grid.tokens, grid.targets, mask
    else:
        # Keep the p-class objective used in the other polynomial experiments.
        init = group / "init"
        if not (init / "step_00000000.pt").exists():
            modular(**settings, steps=0, output=init, checkpoint_every=1, show_progress=False)
        run, data, _ = train_from_baseline(
            init, output, fraction=fraction, steps=steps, every=every,
            checkpoint_every=checkpoint_every, warmup=warmup, device=device,
            show_progress=show_progress, track_grad_norm=True,
        )
    return run, data, output


def weight_decay_run(root, *, random_state, weight_decay, layers=1, steps=40_000,
                     device="auto", show_progress=True, p=113, width=128, heads=4,
                     every=100, checkpoint_every=250, load_only=False):
    """Compare fixed AdamW decay settings on modular addition."""
    if layers not in (1, 2):
        raise ValueError("Choose one or two layers")
    folder = (Path(root) / "exp5_weight_decay" / f"steps_{steps}"
              / f"seed_{random_state}")
    # Preserve the original single-layer cache layout.
    if layers == 2:
        folder = folder / "L2"
    folder = folder / f"wd_{weight_decay:g}"
    run, source, _ = reuse_modular_run(
        root, folder, random_state=random_state, p=p, operation="add", fraction=0.3,
        width=width, heads=heads, layers=layers, activation="relu", norm=False,
        lr=1e-3, warmup=10, weight_decay=weight_decay, steps=steps, device=device,
        every=every, checkpoint_every=checkpoint_every, show_progress=show_progress,
        track_grad_norm=True, allow_history_only=True, load_only=load_only,
    )
    return run, source


def activation_curve(run, curve, eta_eval):
    """Portable checkpoint-level records for experiment 3, shared by CLI and notebook."""
    cfg = run.config
    limit = cfg.get("max_grad_norm")
    name = cfg["network"]["activation"]
    if limit is not None:
        name += f"_clip{limit:g}"
    return [dict(seed=cfg["random_state"], activation=name, max_grad_norm=limit,
                 p=cfg["params"]["p"], step=r["step"], test_loss=r["test_loss"],
                 restricted_loss=r["trig_loss_test"], eta_eval=eta_eval,
                 final_test_acc=run.history[-1]["test_acc"]) for r in curve]


def saved_wd_spectra(root, *, seeds=(42,100), depths=(1,2), decay=(0.,1.), device="auto", **options):
    """Inspect finished models only, including runs without intermediate snapshots."""
    from .analysis import analyze_run, lab_metrics, wd_spectrum
    rows = []
    for seed in seeds:
        for layers in depths:
            for wd in decay:
                try:
                    run, folder = weight_decay_run(root, random_state=seed, layers=layers,
                        weight_decay=wd, device=device, load_only=True, **options)
                except FileNotFoundError as e:
                    print(e)
                    continue
                result = analyze_run(run, plot=False, all_frequencies=False)
                rows.append(dict(seed=seed,layers=layers,WD=wd,steps=run.step,
                    **lab_metrics(run.history), **wd_spectrum(result)))
                del run, result
    return rows
