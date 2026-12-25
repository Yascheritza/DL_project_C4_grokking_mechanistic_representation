"""One update = one step. All reported metrics refer to the indicated weights."""

import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable
from uuid import uuid4

import numpy as np
import torch
from torch import Tensor, nn
from tqdm.auto import tqdm
from torch.nn import functional as F

from . import tasks
from .model import SkipLookup, Transformer, capture
from .randomness import isolated, stream
from .tasks import Batch


def choose_device(name: str = "auto") -> torch.device:
    """Prefer CUDA, then MPS. An explicit device is never silently replaced."""
    if name == "auto":
        name = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    return torch.device(name)


@dataclass
class Data:
    train: Batch | None
    test: Batch
    sample: Callable | None = None
    batch_size: int | None = None

    def batch(self, step: int, random_state: int) -> Batch:
        """Index the stream or shuffled epochs by step for deterministic restarts."""
        if self.train is None:
            return self.sample(
                self.batch_size, torch.Generator().manual_seed(stream(random_state, "stream", step))
            )
        n = len(self.train.tokens)
        if not self.batch_size or self.batch_size >= n:
            return self.train
        epoch, i = divmod(step, (n + self.batch_size - 1) // self.batch_size)
        order = torch.randperm(
            n, generator=torch.Generator().manual_seed(stream(random_state, "shuffle", epoch))
        )
        return self.train.select(order[i * self.batch_size : (i + 1) * self.batch_size])


def make_data(
    task: str,
    params: dict,
    random_state: int,
    size: int | None,
    batch_size: int | None,
    test_size: int,
) -> Data:
    """size=None means fresh examples on each update for sequence tasks."""
    if task == "modular":
        grid, mask = tasks.modular(random_state=random_state, **params)
        return Data(grid.select(mask), grid.select(~mask), batch_size=batch_size)
    sample = partial(
        {"digits": tasks.digits, "skip": tasks.skip, "induction": tasks.induction}[task], **params
    )
    test = sample(test_size, torch.Generator().manual_seed(stream(random_state, "test")))
    train = (
        None
        if size is None
        else sample(size, torch.Generator().manual_seed(stream(random_state, "train")))
    )
    return Data(train, test, sample, batch_size or size)


def predictions(
    model: nn.Module, batch: Batch, high_precision: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    """Return supervised logits, labels and unreduced CE in row-major order."""
    device = next(model.parameters()).device
    logits = model(batch.tokens.to(device))
    y = batch.targets
    if y.ndim == 1:
        if logits.ndim == 3:
            logits = logits[:, -1]
    else:
        valid = y != -100
        logits, y = logits[valid.to(device)], y[valid]
    if high_precision:
        # MPS cannot represent doubles. Copy only supervised logits; autograd stays connected.
        logits = (logits.cpu() if device.type == "mps" else logits).double()
    y = y.to(logits.device)
    return logits, y, F.cross_entropy(logits, y, reduction="none")


def grouped(values: Tensor, labels: Tensor, classes: int) -> list:
    """Missing classes are gaps, not zeros."""
    values, labels = values.detach().cpu(), labels.cpu()
    return [
        float(values[labels == i].mean()) if (labels == i).any() else None for i in range(classes)
    ]


@contextmanager
def evaluating(model: nn.Module):
    """Disable training temporarily, preserving individually frozen submodules."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


def evaluate(model: nn.Module, batch: Batch, config: dict, metrics: dict, chunk: int = 512) -> dict:
    """Aggregate over supervised positions, even for an incomplete final chunk."""
    with evaluating(model):
        parts = [
            predictions(model, batch.select(slice(i, i + chunk)), config["high_precision"])
            for i in range(0, len(batch.tokens), chunk)
        ]
        z, y, loss = (torch.cat(items).cpu() for items in zip(*parts))
        row = dict(loss=loss.mean().item(), acc=(z.argmax(-1) == y).float().mean().item())
        if config["task"] == "digits":
            row["digit_loss"] = loss.reshape(len(batch.tokens), -1).mean(0).tolist()
        if config["task"] == "skip":
            row["class_loss"] = grouped(loss, y, z.size(-1))
            if config["size"] is not None:
                row["example_loss"] = loss.tolist()
        for name, fn in metrics.items():
            if name in row:
                raise ValueError(f"Duplicate metric {name}")
            row[name] = float(fn(z, y))
        return row


def _portable(value):
    """Keep scalar hyperparameters readable by torch.load(weights_only=True)."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_portable(item) for item in value)
    return value


@dataclass
class Run:
    """Live model, portable history and optional optimizer state."""

    config: dict
    model: nn.Module
    step: int = 0
    history: list[dict] = field(default_factory=list)
    optimizer: dict | None = None
    figures: dict = field(default_factory=dict)
    analysis: dict | None = None
    run_id: str | None = field(default_factory=lambda: uuid4().hex)

    def save(self, path: str | Path, *, weights_only: bool = False) -> None:
        """Save weights + config. Full saves also include history and AdamW state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            config=_portable(self.config), model=self.model.state_dict(),
            step=self.step, run_id=self.run_id,
        )
        if not weights_only:
            payload.update(history=_portable(self.history), optimizer=_portable(self.optimizer))
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)


def load(path: str | Path, device: str = "auto", *, model_factory: Callable | None = None) -> Run:
    """Restore a run for inference or continuation. Custom models need their factory."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    c = d["config"]
    if c["model_type"] == "custom" and model_factory is None:
        raise ValueError("Pass the original model_factory when loading a custom architecture")
    make = model_factory or {"transformer": Transformer, "lookup": SkipLookup}[c["model_type"]]
    with isolated(stream(c["random_state"], "model"), torch.device("cpu")):
        model = make(**c["network"])
    model.load_state_dict(d["model"])
    return Run(
        c,
        model.to(choose_device(device)).eval(),
        d["step"],
        d.get("history", []),
        d.get("optimizer"),
        run_id=d.get("run_id"),
    )


def check_run(run: Run, run_id: str | None, config: dict) -> None:
    """Old archives lack IDs, so only their configuration can be compared."""
    if run.run_id != run_id or run.config != config:
        raise ValueError("Checkpoints belong to different runs. Use a separate output folder.")


def _check_output(run: Run, folder: Path) -> None:
    """Allow continuation only from the latest full save of this run."""
    latest = folder / "run.pt"
    snapshots = list(folder.glob("step_*.pt"))
    if not snapshots and not latest.exists():
        return
    if run.step == 0 or run.run_id is None or not latest.is_file():
        raise FileExistsError("Use a new folder for a new checkpoint sequence")
    saved = torch.load(latest, weights_only=True, map_location="cpu")
    check_run(run, saved.get("run_id"), saved["config"])
    if saved["step"] > run.step or any(int(f.stem.split("_")[-1]) > run.step for f in snapshots):
        raise FileExistsError("Later snapshots exist; resume to a new folder")


@torch.no_grad()
def gradient_norm(model: nn.Module) -> float:
    """Global L2 norm of existing gradients. Never rescale the gradients."""
    norms = [p.grad.norm() for p in model.parameters() if p.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def linear_warmup_lr(lr: float, step: int, warmup: int, *, cosine_steps=None, min_lr=None) -> float:
    """One-based update schedule. The cosine horizon includes the warmup."""
    if warmup and step <= warmup:
        return lr * (step / warmup)
    if cosine_steps is None:
        return lr
    if step >= cosine_steps:
        return min_lr
    progress = (step - warmup) / (cosine_steps - warmup)
    return min_lr + (lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2


def training_progress(run: Run, final: int, enabled: bool):
    cfg = run.config
    task = cfg["params"].get("operation", cfg["task"])
    label = f"{task} · seed={cfg['random_state']}"
    if cfg["task"] == "modular":
        label += f" · {cfg['network']['activation']} · warmup={cfg['warmup']}"
        if cfg.get("batch_size"):
            label += f" · B={cfg['batch_size']}"
    return tqdm(total=final, initial=run.step, desc=label, unit="step",
                disable=not enabled or run.step == final, mininterval=0.5)


def fit(
    run: Run,
    data: Data,
    steps: int,
    *,
    every: int = 1,
    plot: bool = True,
    output: str | Path | None = None,
    checkpoint_every: int | None = None,
    metrics: dict | None = None,
    callback: Callable | None = None,
    stop_loss: float | None = None,
    show_progress: bool = True,
    track_grad_norm: bool = False,
) -> Run:
    """Train in place. callback(run,row) runs after evaluation, including step zero."""
    from .plots import training

    if (
        steps < 0
        or every < 1
        or (checkpoint_every is not None and (checkpoint_every < 1 or output is None))
    ):
        raise ValueError("Check steps, every and checkpoint_every; checkpoints need output")
    c, model = run.config, run.model
    if c.get("inference_only"):
        raise ValueError("Legacy snapshots support analysis only")
    if output is not None:
        _check_output(run, Path(output))
        if run.run_id is None:
            run.run_id = uuid4().hex
    run.analysis, run.figures = None, {}
    opt = torch.optim.AdamW(
        model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"], betas=(0.9, c["beta2"])
    )
    if run.optimizer is not None:
        opt.load_state_dict(run.optimizer)
    elif run.step:
        raise ValueError("This snapshot is for analysis. Resume from a full run.")
    device = next(model.parameters()).device
    final = run.step + steps
    hook = "blocks.0.attn.hook_attn"
    trace = c["task"] == "skip" and isinstance(model, Transformer)
    max_norm = c.get("max_grad_norm")
    last_grad_norm = None
    with training_progress(run, final, show_progress) as bar:
        while True:
            with isolated(stream(c["random_state"], "stream", run.step), device):
                batch = data.batch(run.step, c["random_state"])
            report = run.step % every == 0 or run.step == final or not run.history
            model.eval()
            run.optimizer = opt.state_dict()
            if report and (not run.history or run.history[-1]["step"] != run.step):
                with isolated(stream(c["random_state"], "metrics", run.step), device):
                    row = {"step": run.step}
                    for split, b in [("train", batch), ("test", data.test)]:
                        scores = evaluate(model, b, c, metrics or {})
                        row.update({f"{split}_{k}": v for k, v in scores.items()})
                if track_grad_norm or max_norm is not None:
                    row["grad_norm"] = last_grad_norm
                row["lr"] = opt.param_groups[0]["lr"] if run.step or not c["warmup"] else 0.0
                run.history.append(row)
                bar.set_postfix(train=row["train_loss"], test=row["test_loss"],
                                lr=f"{row['lr']:.2e}", refresh=False)
                if callback:
                    with isolated(stream(c["random_state"], "callback", run.step), device):
                        callback(run, row)
            finished = run.step == final or (
                report and stop_loss is not None and run.history[-1]["test_loss"] < stop_loss
            )
            if checkpoint_every and (run.step % checkpoint_every == 0 or finished):
                run.save(Path(output) / f"step_{run.step:08}.pt", weights_only=True)
                # Keep a rolling full checkpoint without repeating history in every snapshot.
                run.save(Path(output) / "run.pt")
            if finished:
                break
            model.train()
            opt.zero_grad(set_to_none=True)
            with isolated(stream(c["random_state"], "update", run.step), device):
                with capture(
                    model, hook, gradients=True
                ) if trace and report else nullcontext() as cache:
                    _, y, loss = predictions(model, batch, c["high_precision"])
                    loss.mean().backward()
                    if cache is not None:
                        g = cache[hook + "_grad"][:, 0, -1].cpu()
                        marked = g[torch.arange(len(g)), batch.tokens.argmax(1)]
                        run.history[-1]["attention_grad"] = grouped(marked, y, c["params"]["classes"])
            sample_norm = (run.step + 1) % every == 0 or run.step + 1 == final
            if max_norm is not None:
                # Clip every update. PyTorch returns the global norm before clipping.
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm, error_if_nonfinite=True)
                if sample_norm:
                    last_grad_norm = norm.item()
            elif track_grad_norm and sample_norm:
                last_grad_norm = gradient_norm(model)
            opt.param_groups[0]["lr"] = linear_warmup_lr(
                c["lr"], run.step + 1, c["warmup"],
                cosine_steps=c.get("cosine_steps"), min_lr=c.get("min_lr"),
            )
            opt.step()
            run.step += 1
            bar.update(1)
    if output and not checkpoint_every:
        run.save(Path(output) / "run.pt")
    if plot:
        run.figures = training(run.history)
    return run


def resume(
    path: str | Path,
    steps: int,
    *,
    device: str = "auto",
    model_factory: Callable | None = None,
    data: Data | None = None,
    **options,
) -> Run:
    """Continue for additional updates. Supply custom data and callbacks again."""
    run = load(path, device, model_factory=model_factory)
    if run.optimizer is None:
        raise ValueError("Resume requires run.pt with optimizer state")
    if run.config.get("custom_data") and data is None:
        raise ValueError("Supply the original custom data to resume")
    return fit(run, data or make_data(**run.config["data"]), steps, **options)


def is_finite_run(run):
    if not run.history:
        return False
    last = run.history[-1]
    return all(math.isfinite(last[k]) for k in ("train_loss", "test_loss")) and all(
        torch.isfinite(w).all().item() for w in run.model.parameters()
    )


def initial_snapshot(folder):
    for path in sorted(Path(folder).glob("step_*.pt")):
        if int(path.stem.removeprefix("step_")) == 0:
            return path
    raise FileNotFoundError(f"No step zero snapshot in {folder}")
