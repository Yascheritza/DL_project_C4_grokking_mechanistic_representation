"""Read existing PyTorch archives without running notebook code."""

from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch

from .analysis import analyze_run, trajectory
from .engine import Run, choose_device
from .model import Transformer
from .randomness import isolated


def read(path: str | Path):
    """Read tensor archives, including the original NumPy per-digit loss arrays."""
    if Path(path).name != "5_digit_addition_infinite_per_token.pth":
        return torch.load(path, weights_only=True, map_location="cpu")
    from numpy.lib import NumpyVersion

    if NumpyVersion(np.__version__) >= "2.0.0":
        from numpy._core.multiarray import _reconstruct
    else:
        from numpy.core.multiarray import _reconstruct
    with torch.serialization.safe_globals(
        [
            (_reconstruct, "numpy.core.multiarray._reconstruct"),
            np.ndarray,
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
        ]
    ):
        return torch.load(path, weights_only=True, map_location="cpu")


def snapshots(
    path: str | Path,
    epochs: Iterable[int] | None = None,
    *,
    device: str = "auto",
    random_state: int | None = None,
    fraction: float | None = None,
    operation: str | None = None,
) -> Iterator[Run]:
    """Read modular full_run_data or a trainer final.pth. Missing split metadata must be supplied."""
    d = read(path)
    c = d.get("config", {})
    seed = c.get("seed") if random_state is None else random_state
    frac = c.get("frac_train") if fraction is None else fraction
    op = operation or c.get("fn_name")
    if seed is None or frac is None or op is None:
        raise ValueError("Provide random_state, fraction and operation for files without metadata")
    if op == "rand":
        raise ValueError("The old random task did not store a fixed target table")
    if "state_dicts" in d:
        states = dict(zip(d["epochs"], d["state_dicts"], strict=True))
    else:
        states = {d.get("epoch", 0): d["model"]}
    for step in states if epochs is None else epochs:
        sd = states[step]
        width, vocab = sd["embed.W_E"].shape
        heads, dim, _ = sd["blocks.0.attn.W_K"].shape
        net = dict(
            vocab=vocab,
            outputs=vocab,
            context=3,
            width=width,
            heads=heads,
            head_dim=dim,
            hidden=sd["blocks.0.mlp.W_in"].size(0),
            activation=c.get("act_type", "relu"),
            layers=sum(k.endswith("attn.W_K") for k in sd),
        )
        with isolated(seed, torch.device("cpu")):
            model = Transformer(**net)
        model.load_state_dict(sd)
        cfg = dict(
            task="modular",
            params=dict(p=vocab - 1, operation=op, fraction=frac),
            network=net,
            random_state=seed,
            model_type="transformer",
            inference_only=True,
        )
        yield Run(cfg, model.to(choose_device(device)).eval(), int(step))


def paper(
    path: str | Path,
    *,
    reference: int = 40000,
    epochs: Iterable[int] | None = None,
    device: str = "auto",
    plot: bool = True,
    all_frequencies: bool = True,
) -> tuple:
    """Recreate the reference snapshot and metric curves on selected stored epochs."""
    steps = list(range(0, reference, 100)) if epochs is None else list(epochs)
    runs = snapshots(path, [reference, *steps], device=device)
    ref = analyze_run(next(runs), plot=plot, all_frequencies=all_frequencies)
    rows = (
        trajectory(runs, ref["key_freqs"], plot=plot, all_frequencies=all_frequencies)
        if steps
        else []
    )
    return ref, rows


def saved_curves(folder: str | Path, *, plot: bool = True) -> dict:
    """Figures 21, 23–25 and skip trigrams. Keep original test sampling intervals."""
    from .plots import lines

    folder = Path(folder)
    figures = {}
    for task in ("5_digit_addition", "induction_head", "skip_trigram"):
        for mode in ("finite", "infinite"):
            name = task + "_" + mode
            if name == "5_digit_addition_infinite":
                d = dict(train_losses=read(folder / (name + "_train.pth")))
                token = np.asarray(read(folder / (name + "_per_token.pth")))
                figures["digits"] = lines(
                    {f"digit {i}": col for i, col in enumerate(token.T)}
                    | {"train": d["train_losses"]},
                    name,
                    show=plot,
                )
            else:
                d = read(folder / (name + ".pth"))
            if isinstance(d, list):
                d = dict(train_losses=d)
            train = d["train_losses"]
            fig = lines(
                {"train": train},
                name,
                x=np.arange(1, len(train) + 1),
                show=False,
                log=mode == "finite",
            )
            if "test_losses" in d:
                stride = d.get("data_config", {}).get("num_batches", 1)
                fig.add_scatter(
                    x=np.arange(1, len(d["test_losses"]) + 1) * stride,
                    y=d["test_losses"],
                    name="test",
                    mode="lines",
                )
            figures[name] = fig
            if plot:
                fig.show()
    return figures
