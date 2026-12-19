"""Public presets. Parameters shared by all tasks live in experiment()."""

from typing import Callable

import numpy as np
import torch

from .engine import Data, Run, choose_device, fit, make_data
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
    beta2: float = 0.98,
    high_precision: bool = True,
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
    """Train add, subtract, x2xyy2 or rand. Optionally analyze final addition weights."""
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
    from pathlib import Path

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
