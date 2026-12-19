"""Plotly figures are returned even when shown. Save any figure with write_html()."""

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def style(fig: go.Figure, title: str, show: bool) -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_white",
        margin=dict(t=80, b=55, l=55, r=20),
        hovermode="closest",
        legend=dict(orientation="h", y=-0.22),
    )
    if show:
        fig.show()
    return fig


def lines(
    series: Mapping[str, Sequence],
    title: str,
    x=None,
    *,
    log: bool = False,
    show: bool = True,
    xlabel: str = "Step",
    markers: Sequence[int] = (),
) -> go.Figure:
    """Compare series. Use the buttons to switch between linear and logarithmic scales."""
    fig = go.Figure()
    for name, y in series.items():
        fig.add_scatter(
            x=x if x is not None else np.arange(len(y)),
            y=list(y),
            name=name,
            mode="lines+markers" if len(y) < 15 else "lines",
        )
    for pos in markers:
        fig.add_vline(x=pos, line_dash="dot", opacity=0.4)
    fig.update_xaxes(title=xlabel)
    fig.update_yaxes(type="log" if log else "linear")
    fig.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=1,
                y=1.19,
                active=int(log),
                buttons=[
                    dict(label=k, method="relayout", args=[{"yaxis.type": k}])
                    for k in ("linear", "log")
                ],
            )
        ]
    )
    return style(fig, title, show)


def compare(runs: Mapping, metric: str = "test_loss", *, show: bool = True) -> go.Figure:
    """Use each run's own step grid, including early stops and irregular sampling."""
    fig = go.Figure()
    for name, run in runs.items():
        fig.add_scatter(
            x=[r["step"] for r in run.history],
            y=[r[metric] for r in run.history],
            mode="lines+markers",
            name=name,
        )
    fig.update_xaxes(title="Step")
    return style(fig, metric, show)


def training(rows: list[dict], *, show: bool = True) -> dict:
    """Learning curves and task-specific diagnostics."""
    x = [r["step"] for r in rows]
    figs = {}
    for key in ("loss", "acc"):
        figs[key] = lines(
            {s: [r[s + "_" + key] for r in rows] for s in ("train", "test")},
            key,
            x,
            show=show,
            log=key == "loss",
        )
    for key in (
        "train_digit_loss",
        "test_digit_loss",
        "train_class_loss",
        "test_class_loss",
        "attention_grad",
    ):
        if key in rows[0]:
            data = {
                str(i): [r[key][i] if key in r else None for r in rows]
                for i in range(len(rows[0][key]))
            }
            figs[key] = lines(data, key, x, show=show)
    return figs


def _slider(fig: go.Figure) -> None:
    steps = [
        dict(
            label=f.name,
            method="animate",
            args=[[f.name], {"mode": "immediate", "frame": {"duration": 0}}],
        )
        for f in fig.frames
    ]
    fig.update_layout(sliders=[dict(steps=steps)])


def heatmap(array, title: str, *, show: bool = True, x=None, y=None) -> go.Figure:
    """Matrix or sequence of matrices with a slider."""
    values = np.asarray(array)

    def trace(a):
        return go.Heatmap(z=a, x=x, y=y, colorscale="RdBu_r", zmid=0)

    if values.ndim == 2:
        fig = go.Figure(trace(values))
    else:
        fig = go.Figure(
            data=[trace(values[0])],
            frames=[go.Frame(data=[trace(v)], name=str(i)) for i, v in enumerate(values)],
        )
        _slider(fig)
    return style(fig, title, show)


def sequence_curves(path: str | Path = "reference/sequences.pt", *, show: bool = True) -> dict:
    """Plot compact historical series, each using its own saved steps."""
    from .analysis import load_analysis

    figs = {}
    for key, series in load_analysis(path).items():
        fig = go.Figure()
        for name, (x, y) in series.items():
            fig.add_scatter(x=x.numpy(), y=y.numpy(), mode="lines", name=name)
        fig.update_xaxes(title="Step")
        fig.update_yaxes(title="Loss", type="log" if key.endswith("_finite") else "linear")
        figs[key] = style(fig, key, show)
    return figs


def facets(values, name: str, show: bool) -> go.Figure:
    count = len(values)
    fig = make_subplots(
        rows=(count + 1) // 2, cols=2, subplot_titles=[f"{name} {i}" for i in range(count)]
    )
    for i, arr in enumerate(values):
        fig.add_trace(go.Heatmap(z=np.asarray(arr), coloraxis="coloraxis"), i // 2 + 1, i % 2 + 1)
    fig.update_layout(coloraxis_colorscale="Blues", height=300 * ((count + 1) // 2))
    fig.update_xaxes(title="b")
    fig.update_yaxes(title="a")
    return style(fig, name, show)


def snapshot(d: dict, *, show: bool = True, frequency: int | None = None) -> dict:
    """Figures 3–5 and 8. Choose a populated neuron cluster when 14 is absent."""
    if "fourier_embedding" not in d:
        coeffs = d["cos_coeffs"]
        return {"cos_coeffs": lines({"cos": coeffs.tolist()}, "Logit Fourier coefficients",
                                    x=np.arange(1, len(coeffs) + 1), xlabel="Frequency k", show=show)}
    figs = {}
    p = len(d["fourier_embedding"])
    prefix = "" if d.get("direct_readout", True) else "Direct residual path · "
    labels = ["DC"] + [f"{'cos' if i%2 else 'sin'} {(i+1)//2}" for i in range(1, p)]
    for name, value in [
        ("Embedding", d["fourier_embedding"]),
        ("Neuron → logits", d["fourier_readout"].norm(dim=1) if "fourier_readout" in d else None),
    ]:
        if value is not None:
            bars = go.Figure()
            for offset, label in [(1, "cos"), (2, "sin")]:
                heights = np.asarray(value)[offset::2]
                bars.add_bar(name=label, x=np.arange(1, len(heights) + 1), y=heights)
            bars.update_xaxes(title="Frequency k")
            figs[name] = style(bars, name if name == "Embedding" else prefix + name, show)
    if "attention" not in d:
        return figs
    figs["heads"] = facets(
        d["attention"][:, :, 0].T.reshape(-1, p, p), "Attention to a · head", show
    )
    figs["neurons"] = facets(d["neuron_acts"][:, :4].T.reshape(-1, p, p), "MLP neuron", show)
    figs["logits"] = heatmap(
        d["fourier_logits"], "Logit norm · Fourier basis", x=labels, y=labels, show=show
    )
    figs["explained"] = style(
        go.Figure(go.Histogram(x=np.asarray(d["neuron_frac_explained"]), nbinsx=20)),
        "Fraction of variance explained",
        show,
    )
    freq = np.asarray(d["neuron_freqs"])
    if frequency is None and (freq > 0).any():
        frequency = 14 if 14 in freq else int(np.bincount(freq[freq > 0]).argmax())
    ids = np.where(freq == frequency)[0]
    if len(ids):
        figs["cluster"] = heatmap(
            d["fourier_readout"][:, ids], f"{prefix}Readout · k={frequency}", x=ids, y=labels, show=show
        )
    if "score_spectrum" in d:
        figs["qk"] = heatmap(
            d["score_spectrum"], "Attention score to a · Fourier spectrum by head",
            x=labels, y=labels, show=show,
        )
        return figs
    figs["qk"] = lines(
        {f"head {i}": np.asarray(row) for i, row in enumerate(d["fourier_attention"])},
        "QK weights in Fourier basis",
        labels,
        xlabel="Component",
        show=show,
    )
    return figs


def progress(rows: list[dict], *, show: bool = True, markers: Sequence[int] = ()) -> dict:
    """Figures 2, 6, 10–12 and 3D ablations, using true checkpoint steps."""
    x = [r["step"] for r in rows]
    figs = {}

    def draw(title, series, log=False):
        figs[title] = lines(series, title, x, log=log, show=show, markers=markers)

    def cols(*names):
        return {key: [r[key] for r in rows] for key in names}

    draw("Accuracy", cols("train_acc", "test_acc"))
    draw("Loss", cols("train_loss", "test_loss"), True)
    draw("Restricted loss", cols("trig_loss", "trig_loss_train", "test_loss", "train_loss"), True)
    draw("Restricted accuracy", cols("trig_acc", "trig_acc_train", "test_acc", "train_acc"))
    draw("Test / restricted loss", cols("ratio"), True)
    draw("Squared parameter norm", cols("total_weights"))
    draw(
        "Squared norms by parameter",
        {k: [r["sum_sq_weights"][k] for r in rows] for k in rows[0]["sum_sq_weights"]},
    )
    keys = rows[0]["key_freqs"]
    for key in ("cos_coeffs", "cos_sim"):
        draw(key, {f"k={k}": [float(r[key][k - 1]) for r in rows] for k in keys})
    for dim in ("2D", "3D"):
        for metric in ("loss", "acc"):
            key = f"excluded_{metric}_{dim}"
            base = cols("train_" + metric, "test_" + metric)
            draw(key + " · joint", base | cols(key + "_full"), metric == "loss")
            draw(
                key,
                base | {f"k={k}": [r[key][r["frequencies"].index(k)] for r in rows] for k in keys},
                metric == "loss",
            )
    return figs


def export(figures: dict, folder: str | Path, fmt: str = "html") -> None:
    """Export HTML offline. Static image formats additionally need Kaleido."""
    import re

    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for name, fig in figures.items():
        target = folder / (re.sub(r"[^\w-]+", "_", name) + "." + fmt)
        if fmt == "html":
            fig.write_html(target, include_plotlyjs="directory")
        else:
            fig.write_image(target)


def scatter(x, y, *, title: str = "", color=None, show: bool = True) -> go.Figure:
    """Scatter plot with optional frame dimension and per-point color."""
    y = np.atleast_2d(y)
    x = np.broadcast_to(x, y.shape)

    def trace(i):
        colors = None if color is None else np.broadcast_to(color, y.shape)[i]
        return go.Scatter(x=x[i], y=y[i], mode="markers", marker=dict(color=colors))

    fig = go.Figure(trace(0))
    if len(y) > 1:
        fig.frames = [go.Frame(data=[trace(i)], name=str(i)) for i in range(len(y))]
        _slider(fig)
    return style(fig, title, show)


def animate_lines(values, *, title: str = "", show: bool = True) -> go.Figure:
    """Animate a (frames, series, points) or (frames, points) array."""
    frames = [
        go.Frame(data=[go.Scatter(y=row, mode="lines") for row in np.atleast_2d(v)], name=str(i))
        for i, v in enumerate(values)
    ]
    fig = go.Figure(data=frames[0].data, frames=frames)
    _slider(fig)
    return style(fig, title, show)
