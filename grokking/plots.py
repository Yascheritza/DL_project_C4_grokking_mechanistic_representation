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
    draw("Restricted loss", cols("trig_loss_test", "trig_loss_train", "test_loss", "train_loss"), True)
    draw("Restricted accuracy", cols("trig_acc_test", "trig_acc_train", "test_acc", "train_acc"))
    # Older caches stored a ratio against all-grid loss.
    draw("Test / restricted loss", {"ratio": [
        r["test_loss"] / r["trig_loss_test"] if r["trig_loss_test"] else None for r in rows
    ]}, True)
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


def plot_online_vs_posthoc(seed: int, metric: str = "rl", *, detailed, posthoc_trajs):
    d = detailed[seed]
    k = len(posthoc_trajs[seed][-1]["key_freqs"])
    fig = go.Figure()
    if metric == "rl":
        fig.add_trace(go.Scatter(x=d["step"], y=d["test_loss"], name="Test Loss", line=dict(color="#EF553B")))
        fig.add_trace(go.Scatter(x=d["step"], y=d["posthoc_rl"], name=f"Post-hoc Restricted (K={k})", line=dict(color="#636EFA")))
        fig.add_trace(go.Scatter(x=d["step"], y=d["online_rl"], name=f"Online Restricted W_L (K={k})", line=dict(color="#00CC96", dash="dash")))
        title = f"Seed {seed} (K={k}): Online vs Post-hoc Restricted Loss"
    else:
        fig.add_trace(go.Scatter(x=d["step"], y=d["test_loss"], name="Test Loss", line=dict(color="#EF553B")))
        fig.add_trace(go.Scatter(x=d["step"], y=d["posthoc_excl"], name=f"Post-hoc Excluded 2D (K={k})", line=dict(color="#636EFA")))
        fig.add_trace(go.Scatter(x=d["step"], y=d["online_excl"], name=f"Online Excluded 2D W_L (K={k})", line=dict(color="#00CC96", dash="dash")))
        title = f"Seed {seed} (K={k}): Online vs Post-hoc Excluded Loss"

    # Отметки границ из ставок Pre-registration: 2500 и 5000
    fig.add_vline(x=2500, line_dash="dot", line_color="gray", annotation_text="t=2500")
    fig.add_vline(x=5000, line_dash="dot", line_color="gray", annotation_text="t=5000")
    fig.update_yaxes(type="log", title="Loss (log scale)")
    fig.update_xaxes(title="Step")
    fig.update_layout(title=title, hovermode="x unified", template="plotly_white")
    return fig


def polynomial_progress(history, rows, *, title, warmup, show=True):
    """Training thresholds and post-hoc 2D spectral diagnostics for one run."""
    from .analysis import first_step

    fig = make_subplots(rows=3, cols=2, vertical_spacing=0.11, subplot_titles=[
        "Ошибка · Train и Test", "Точность · Train и Test",
        "Restricted Loss · Test", "Excluded Loss · Train",
        "Число пар для 85% энергии", "Энергия финальных пар",
    ])
    for r, c, data, key, label, color in [
        (1, 1, history, "train_loss", "Train", "#2463ad"),
        (1, 1, history, "test_loss", "Test", "#d45924"),
        (1, 2, history, "train_acc", "Train", "#2463ad"),
        (1, 2, history, "test_acc", "Test", "#d45924"),
        (2, 1, rows, "test_loss", "Test", "#d45924"),
        (2, 1, rows, "restricted_loss_test", "Restricted", "#008675"),
        (2, 2, rows, "train_loss", "Train", "#2463ad"),
        (2, 2, rows, "excluded_loss_train", "Excluded", "#97468c"),
        (3, 1, rows, "K_2d_85", "K₈₅", "#526173"),
        (3, 2, rows, "eta_final", "Доля энергии", "#008675"),
    ]:
        fig.add_scatter(x=[x["step"] for x in data], y=[x[key] for x in data],
                        name=label, legendgroup=label, mode="lines", line_color=color,
                        showlegend=(r, c) == (1, 1) or r == 2 and label in ("Restricted", "Excluded"),
                        row=r, col=c)
    for r, c in ((1, 1), (2, 1), (2, 2)):
        fig.update_yaxes(type="log", row=r, col=c)
    for r, c in ((1, 2), (3, 2)):
        fig.update_yaxes(range=[-0.02, 1.02], tickformat=".0%", row=r, col=c)
    if warmup:
        fig.add_vline(x=warmup, line_color="#adb5bd", line_dash="dash")
    for r, c, data, key, threshold, above, label, color in [
        (1, 1, history, "train_loss", 0.001, False, "T_train", "#2463ad"),
        (1, 1, history, "test_loss", 0.1, False, "T_test", "#d45924"),
        (1, 2, history, "test_acc", 0.95, True, "T_acc", "#d45924"),
        (2, 1, rows, "restricted_loss_test", 0.1, False, "T_R", "#008675"),
    ]:
        fig.add_hline(y=threshold, line_color=color, line_dash="dot", row=r, col=c)
        step = first_step(data, key, threshold, above=above)
        if step is not None:
            value = next(x[key] for x in data if x["step"] == step)
            fig.add_scatter(x=[step], y=[value], name=f"{label} = {step}", mode="markers",
                            marker=dict(size=10, color=color, symbol="diamond"), row=r, col=c)
    fig.update_xaxes(title_text="Шаг", row=3)
    fig.update_layout(title=title, template="plotly_white", height=920,
                      hovermode="x unified", legend=dict(orientation="h", y=-0.08))
    if show:
        fig.show()
    return fig


def layernorm_comparison(histories, trajectories, *, title, show=True):
    """Overlay the two normalization conditions separately for each depth."""
    from .analysis import first_step

    panels = [
        ("train_loss", "Train Loss"), ("test_loss", "Test Loss"),
        ("train_acc", "Train Accuracy"), ("test_acc", "Test Accuracy"),
        ("grad_norm", "Норма градиента"), ("restricted_loss_test", "Restricted Loss · Test"),
        ("excluded_loss_train", "Excluded Loss · Train"),
    ]
    fig = make_subplots(
        rows=len(panels), cols=2, shared_xaxes=True, vertical_spacing=0.036,
        subplot_titles=[f"{label} · {depth}" for _, label in panels for depth in ("1 слой", "2 слоя")],
    )
    for row, (metric, _) in enumerate(panels, 1):
        for depth in (1, 2):
            for norm, label, color in [(False, "Без LayerNorm", "#c85828"), (True, "Pre-LN", "#1868b0")]:
                source = trajectories if metric in ("restricted_loss_test", "excluded_loss_train") else histories
                values = source[depth, norm]
                fig.add_scatter(
                    x=[r["step"] for r in values], y=[r[metric] for r in values],
                    name=label, legendgroup=label, showlegend=row == depth == 1,
                    mode="lines", line=dict(color=color, width=2), row=row, col=depth,
                )
                if metric in ("test_loss", "restricted_loss_test"):
                    step = first_step(values, metric, 0.1)
                    if step is not None:
                        point = next(r for r in values if r["step"] == step)
                        fig.add_scatter(x=[step], y=[point[metric]], name=label, legendgroup=label,
                                        mode="markers", marker=dict(color=color, symbol="diamond", size=10),
                                        showlegend=False, row=row, col=depth)
            if metric in ("test_loss", "restricted_loss_test"):
                fig.add_hline(y=0.1, line_color="gray", line_dash="dot", row=row, col=depth)
            if metric.endswith("_acc"):
                fig.update_yaxes(tickformat=".1%", rangemode="tozero", row=row, col=depth)
            else:
                fig.update_yaxes(type="log", row=row, col=depth)
    fig.update_xaxes(title_text="Шаг обучения", row=len(panels))
    fig.update_layout(title=title, template="plotly_white", height=1750, margin=dict(t=140),
                      hovermode="x unified", legend=dict(orientation="h", y=1.045))
    if show:
        fig.show()
    return fig


WD_GROUPS = {
    "loss": ("Ошибки", [("train_loss", "Train Loss", 1e-3), ("test_loss", "Test Loss", 0.1)]),
    "accuracy": ("Точность", [("train_acc", "Train Accuracy", 0.95), ("test_acc", "Test Accuracy", 0.95)]),
    "restricted": ("Спектральные потери", [("trig_loss_test", "Restricted · Test", 0.1),
                                           ("excluded_loss_2D_full", "Excluded · Train", None)]),
    "norms": ("Нормы L2", [("grad_norm", "Градиенты", None), ("weight_norm", "Веса", None)]),
    "energy": ("Доля энергии топ-4 частот MLP", [("top4_share", "Топ-4", None)]),
}


_WD_COLORS = {0.: "#2166ac", 0.1: "#c34900", 0.5: "#008060", 1.: "#8634aa"}


def _wd_styles(seed):
    seeds = [seed] if isinstance(seed, (int, np.integer)) else list(seed)
    return {s: (("solid", "dash", "dot", "dashdot")[i % 4],
                ("", "/", "x", ".")[i % 4]) for i, s in enumerate(seeds)}


def _wd_layout(fig, title, rows):
    fig.update_annotations(font_size=13, yshift=6)
    position = (dict(yref="container", y=0, yanchor="bottom") if hasattr(fig.layout.legend, "yref")
                else dict(y=-0.16, yanchor="top"))
    fig.update_xaxes(automargin=True, tickfont_size=11)
    fig.update_yaxes(automargin=True, tickfont_size=11)
    fig.update_layout(
        template="plotly_white", height=160+rows*290, hovermode="x unified",
        title=dict(text=title, x=.03, y=1, yanchor="top", pad_t=12, font_size=16),
        margin=dict(t=88, b=120, l=62, r=28),
        legend=dict(orientation="h", x=.5, xanchor="center", font_size=12, **position),
    )


def weight_decay_comparison(runs, seed, *, group=None, show=True):
    """Select a compact metric group or keep the complete figure for existing callers."""
    if group is None:
        title = "Weight decay"
        panels = [panel for _, items in WD_GROUPS.values() for panel in items]
    elif group in ("train", "test"):
        title = "Обучающая выборка" if group == "train" else "Тестовая выборка"
        panels = [item for name in ("loss", "accuracy") for item in WD_GROUPS[name][1]
                  if item[0].startswith(group)]
    else:
        title, panels = WD_GROUPS[group]
    styles = _wd_styles(seed)
    fig = make_subplots(rows=len(panels), cols=2, shared_yaxes=True,
                        horizontal_spacing=.10, vertical_spacing=.15 if len(panels)<=2 else .035,
                        subplot_titles=[f"{label} · {depth}" for _, label, _ in panels
                                        for depth in ("1 слой", "2 слоя")])
    seen = set()
    for (s, depth, wd), record in sorted(runs.items()):
        if s not in styles:
            continue
        dash, pattern = styles[s]
        label = f"WD {wd:g} · {s}"
        for i, (metric, _, _) in enumerate(panels, 1):
            common = dict(name=label, legendgroup=label, showlegend=label not in seen, row=i, col=depth)
            if metric == "top4_share":
                fig.add_bar(x=[f"WD {wd:g}"], y=[record["top4_share"]], marker_color=_WD_COLORS[wd],
                            marker_pattern_shape=pattern, offsetgroup=str(s), **common)
                seen.add(label)
                continue
            if metric == "weight_norm":
                points = [(r["step"], r["total_weights"]**0.5) for r in record["curve"]]
            else:
                data = record["curve"] if metric in ("trig_loss_test", "excluded_loss_2D_full") else record["history"]
                points = [(r["step"], r[metric]) for r in data if r.get(metric) is not None]
            if points:
                x, y = zip(*points)
                seen.add(label)
                fig.add_scatter(x=x, y=y, line=dict(color=_WD_COLORS[wd], dash=dash, width=1.7),
                                marker_symbol="diamond" if pattern else "circle",
                                mode="lines" if len(x) > 1 else "markers", **common)
    for i, (metric, _, threshold) in enumerate(panels, 1):
        if threshold is not None:
            fig.add_hline(y=threshold, line_dash="dot", line_color="gray", row=i, col="all")
        if metric.endswith("_acc") or metric == "top4_share":
            fig.update_yaxes(tickformat=".0%", range=[-0.02, 1.02], row=i)
        elif metric != "weight_norm":
            fig.update_yaxes(type="log", row=i)
    if group!="energy":
        fig.update_xaxes(title_text="Шаг оптимизатора", row=min(len(panels),8), title_font_size=12)
    fig.update_layout(barmode="group")
    _wd_layout(fig, title + " · seed " + ", ".join(map(str, styles)), len(panels))
    if show:
        fig.show()
    return fig


def wd_frequency_comparison(rows, seed, *, show=True):
    """Final-block readout spectrum and per-example test accuracy for each depth."""
    styles = _wd_styles(seed)
    selected = sorted((r for r in rows if r["seed"] in styles),
                      key=lambda r: (r["seed"], r["WD"], r["layers"]))
    fig = make_subplots(rows=2, cols=2, vertical_spacing=.21, horizontal_spacing=.10,
        shared_yaxes=True, subplot_titles=["Энергия частот · 1 слой", "Энергия частот · 2 слоя",
                                         "Точность на тесте · 1 слой", "Точность на тесте · 2 слоя"])
    labels = list(dict.fromkeys(f"WD {r['WD']:g} · {r['seed']}" for r in selected))
    for layer in (1, 2):
        subset = [r for r in selected if r["layers"] == layer]
        if not subset:
            continue
        fig.add_heatmap(x=list(range(1, len(subset[0]["readout_shares"])+1)),
                        y=[f"WD {r['WD']:g} · {r['seed']}" for r in subset],
                        z=[r["readout_shares"] for r in subset], coloraxis="coloraxis",
                        hovertemplate="%{y}<br>k = %{x} · %{z:.2%}<extra></extra>", row=1, col=layer)
    seen = set()
    for r in selected:
        wd, s = r["WD"], r["seed"]
        label = f"WD {wd:g} · {s}"
        fig.add_bar(x=["Все", "Топ-4", "Случ. 4", "Чистые"],
                    y=[r["class_full_acc"], r["class_top4_acc"], r["class_random_acc"], r["class_clean_acc"]],
                    row=2, col=r["layers"], marker_color=_WD_COLORS[wd], marker_pattern_shape=styles[s][1],
                    name=label, legendgroup=label, offsetgroup=label, showlegend=label not in seen)
        seen.add(label)
    fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1], row=1)
    fig.update_yaxes(tickformat=".0%", range=[0,1.02], row=2)
    fig.update_xaxes(title_text="Частота k", row=1, title_font_size=12)
    _wd_layout(fig, "Спектр и фильтрация · seed " + ", ".join(map(str, styles)), 2)
    fig.update_layout(barmode="group", hovermode="closest",
                      coloraxis=dict(colorscale="Blues", cmin=0,
                                     colorbar=dict(tickformat=".0%", thickness=10, len=.44, y=.80)))
    if show:
        fig.show()
    return fig
