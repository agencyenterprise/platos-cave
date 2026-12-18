import math
from typing import Any

import numpy as np
import plotly.graph_objects as go

# validated reference palette (light mode): categorical slots 1-2, text inks, recessive grid, sequential blue ramp
NEGATIVE, POSITIVE = "#257de0", "#f47230"
TEXT, TEXT_SECONDARY, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FONT = "Inter, ui-sans-serif, system-ui, -apple-system, sans-serif"  # the page's font
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def base_layout(fig: go.Figure, title: str, x_title: str, y_title: str) -> go.Figure:
    """Shared look: white surface in the page's font, a left-aligned title, text-colored labels, recessive grid,
    legend in one row above the plot."""
    fig.update_layout(
        template="none",  # plotly 7's default template has settings the plotly.js in gradio cannot read
        title={"text": title, "font": {"size": 15, "color": TEXT, "weight": 600}, "x": 0.01, "xanchor": "left"},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": FONT, "color": TEXT_SECONDARY, "size": 12},
        margin={"l": 64, "r": 24, "t": 80, "b": 56},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "font": {"color": TEXT}},
        hoverlabel={"bgcolor": SURFACE, "bordercolor": GRID, "font": {"color": TEXT, "family": FONT, "size": 12}},
    )
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="", title_standoff=12)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="", title_standoff=12)
    return fig


def subtitled(title: str, subtitle: str) -> str:
    """A chart title with a quieter second line."""
    return f"{title}<br><span style='font-size:12px;font-weight:400;color:{TEXT_SECONDARY}'>{subtitle}</span>"


def score_histogram(rows: list[dict[str, Any]], probe: str, bins: int = 30) -> go.Figure:
    """Distribution of one probe's scores. With labels, one step line per class, each as a share of its class so
    unbalanced classes stay comparable; without labels, plain counts."""
    scores = np.array([row[probe] for row in rows], dtype=float)
    edges = np.histogram_bin_edges(scores, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    labeled = [row for row in rows if row.get("label") is not None]
    fig = go.Figure()
    if not labeled:
        counts, _ = np.histogram(scores, edges)
        fig.add_bar(
            x=centers,
            y=counts,
            marker={"color": NEGATIVE, "cornerradius": 3},
            name="prompts",
            hovertemplate="score %{x:.2f}: %{y}<extra></extra>",
        )
        fig.update_layout(bargap=0.08, showlegend=False)
        return base_layout(
            fig,
            f"{probe}: score distribution ({len(rows)} prompts, no labels)",
            "probe score (higher = more likely positive)",
            "prompts",
        )
    for name, label, color in (("negative", 0, NEGATIVE), ("positive", 1, POSITIVE)):
        values = np.array([row[probe] for row in labeled if row["label"] == label], dtype=float)
        if len(values) == 0:
            continue
        counts, _ = np.histogram(values, edges)
        fig.add_scatter(
            x=centers, y=counts / len(values), mode="lines", line={"shape": "hvh", "width": 2, "color": color},
            name=f"{name} (n={len(values)})", hovertemplate=f"{name}: score %{{x:.2f}}, %{{y:.1%}} of class<extra></extra>",
        )  # fmt: skip
    unlabeled = len(rows) - len(labeled)
    note = f", {unlabeled} unlabeled not shown" if unlabeled else ""
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickformat=".0%")
    return base_layout(
        fig, f"{probe}: scores by label{note}", "probe score (higher = more likely positive)", "share of class"
    )


def selection_heatmap(selection: list[dict[str, Any]], probe: str) -> go.Figure:
    """Pooled val AUROC of the probe fit at every (depth, k) the hub offers, with the chosen cell outlined."""
    pooled = [row for row in selection if row["model"] == "pooled"]
    depths = sorted({row["depth"] for row in pooled})
    ks = sorted({row["k"] for row in pooled})
    z = [[None] * len(ks) for _ in depths]
    selected = None
    for row in pooled:
        i, j = depths.index(row["depth"]), ks.index(row["k"])
        z[i][j] = row["val_auroc"]
        if row.get("selected"):
            selected = (i, j, row["val_auroc"])
    scale = [[step / (len(BLUES) - 1), color] for step, color in enumerate(BLUES)]
    fig = go.Figure(
        go.Heatmap(
            z=z, x=[str(k) for k in ks], y=[str(d) for d in depths], colorscale=scale, xgap=2, ygap=2,
            colorbar={"title": {"text": "val AUROC"}, "thickness": 12},
            hovertemplate="depth %{y}, k %{x}: pooled val AUROC %{z:.3f}<extra></extra>",
        )
    )  # fmt: skip
    if selected is not None:
        i, j, value = selected
        values = [row["val_auroc"] for row in pooled if not math.isnan(row["val_auroc"])]
        dark = (value - min(values)) / ((max(values) - min(values)) or 1) > 0.5  # upper half of the ramp
        fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5, line={"color": TEXT, "width": 2})
        fig.add_annotation(
            x=j, y=i, text=f"selected<br>{value:.3f}", showarrow=False,
            font={"color": SURFACE if dark else TEXT, "size": 11},
        )  # fmt: skip
    fig.update_layout(height=max(360, 140 + 40 * len(depths)))  # gradio's plot breaks on a short figure
    # the labels look numeric, so plotly would make linear axes; cells and the outline are placed by index
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="category")
    return base_layout(
        fig,
        f"{probe}: where the probe was placed (pooled val AUROC per depth and k)",
        "k (hub dimensions)",
        "relative depth",
    )


CONSENSUS = "#b3b3b3"  # neutral context layer: where the hub's own models agree
SYMBOLS = ["circle", "square", "diamond", "cross", "x", "circle-open", "square-open", "diamond-open"]


def hub_cloud(
    cloud: dict[str, Any],
    space: str,
    label: str,
    seen: dict[str, bool],
    highlight: str | None,
    n_anchors: int,
    offsets: bool,
    texts: dict[str, str],
) -> go.Figure:
    """Held-out anchor prompts in one hub space, drawn in 3-D: the hub's consensus in gray, each model's own
    positions colored by role (blue: fit the hub, orange: registered later) and told apart by symbol. The highlighted
    model is drawn larger, optionally with a line from each of its points to the consensus for the same prompt."""
    ids = cloud["val_ids"]
    rows = np.random.default_rng(0).permutation(len(ids))[:n_anchors]  # a fixed sample, so the view is stable
    hover = [texts.get(ids[i], ids[i])[:140] for i in rows]
    consensus = cloud["consensus"][space].numpy()[rows]
    fig = go.Figure()
    fig.add_scatter3d(
        x=consensus[:, 0], y=consensus[:, 1], z=consensus[:, 2], mode="markers", name="hub consensus",
        marker={"size": 2.5, "color": CONSENSUS}, text=hover, hovertemplate="consensus<br>%{text}<extra></extra>",
    )  # fmt: skip
    placed = [m for m in seen if space in cloud["models"].get(m, {})]
    for i, model in enumerate(placed):
        points = cloud["models"][model][space].numpy()[rows]
        big = model == highlight
        color = NEGATIVE if seen[model] else POSITIVE
        role = "fit the hub" if seen[model] else "registered"
        fig.add_scatter3d(
            x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", name=f"{model} ({role})",
            marker={"size": 5 if big else 3, "color": color, "symbol": SYMBOLS[i % len(SYMBOLS)],
                    "opacity": 1.0 if big else 0.6},
            text=hover, hovertemplate=f"{model}<br>%{{text}}<extra></extra>",
        )  # fmt: skip
        if big and offsets:
            # one segment per prompt, from the consensus to this model; None breaks the line between segments
            segments = [np.stack([consensus[j], points[j], [np.nan] * 3]) for j in range(len(rows))]
            line = np.concatenate(segments)
            fig.add_scatter3d(
                x=line[:, 0], y=line[:, 1], z=line[:, 2], mode="lines", name=f"{model}: offset from consensus",
                line={"color": color, "width": 2}, opacity=0.5, hoverinfo="skip",
            )  # fmt: skip
    shown = cloud["axes"][space]["shown"]
    missing = [m for m in seen if m not in placed]
    note = f" · not placed yet: {', '.join(missing)}" if missing else ""
    axis = {"showticklabels": False, "title": "", "gridcolor": GRID, "backgroundcolor": SURFACE, "zeroline": False}
    subtitle = f"{len(rows)} held-out anchor prompts · these 3 axes show {shown:.0%} of the space's spread{note}"
    base_layout(fig, subtitled(label, subtitle), "", "")
    fig.update_layout(
        scene={"xaxis": axis, "yaxis": axis, "zaxis": axis, "aspectmode": "cube"},
        height=640,
        margin={"l": 0, "r": 0, "t": 70, "b": 70},
        legend={"orientation": "h", "y": 0, "yanchor": "top", "x": 0, "itemsizing": "constant"},  # below the scene
    )
    return fig


def fit_bars(rows: list[dict[str, Any]], highlight: str | None) -> go.Figure:
    """Each model's alignment error in one space, lowest first, with the range of the models that fit the hub shaded."""
    rows = sorted(rows, key=lambda row: row["error"])
    seen = [row["error"] for row in rows if row["seen"]]
    fig = go.Figure()
    fig.add_vrect(x0=min(seen), x1=max(seen), fillcolor="#eef5fd", line_width=0, layer="below")
    for is_seen, name, color in ((True, "fit the hub", NEGATIVE), (False, "registered", POSITIVE)):
        group = [row for row in rows if row["seen"] == is_seen]
        if not group:
            continue
        fig.add_bar(
            y=[row["model"] for row in group], x=[row["error"] for row in group], orientation="h", name=name,
            marker={"color": color, "cornerradius": 4, "line": {"color": [TEXT if r["model"] == highlight else color for r in group],
                                             "width": [2 if r["model"] == highlight else 0 for r in group]}},
            text=[f"{row['error']:.3f}" for row in group], textposition="outside", textfont={"color": TEXT},
            hovertemplate="%{y}: alignment error %{x:.3f}<extra></extra>",
        )  # fmt: skip
    fig.update_yaxes(categoryorder="array", categoryarray=[row["model"] for row in rows][::-1])
    fig.update_xaxes(range=[0, max(row["error"] for row in rows) * 1.25])
    fig.update_layout(height=190 + 34 * len(rows), bargap=0.35, barmode="overlay")
    base_layout(
        fig, subtitled("Alignment error in this space", "shaded: range of the models the hub was fit on · ~1.4 = a "
        "random map"), "alignment error (lower = lines up better)", "",
    )  # fmt: skip
    fig.update_layout(margin={"t": 100})  # room for the two-line title above the legend
    return fig
