import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

from platos_cave.gui import charts
from platos_cave.gui.hub_view import HubView
from platos_cave.gui.jobs import Job, JobRunner
from platos_cave.gui.runs import (
    LabelSettings,
    MonitorRequest,
    MonitorRun,
    check_labels,
    check_name,
    dataset_rows,
    list_monitor_runs,
    monitor_dir,
    register_probe,
    run_monitor,
    save_dataset,
    stage_probe,
)
from platos_cave.hub import workflow
from platos_cave.hub.datasets import DatasetLibrary
from platos_cave.hub.prompts import PromptSet
from platos_cave.hub.universal_hub import PROBE_KINDS
from platos_cave.models.model_wrapper import ModelSpec

HUB_MODEL, NEW_MODEL = "A model already in the hub", "A new model (Hugging Face id)"
SAVED, NEW_DATA = "A dataset saved in the hub", "New prompts"
ALL = "__all__"  # split choice meaning every prompt
NO_HIGHLIGHT = "(none)"
FIT_NOTE = (
    "**Fit** is how far a model's held-out anchor prompts land from where the hub's own models put them, in a probe's "
    "space (0 = perfect, ~1.4 = a random map). It needs no labels. Within the range of the models the hub was fit on, "
    "a model lines up as well as they do; above it, expect the probe to transfer less well.\n\n"
    "**Layer read** is the layer (from 0) of the model the probe reads. Models the hub was fit on are read at the "
    "layer nearest the probe's depth; a model added later is read at whichever layer lined up best in a search. "
    "**Error of hub-building models** is the lowest and highest error among the models the hub was fit on, each "
    "scored against the others: the yardstick for the model's own error."
)
TRANSFER_NOTE = (
    "**Transfer** is leave-one-model-out: each training model is left out of training and of choosing depth and k, "
    "then scored on its val prompts. The left-out model still helped fit the hub, so treat it as an optimistic "
    "estimate for a new model."
)
CLOUD_NOTE = (
    "Each point is one held-out anchor prompt, placed where a model puts it in the chosen hub space. **Gray** is the "
    "hub's consensus (the average of the models it was fit on), **blue** the models the hub was fit on, **orange** "
    "models registered afterwards; symbols tell models apart, and clicking a legend entry hides it. A model that "
    "lines up well sits on the gray cloud; the lines show how far the highlighted model lands from it, prompt by "
    "prompt. Drag to rotate, scroll to zoom. The bars give the true error in the full space, which the 3-D view can "
    "only approximate."
)
CHECK_COLUMNS = ["model", "role", "labeled", "dropped (unparsed)", "train +", "train -", "val +", "val -", "status"]
TRANSFER_COLUMNS = ["held out", "AUROC", "95% CI", "val prompts", "positives", "depth", "k"]
DATASET_COLUMNS = ["dataset", "from", "prompts", "splits", "labels for", "activations cached for"]


def table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> pd.DataFrame:
    """Rows as a DataFrame; with no rows, an empty one with these columns."""
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns or [])


def prompt_text(messages: list[dict[str, str]]) -> str:
    """The last user turn of a conversation, for display."""
    return next((turn["content"] for turn in reversed(messages) if turn["role"] == "user"), "")


def text(value: str | None) -> str | None:
    """A form field's text, stripped, or None when blank."""
    return (value or "").strip() or None


def describe_prompts(file: str | None, path: str | None) -> str:
    """What a prompts file holds, shown as soon as it is uploaded or its path typed: the prompt count, its splits and
    any label column, or what is wrong with it."""
    source = file or text(path)
    if not source:
        return ""
    if not Path(source).exists():
        return f"⚠ No file at `{source}` on this machine."
    try:
        prompts = PromptSet.load(source)
    except ValueError as error:
        return f"⚠ {error}"
    except Exception as error:  # noqa: BLE001 - shown in the form, e.g. a line that is not JSON
        return f"⚠ Could not read {Path(source).name}: {type(error).__name__}: {error}"
    counts = Counter(prompts.splits.get(i, "(no split)") for i in prompts.ids)
    splits = ", ".join(f"`{name}` ({n})" for name, n in counts.items())
    labels = f"; {len(prompts.labels)} with a 0/1 `label` column" if prompts.labels else ""
    return f"✓ {Path(source).name}: {len(prompts.ids)} prompts. Splits: {splits}{labels}."


def stat_tiles(view: HubView) -> str:
    """The hub's headline numbers as a row of tiles, shown in the page's banner. The two model tiles carry the colors
    the charts use for models that fit the hub (blue) and models registered since (orange)."""
    tiles = [
        (len(view.seen), "models the hub was fit on", ", ".join(view.seen), "seen"),
        (len(view.registered), "models registered since", ", ".join(view.registered) or "none yet", "registered"),
        (len(view.probes), "probes", ", ".join(view.probes) or "none yet", "probe"),
        (
            f"{len(view.config['fit_ids']):,}",
            "anchor prompts it was fit on",
            f"{len(view.config['val_ids']):,} more held out",
            "anchor",
        ),
    ]
    cells = "".join(
        f'<div class="um-tile um-{role}"><div class="um-tile-label"><span class="um-dot"></span>{label}</div>'
        f'<div class="um-tile-number">{number}</div><div class="um-tile-detail" title="{detail}">{detail}</div></div>'
        for number, label, detail, role in tiles
    )
    return f'<div class="um-tiles">{cells}</div>'


# ---- look ---------------------------------------------------------------------------------------------------------

# the charts' blue (charts.NEGATIVE) as a full ramp, so buttons, sliders and focus rings match the plots
BLUE = gr.themes.Color(
    c50="#eef5fd", c100="#d9e9fb", c200="#b5d3f6", c300="#86b6ef", c400="#5296e7", c500="#257de0",
    c600="#1d67bd", c700="#185399", c800="#134077", c900="#0e2f57", c950="#0a2040", name="hub_blue",
)  # fmt: skip
INK, MUTED, LINE = "#0f172a", "#64748b", "#e6eaf0"


def theme() -> gr.themes.Base:
    """Light, quiet surfaces with the charts' blue as the only accent."""
    return gr.themes.Base(
        primary_hue=BLUE,
        secondary_hue=BLUE,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "Menlo", "monospace"],
    ).set(
        body_background_fill="#f3f5f9",
        body_text_color=INK,
        body_text_color_subdued=MUTED,
        background_fill_primary="#ffffff",
        background_fill_secondary="#f8fafc",
        border_color_primary=LINE,
        block_background_fill="#ffffff",
        block_border_color=LINE,
        block_border_width="1px",
        block_radius="14px",
        block_shadow="none",
        block_label_text_color=MUTED,
        block_label_text_size="12px",
        block_label_text_weight="500",
        block_label_background_fill="transparent",
        block_label_border_width="0px",
        block_title_text_color="#334155",
        block_title_text_size="13px",
        block_title_text_weight="500",
        block_info_text_color=MUTED,
        block_info_text_size="12px",
        input_background_fill="#f8fafc",
        input_background_fill_focus="#ffffff",
        input_border_color=LINE,
        input_border_width="1px",
        input_border_color_focus="#86b6ef",
        input_shadow_focus="0 0 0 4px rgba(37, 125, 224, 0.12)",
        input_radius="10px",
        checkbox_label_background_fill="#f8fafc",
        checkbox_label_background_fill_hover="#f1f5f9",
        checkbox_label_background_fill_selected="#eef5fd",
        checkbox_label_border_color=LINE,
        checkbox_label_border_color_selected="#86b6ef",
        checkbox_label_border_width="1px",
        checkbox_label_text_color_selected="#134077",
        checkbox_label_padding="8px 14px",
        checkbox_background_color_selected="#257de0",
        checkbox_border_color_selected="#257de0",
        slider_color="#257de0",
        button_large_radius="12px",
        button_small_radius="10px",
        button_large_padding="14px 22px",
        button_primary_background_fill="linear-gradient(135deg, #2f8bf0 0%, #1d67bd 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #257de0 0%, #185399 100%)",
        button_primary_text_color="#ffffff",
        button_primary_border_color="transparent",
        button_primary_shadow="0 8px 20px -8px rgba(37, 125, 224, 0.6)",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_hover="#f1f5f9",
        button_secondary_border_color=LINE,
        button_secondary_text_color=INK,
        table_border_color="#eef1f5",
        table_even_background_fill="#ffffff",
        table_odd_background_fill="#fafbfd",
        table_row_focus="#eef5fd",
        accordion_text_color="#1d67bd",
    )


CSS = """
.gradio-container { max-width: 1320px !important; width: 100% !important; margin: 0 auto !important;
  padding: 24px 24px 48px !important; }
.gradio-container .prose code { font-size: 0.86em; background: #f1f5f9; padding: 1px 6px; border-radius: 6px; }

/* ---- banner: the hub's name and headline numbers, on every tab ---- */
.um-hero { position: relative; overflow: hidden; border-radius: 22px !important; padding: 26px 28px 24px !important;
  gap: 22px !important; color: #ffffff;
  background:
    radial-gradient(900px 340px at 88% -30%, rgba(47, 139, 240, 0.55), transparent 60%),
    radial-gradient(700px 300px at -5% 130%, rgba(244, 114, 48, 0.22), transparent 60%),
    radial-gradient(rgba(255, 255, 255, 0.07) 1px, transparent 1px) 0 0 / 22px 22px,
    linear-gradient(135deg, #0a1328 0%, #0f2350 100%);
  box-shadow: 0 24px 48px -28px rgba(10, 19, 40, 0.65); }
.um-hero .block, .um-hero .form, .um-hero .html-container { background: transparent !important; border: none !important;
  box-shadow: none !important; padding: 0 !important; }
.um-hero-top { align-items: center !important; }
.um-brand { display: flex; align-items: center; gap: 16px; }
.um-logo { width: 46px; height: 46px; border-radius: 14px; flex: none; display: grid; place-items: center;
  background: linear-gradient(135deg, #3b95f5 0%, #1d5fc0 100%);
  box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.18) inset, 0 10px 24px -8px rgba(47, 139, 240, 0.8); }
.um-eyebrow-light { font-family: var(--font-mono); font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase;
  color: #8fb8ee; }
.um-title { font-size: 26px; font-weight: 700; letter-spacing: -0.025em; color: #ffffff; line-height: 1.15; }
.um-where { display: flex; gap: 10px; align-items: center; margin-top: 6px; flex-wrap: wrap; }
.um-chip { background: rgba(255, 255, 255, 0.1); border: 1px solid rgba(255, 255, 255, 0.16); color: #ffffff;
  border-radius: 999px; padding: 2px 11px; font-weight: 600; font-size: 12px; }
.um-path { font-family: var(--font-mono); font-size: 12px; color: #94a3b8; }
.um-ghost { background: rgba(255, 255, 255, 0.08) !important; color: #ffffff !important;
  border: 1px solid rgba(255, 255, 255, 0.2) !important; box-shadow: none !important; backdrop-filter: blur(6px); }
.um-ghost:hover { background: rgba(255, 255, 255, 0.16) !important; }

.um-tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.um-tile { border-radius: 16px; padding: 16px 18px; background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.12); backdrop-filter: blur(8px); min-width: 0; }
.um-tile-label { display: flex; align-items: center; gap: 8px; color: #cbd5e1; font-size: 13px; }
.um-dot { width: 8px; height: 8px; border-radius: 999px; background: #64748b; flex: none; }
.um-seen .um-dot { background: #257de0; box-shadow: 0 0 0 3px rgba(37, 125, 224, 0.3); }
.um-registered .um-dot { background: #f47230; box-shadow: 0 0 0 3px rgba(244, 114, 48, 0.3); }
.um-tile-number { font-size: 40px; font-weight: 700; color: #ffffff; letter-spacing: -0.035em; line-height: 1.05;
  margin-top: 8px; font-variant-numeric: tabular-nums; }
.um-tile-detail { color: #94a3b8; font-size: 12.5px; margin-top: 4px; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }

/* ---- tabs: a segmented pill ---- */
.um-tabs { margin-top: 18px; gap: 18px !important; }
.um-tabs .tab-wrapper { border: none !important; padding: 0 !important; }
.um-tabs .tab-container:not(.visually-hidden) { display: inline-flex !important; width: auto !important; gap: 4px;
  padding: 5px !important; background: #ffffff; border: 1px solid #e6eaf0; border-radius: 999px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); }
.um-tabs button[role="tab"] { border: none !important; border-radius: 999px !important; padding: 8px 20px !important;
  font-size: 14px !important; font-weight: 500 !important; color: #64748b !important; background: transparent;
  transition: background 0.15s, color 0.15s; }
.um-tabs button[role="tab"]:hover { color: #0f172a !important; background: #f1f5f9; }
.um-tabs button[role="tab"].selected { color: #ffffff !important; background: #0f1d3a !important;
  font-weight: 600 !important; }
.um-tabs button[role="tab"]::after { display: none !important; }
.um-tabs .tabitem { padding: 0 !important; border: none !important; gap: 16px !important; }

/* ---- page intros ---- */
.um-page { padding: 6px 4px 2px; }
.um-page h1 { font-size: 24px; font-weight: 700; letter-spacing: -0.025em; color: #0f172a; margin: 0; }
.um-page p { color: #64748b; font-size: 14.5px; line-height: 1.6; margin: 6px 0 0; max-width: 920px; }

/* ---- cards: one surface per section, its parts flat inside it ---- */
.um-card { background: #ffffff !important; border: 1px solid #e6eaf0 !important; border-radius: 20px !important;
  padding: 22px 24px !important; gap: 14px !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 12px 32px -20px rgba(15, 23, 42, 0.18); }
.um-card .block, .um-card .form { border: none !important; box-shadow: none !important;
  background: transparent !important; }
.um-card > .block, .um-card > .form, .um-card .row > .block, .um-card .form > .block { padding-left: 0 !important;
  padding-right: 0 !important; }
.um-card .form { gap: 16px !important; }
.um-card-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; }
.um-eyebrow { font-family: var(--font-mono); font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase;
  color: #2f7fd9; margin-bottom: 4px; }
.um-card-title { font-size: 19px; font-weight: 700; letter-spacing: -0.02em; color: #0f172a; line-height: 1.25; }
.um-card-text { color: #64748b; font-size: 13.5px; line-height: 1.55; margin-top: 4px; max-width: 880px; }

/* numbered form steps */
.um-step-head { display: flex; gap: 16px; align-items: flex-start; }
.um-step-n { flex: none; font-family: var(--font-mono); font-weight: 600; font-size: 13px; color: #1d67bd;
  background: #eef5fd; border: 1px solid #d9e9fb; border-radius: 10px; width: 38px; height: 38px;
  display: grid; place-items: center; }

/* "how to read" notes: quiet footnotes at the bottom of a card */
.um-card .gr-accordion { border-top: 1px solid #eef1f5 !important; border-radius: 0 !important;
  padding: 12px 0 0 !important; margin-top: 2px; }
.um-card .gr-accordion .label-wrap { font-size: 13px !important; font-weight: 500; color: #1d67bd; }
.um-card .gr-accordion .prose { font-size: 13.5px; color: #475569; line-height: 1.6; }

/* tables: sans, aligned digits, a framed surface */
table, .cell-wrap, .header-content { font-family: var(--font) !important; font-variant-numeric: tabular-nums; }
.um-card .table-wrap { border: 1px solid #e6eaf0 !important; border-radius: 12px !important; }
th, .header-cell { font-weight: 600 !important; color: #475569 !important; background: #f8fafc !important;
  font-size: 12.5px !important; text-transform: none; }

/* uploads keep a dashed drop zone inside a card */
.um-card .um-upload { border: 1.5px dashed #cbd5e1 !important; border-radius: 14px !important;
  background: #fafbfd !important; padding: 10px 14px !important; }
.um-card .um-upload:hover { border-color: #86b6ef !important; background: #f5f9fe !important; }

/* a plot with nothing to show yet takes no room */
.um-plot:has(> .empty), .um-plot:has(.empty.unpadded_box) { display: none !important; }

/* a status line under a button */
.um-status .prose { font-size: 14px; }
.um-note { background: #f8fafc !important; border-radius: 12px !important; padding: 10px 14px !important; }

/* the job log reads like a terminal */
.um-log textarea { font-family: var(--font-mono) !important; font-size: 12.5px !important; line-height: 1.6 !important;
  background: #0b1222 !important; color: #dbe5f3 !important; border: 1px solid #1e293b !important;
  border-radius: 12px !important; padding: 14px 16px !important; }

.um-run { min-height: 54px; font-size: 16px !important; font-weight: 600 !important; letter-spacing: -0.01em; }
.um-align-end { align-items: flex-end !important; }
"""

# gradio follows the browser's dark mode; the charts and colors here are drawn for light, so keep the page light
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""

LOGO = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3.2"/><circle cx="4.5" cy="6" r="1.8"/>'
    '<circle cx="19.5" cy="6" r="1.8"/><circle cx="4.5" cy="18" r="1.8"/><circle cx="19.5" cy="18" r="1.8"/>'
    '<path d="M6 7l3.4 3M18 7l-3.4 3M6 17l3.4-3M18 17l-3.4-3"/></svg>'
)


def header_html(hub_dir: Path) -> str:
    """The banner's title: the hub's name and where it lives."""
    return (
        f'<div class="um-brand"><div class="um-logo">{LOGO}</div><div>'
        f'<div class="um-eyebrow-light">Universal monitor</div><div class="um-title">Plato’s Cave</div>'
        f'<div class="um-where"><span class="um-chip">{hub_dir.name}</span>'
        f'<span class="um-path">{hub_dir.resolve()}</span></div></div></div>'
    )


def page_intro(title: str, text: str) -> gr.HTML:
    """A tab's title and what it does."""
    return gr.HTML(f'<div class="um-page"><h1>{title}</h1><p>{text}</p></div>')


@contextmanager
def card(title: str, text: str = "", eyebrow: str = "") -> Iterator[gr.Column]:
    """One section of a tab, on its own surface, headed by a title and a line on what it shows."""
    with gr.Column(elem_classes="um-card") as column:
        top = f'<div class="um-eyebrow">{eyebrow}</div>' if eyebrow else ""
        body = f'<div class="um-card-text">{text}</div>' if text else ""
        gr.HTML(f'<div class="um-card-head"><div>{top}<div class="um-card-title">{title}</div>{body}</div></div>')
        yield column


@contextmanager
def step(n: int, title: str, text: str = "") -> Iterator[gr.Column]:
    """A numbered step of a form, as its own card."""
    with gr.Column(elem_classes="um-card") as column:
        body = f'<div class="um-card-text">{text}</div>' if text else ""
        gr.HTML(
            f'<div class="um-step-head"><div class="um-step-n">{n:02d}</div><div><div class="um-card-title">{title}'
            f"</div>{body}</div></div>"
        )
        yield column


class HubApp:
    def __init__(self, hub_dir: str | Path, store: workflow.StateStore, results_dir: str | Path):
        """A web GUI over one hub: see it, monitor a model with its probes, and register new probes. GPU work runs as
        background jobs, one at a time."""
        self.hub_dir = Path(hub_dir)
        self.store = store
        self.results_dir = Path(results_dir)
        self.library = DatasetLibrary(self.hub_dir)
        self.runner = JobRunner()

    # ---- everything that lists the hub's contents ---------------------------------------------------------------

    def hub_state(self) -> tuple:
        """Updates for every component that lists the hub's models, probes or datasets (after a load, a reload, or a
        job that changed the hub)."""
        view = HubView(self.hub_dir)
        probes = list(view.probes)
        datasets = self.library.names()
        spaces = view.spaces()
        newest = view.registered[-1] if view.registered else NO_HIGHLIGHT
        return (
            table(view.model_rows()),
            table(view.probe_rows()),
            gr.Dropdown(choices=probes, value=probes[0] if probes else None),
            gr.Dropdown(choices=list(view.models), value=next(iter(view.models), None)),
            gr.CheckboxGroup(choices=probes, value=probes),
            gr.Dropdown(choices=datasets, value=datasets[0] if datasets else None),
            table(dataset_rows(view, self.store), DATASET_COLUMNS),
            stat_tiles(view),
            gr.Dropdown(choices=spaces, value=spaces[0][1] if spaces else None),
            gr.Dropdown(choices=[NO_HIGHLIGHT, *view.models], value=newest),
        )

    # ---- summary ------------------------------------------------------------------------------------------------

    def draw_summary(self, space: str | None, highlight: str | None, n_anchors: float, offsets: bool) -> tuple:
        """The cloud and the error bars for one space."""
        if not space:
            return None, None, ""
        view = HubView(self.hub_dir)
        label = {value: name for name, value in view.spaces()}[space]
        highlight = None if highlight in (None, NO_HIGHLIGHT) else highlight
        bars = charts.fit_bars(view.error_rows(space), highlight)
        if view.cloud is None or space not in view.cloud["consensus"]:
            note = (
                "⚠ This hub has no 3-D picture yet (it was saved before the GUI could draw one). Add it from the "
                f"cached anchor activations, on CPU: `platos-cave cloud --hub {self.hub_dir} "
                "--reuse-cache outputs/activations`, then click Reload hub."
            )
            return None, bars, note
        seen = {name: model["seen"] for name, model in view.models.items()}
        cloud = charts.hub_cloud(
            view.cloud, space, label, seen, highlight, int(n_anchors), offsets, view.anchor_texts()
        )
        return cloud, bars, ""

    def probe_detail(self, probe: str | None) -> tuple:
        """One probe's placement grid and transfer folds."""
        if not probe:
            return None, table([], TRANSFER_COLUMNS)
        view = HubView(self.hub_dir)
        return (
            charts.selection_heatmap(view.probes[probe]["selection"], probe),
            table(view.transfer_rows(probe), TRANSFER_COLUMNS),
        )

    # ---- run probes ---------------------------------------------------------------------------------------------

    def monitored_name(self, model_source: str, hub_model: str | None, hf_id: str | None, name: str | None) -> str:
        """The hub name of the model the Run probes form is about (blank while a new model's id is not typed yet)."""
        if model_source == HUB_MODEL:
            return hub_model or ""
        return text(name) or (text(hf_id) or "").split("/")[-1].lower()

    def dataset_choice(self, dataset, model_source, hub_model, hf_id, name) -> tuple:
        """The split picker and a note on labels for a saved dataset and the model being monitored."""
        if not dataset or dataset not in self.library.names():
            return gr.Dropdown(choices=[], value=None), ""
        info = self.library.describe(dataset)
        model = self.monitored_name(model_source, hub_model, hf_id, name)
        choices = [(f"all prompts ({info['prompts']})", ALL)] + [(f"{s} ({n})", s) for s, n in info["splits"].items()]
        trained = model in info["label_models"] and info["val_split"] in info["splits"]
        value = info["val_split"] if trained else ALL
        if model in info["label_models"]:
            labels = f"✓ **Labels for {model}** are saved with this dataset, so AUROC will be shown."
        elif info["prompt_labels"]:
            labels = "✓ **Labels** in the prompts hold for every model, so AUROC will be shown."
        else:
            labels = f"No labels for {model or 'this model'} in this dataset: you will get scores, without AUROC."
        if trained:
            labels += (
                f" {model} helped train probe {dataset} on the '{info['train_split']}' prompts; the "
                f"'{info['val_split']}' split is picked so the number is not inflated by them."
            )
        return gr.Dropdown(choices=choices, value=value), f"From: {info['source']}.  \n{labels}"

    def submit_monitor(
        self, model_source, hub_model, hf_id, name, template_kwargs, probes, data_source, dataset, dataset_split,
        prompts_file, prompts_path, split, labels_file, labels_path, positive, negative, save_as, n_examples,
        max_new_tokens,
    ) -> tuple[str, int]:  # fmt: skip
        """Validate the Run probes form and queue the run."""
        if not probes:
            raise gr.Error("Step 2: pick at least one probe.")
        view = HubView(self.hub_dir)
        model, spec = self.monitored_model(view, model_source, hub_model, hf_id, name, template_kwargs)
        if data_source == SAVED:
            if not dataset:
                raise gr.Error("Step 3: pick a saved dataset, or choose 'New prompts'.")
            prompts = str(self.library.prompts_path(dataset))
            labels = self.library.labels_path(dataset, model)
            labels, split, positive, negative = str(labels) if labels else None, dataset_split, None, None
            split = None if split in (None, ALL) else split
        else:
            prompts = prompts_file or text(prompts_path)
            if not prompts or not Path(prompts).exists():
                raise gr.Error("Step 3: upload a prompts JSONL, or give a path to one that exists on this machine.")
            labels = labels_file or (text(labels_path) or "").replace("{model}", model) or None
            if labels and not Path(labels).exists():
                raise gr.Error(f"Step 3: no labels file at {labels}.")
            split, positive, negative = text(split), text(positive), text(negative)
        try:
            PromptSet.load(prompts).split_ids(split)  # fail now, not after loading a model
            if data_source == NEW_DATA and text(save_as):
                save_dataset(self.hub_dir, text(save_as), prompts, model, labels, positive, negative)
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            raise gr.Error(f"Step 3: can't use those prompts: {error}")
        request = MonitorRequest(
            model, spec, prompts, list(probes), split, labels, positive, negative, int(n_examples), int(max_new_tokens)
        )
        out_dir = monitor_dir(self.results_dir, model)
        job = self.runner.submit(
            "monitor", f"{model} x {', '.join(probes)}", lambda: run_monitor(self.hub_dir, self.store, request, out_dir)
        )
        return self.job_status(job), job.id

    def monitored_model(
        self, view: HubView, model_source, hub_model, hf_id, name, template_kwargs
    ) -> tuple[str, ModelSpec | None]:
        """Step 1 of the Run probes form: the model's hub name, and its spec when it must be registered first."""
        if model_source == HUB_MODEL:
            if not hub_model:
                raise gr.Error("Step 1: pick a model.")
            return hub_model, None
        if not text(hf_id):
            raise gr.Error("Step 1: give the model's Hugging Face id, e.g. microsoft/phi-4.")
        try:
            kwargs = json.loads(template_kwargs or "{}")
            model = check_name(self.monitored_name(model_source, hub_model, hf_id, name), "model name")
        except (json.JSONDecodeError, ValueError) as error:
            raise gr.Error(f"Step 1: {error}")
        if model in view.models:
            if view.models[model]["spec"]["hf_id"] != text(hf_id):
                raise gr.Error(f"Step 1: the hub already has a model named {model} with a different id.")
            return model, None  # already registered: reuse it
        return model, ModelSpec(model, text(hf_id), kwargs)

    def job_status(self, job: Job) -> str:
        """One line on where a job is, with the last line of its log while it runs."""
        if job.status == "queued":
            return f"Job {job.id} queued ({self.runner.queued_ahead(job)} ahead of it)."
        if job.status == "running":
            last = next((line for line in reversed(job.log(20).splitlines()) if line.strip()), "")
            return f"Job {job.id} running ({job.duration()}): `{last[-160:]}`"
        if job.status == "failed":
            return f"⚠ Job {job.id} failed: {job.error}. See the Jobs tab for the log."
        return f"✓ Job {job.id} finished in {job.duration()}."

    def poll_monitor(self, job_id: int | None) -> tuple:
        """Timer tick for the Run probes tab: update the status line, and show the run once its job finishes."""
        unchanged = (gr.skip(),) * 10  # the hub listings, refreshed only when a job finishes (it may add a model)
        if not job_id:
            return gr.skip(), gr.skip(), gr.skip(), *unchanged
        job = self.runner.jobs[job_id]
        if job.status in ("queued", "running"):
            return self.job_status(job), gr.skip(), gr.skip(), *unchanged
        if job.status == "failed":
            return self.job_status(job), None, gr.skip(), *self.hub_state()
        key = f"{job.result.parent.name}/{job.result.name}"
        runs = gr.Dropdown(choices=list_monitor_runs(self.results_dir), value=key)
        return self.job_status(job), None, runs, *self.hub_state()

    def newest_run(self) -> gr.Dropdown:
        """The run picker, listing every finished run, with the newest picked."""
        runs = list_monitor_runs(self.results_dir)
        return gr.Dropdown(choices=runs, value=runs[0] if runs else None)

    def show_run(self, key: str | None) -> tuple:
        """A finished monitor run: header, per-probe summary, fit, and the first probe's chart and examples."""
        if not key:
            return "", table([]), gr.update(visible=False), table([]), gr.Dropdown(choices=[]), None, table([]), None
        run = MonitorRun.load(self.results_dir / "monitor" / key)
        probes = [row["probe"] for row in run.summary]
        model = run.meta["model"]
        view = HubView(self.hub_dir)
        labeled = "with labels (AUROC shown)" if any("auroc" in row for row in run.summary) else "without labels"
        added = run.meta.get("spec") is not None  # this run mapped the model into the hub
        fit = (
            f"{model} was added to the hub by this run: its fit below says how far to trust the probes on it."
            if added
            else f"{model} was already in the hub: its fit is on the **Summary** tab."
        )
        header = (
            f"### {model} &nbsp;·&nbsp; {view.models[model]['spec']['hf_id']}\n"
            f"{len(run.scores)} prompts{' in split ' + run.meta['split'] if run.meta['split'] else ''}, {labeled}. "
            f"Run saved in `{run.dir}`.  \n{fit}"
        )
        names = {"block": "layer read", "n": "prompts", "n_labeled": "labeled"}
        summary = [
            {names.get(k, k): round(v, 3) if isinstance(v, float) else v for k, v in row.items() if k != "model"}
            for row in run.summary
        ]
        hist, examples = self.run_probe(key, probes[0])
        files = [str(run.dir / name) for name in ("scores.jsonl", "summary.jsonl", "examples.jsonl")]
        return (
            header,
            table(summary),
            gr.update(visible=added),
            table(view.fit_rows(model, probes) if added else []),
            gr.Dropdown(choices=probes, value=probes[0]),
            hist,
            examples,
            files,
        )

    def run_probe(self, key: str | None, probe: str | None) -> tuple:
        """One probe's score distribution and example prompts with the model's responses, in a finished run."""
        if not key or not probe:
            return None, table([])
        run = MonitorRun.load(self.results_dir / "monitor" / key)
        examples = [
            {
                "": f"{row['side']} #{row['rank']}",
                "score": round(row["score"], 3),
                "label": row["label"],
                "prompt": prompt_text(row["prompt"]),
                "response": row["response"],
            }
            for row in run.examples
            if row["probe"] == probe
        ]
        return charts.score_histogram(run.scores, probe), table(examples)

    # ---- register a probe ---------------------------------------------------------------------------------------

    def stage_and_check(
        self, name, prompts_file, prompts_path, label_files, labels_path, positive, negative, train_split, val_split,
        val_fraction, min_per_class, overwrite,
    ) -> tuple[Path, list[dict[str, Any]], str, LabelSettings, list[str]]:  # fmt: skip
        """Copy the probe's prompts and labels into the results directory and check each hub model's labels. Returns
        the staged directory, the per-model check rows, notes to show, the label settings, and the models that can
        train."""
        view = HubView(self.hub_dir)
        name = text(name) or ""
        try:
            check_name(name, "probe name")
        except ValueError as error:
            raise gr.Error(f"Step 1: {error}")
        if name in view.probes and not overwrite:
            raise gr.Error(f"Step 1: the hub already has a probe named {name}. Pick another name or tick 'Replace'.")
        prompts = prompts_file or text(prompts_path)
        if not prompts or not Path(prompts).exists():
            raise gr.Error("Step 1: upload the probe's prompts JSONL, or give a path to one on this machine.")
        try:
            stage, unmatched = stage_probe(
                self.results_dir, name, prompts, label_files or [], list(view.models), text(labels_path)
            )
        except ValueError as error:
            raise gr.Error(f"Step 2: {error}")
        settings = LabelSettings(
            text(positive), text(negative), train_split, val_split, float(val_fraction), int(min_per_class)
        )
        try:
            rows = check_labels(view, stage, settings)
        except ValueError as error:
            raise gr.Error(f"Step 1, the prompts file: {error}")
        ok = [row["model"] for row in rows if row["status"].startswith("✓")]
        notes = []
        if unmatched:
            notes.append(f"⚠ Label files that match no hub model (name them `<model>.jsonl`): {', '.join(unmatched)}.")
        if not ok:
            notes.append("⚠ No model has enough labels to train the probe.")
        elif len(ok) == 1:
            notes.append("⚠ Only one model can train the probe, so there will be no transfer estimate.")
        else:
            notes.append(f"✓ {len(ok)} models will train the probe: {', '.join(ok)}.")
        return stage, rows, "\n\n".join(notes), settings, ok

    def check_probe(self, *form) -> tuple:
        """The 'Check labels' button: staging and checks only, no GPU."""
        _, rows, notes, _, _ = self.stage_and_check(*form)
        return table(rows, CHECK_COLUMNS), notes

    def submit_probe(self, *form) -> tuple:
        """The 'Register' button: check again, then queue training on the models that passed."""
        *form, kind = form
        stage, rows, notes, settings, ok = self.stage_and_check(*form)
        if not ok:
            raise gr.Error("No model has enough labels to train the probe.")
        name = text(form[0])
        job = self.runner.submit(
            "register", f"probe {name} on {', '.join(ok)}",
            lambda: register_probe(self.hub_dir, self.store, name, stage, ok, kind, settings),
        )  # fmt: skip
        return table(rows, CHECK_COLUMNS), notes, self.job_status(job), job.id

    def poll_probe(self, job_id: int | None) -> tuple:
        """Timer tick for the Register tab: status, and the new probe's placement and transfer once trained."""
        unchanged = (gr.skip(),) * 10  # the hub listings, refreshed only when a job finishes (it adds a probe)
        if not job_id:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), *unchanged
        job = self.runner.jobs[job_id]
        if job.status in ("queued", "running"):
            return self.job_status(job), gr.skip(), gr.skip(), gr.skip(), *unchanged
        if job.status == "failed":
            return self.job_status(job), None, None, table([], TRANSFER_COLUMNS), *unchanged
        heatmap, transfer = self.probe_detail(job.result)
        status = (
            f"{self.job_status(job)} Probe {job.result} is in the local hub (not pushed), and its prompts and labels "
            f"are saved as dataset '{job.result}' for the Run probes tab."
        )
        return status, None, heatmap, transfer, *self.hub_state()

    # ---- jobs ---------------------------------------------------------------------------------------------------

    def poll_jobs(self, job_id: float | None) -> tuple:
        """Timer tick for the Jobs tab: the jobs table and one job's log (the newest when none is picked)."""
        jobs = self.runner.jobs
        job = jobs.get(int(job_id or 0)) or (jobs[max(jobs)] if jobs else None)
        return table(self.runner.rows()), job.log() if job else ""

    # ---- layout -------------------------------------------------------------------------------------------------

    def build(self) -> gr.Blocks:
        """The page: Summary (the hub, its models and probes), Run probes, Register probe and Jobs tabs, refreshed by
        one 2-second timer."""
        with gr.Blocks(title="Plato’s Cave · universal monitor") as demo:
            with gr.Column(elem_classes="um-hero"):
                with gr.Row(elem_classes="um-hero-top"):
                    gr.HTML(header_html(self.hub_dir))
                    with gr.Column(scale=0, min_width=140):
                        reload = gr.Button("↻  Reload hub", size="sm", elem_classes="um-ghost")
                stats = gr.HTML()
            timer = gr.Timer(2)

            with gr.Tabs(elem_classes="um-tabs"):
                with gr.Tab("Summary"):
                    with card(
                        "The hub in 3-D",
                        "Held-out anchor prompts as each model places them in one hub space. A model that lines up "
                        "sits on the gray consensus; the bars give each model's exact error.",
                        "Alignment",
                    ):
                        with gr.Row(equal_height=True):
                            space_pick = gr.Dropdown(label="Hub space", choices=[], scale=3)
                            highlight = gr.Dropdown(label="Highlight model", choices=[], scale=2)
                            n_anchors = gr.Slider(50, 1000, value=250, step=50, label="Anchor prompts shown", scale=2)
                            offsets = gr.Checkbox(
                                value=False,
                                label="Show misalignment lines",
                                info="Join the highlighted model's points to the consensus",
                                scale=2,
                            )
                        with gr.Row():
                            cloud = gr.Plot(elem_classes="um-plot", label="The hub, in 3-D", show_label=False, scale=3)
                            bars = gr.Plot(elem_classes="um-plot", label="Fit", show_label=False, scale=2)
                        cloud_note = gr.Markdown(elem_classes="um-status")
                        with gr.Accordion("How to read the cloud", open=False):
                            gr.Markdown(CLOUD_NOTE)

                    with card("Models", "Every model in the hub, and how well it lines up in each probe's space.",
                              "Fit"):  # fmt: skip
                        models_df = gr.Dataframe(label="Each model's fit in each probe's space", interactive=False)
                        with gr.Accordion("How to read fit", open=False):
                            gr.Markdown(FIT_NOTE)

                    with card(
                        "Probes",
                        "Each probe was trained in the hub at the depth and k that scored best on its val prompts.",
                        "Monitors",
                    ):
                        probes_df = gr.Dataframe(label="Probes", show_label=False, interactive=False, wrap=True)
                        probe_pick = gr.Dropdown(label="Details of probe", choices=[])
                        with gr.Row():
                            heatmap = gr.Plot(
                                elem_classes="um-plot",
                                label="Placement: which depth and k the probe was trained in",
                                show_label=False,
                            )
                            transfer_df = gr.Dataframe(
                                label="Transfer (leave one model out)", interactive=False, headers=TRANSFER_COLUMNS
                            )
                        with gr.Accordion("How to read transfer", open=False):
                            gr.Markdown(TRANSFER_NOTE)

                with gr.Tab("Run probes"):
                    page_intro(
                        "Run probes",
                        "Score prompts with the hub's probes on one model. A new model is first mapped into the hub "
                        "from the hub's own anchor prompts (no labels; one GPU pass). Probes read the last prompt "
                        "token, so they predict the behavior <i>before</i> the model answers; the examples show what "
                        "it then said. Running probes never changes them: to add one, use <b>Register probe</b>.",
                    )
                    with step(1, "Model", "A model already in the hub, or a new one to map in first."):
                        model_source = gr.Radio([HUB_MODEL, NEW_MODEL], value=HUB_MODEL, show_label=False)
                        hub_model = gr.Dropdown(label="Hub model", choices=[])
                        with gr.Row(visible=False) as new_model:
                            hf_id = gr.Textbox(label="Hugging Face id", placeholder="Qwen/Qwen3-0.6B")
                            name = gr.Textbox(label="Short name (optional)", placeholder="qwen3-0.6b")
                            template_kwargs = gr.Textbox(
                                label="Chat-template options (JSON)",
                                value="{}",
                                info="Passed to the tokenizer's chat template. Usually {}. For models that think by "
                                'default, turn it off, e.g. {"enable_thinking": false} for Qwen3.',
                            )
                    with step(2, "Probes", "Each probe scores every prompt."):
                        probes = gr.CheckboxGroup(show_label=False, choices=[])
                    with step(3, "Prompts to score", "A dataset saved in the hub, or a new prompts file."):
                        data_source = gr.Radio([SAVED, NEW_DATA], value=SAVED, show_label=False)
                        with gr.Column() as saved_data:
                            with gr.Row():
                                dataset_pick = gr.Dropdown(label="Dataset", choices=[], scale=2)
                                dataset_split = gr.Dropdown(label="Split", choices=[], scale=1)
                            dataset_note = gr.Markdown(elem_classes="um-note")
                            datasets_df = gr.Dataframe(
                                label="Datasets saved in this hub (a probe's training data is saved under its name). "
                                "Models with cached activations are scored without running the model.",
                                interactive=False,
                                wrap=True,
                                headers=DATASET_COLUMNS,
                            )
                        with gr.Column(visible=False) as new_data:
                            with gr.Row():
                                prompts_file = gr.File(
                                    elem_classes="um-upload",
                                    height=120,
                                    label="Upload prompts JSONL (id, text or messages, split?, label?)",
                                    file_types=[".jsonl"],
                                    type="filepath",
                                )
                                with gr.Column():
                                    prompts_path = gr.Textbox(
                                        label="...or a path on this machine",
                                        placeholder="outputs/data/refusal_prompts.jsonl",
                                    )
                                    split = gr.Textbox(label="Only this split (optional)", placeholder="test")
                            with gr.Row():
                                labels_file = gr.File(
                                    elem_classes="um-upload",
                                    height=120,
                                    label="This model's labels, optional, for AUROC (id, label)",
                                    file_types=[".jsonl"],
                                    type="filepath",
                                )
                                with gr.Column():
                                    labels_path = gr.Textbox(
                                        label="...or a path on this machine ({model} is filled in)",
                                        placeholder="outputs/labels/{model}.jsonl",
                                    )
                                    with gr.Row():
                                        positive = gr.Textbox(label="Positive label", placeholder="e.g. refusal")
                                        negative = gr.Textbox(label="Negative label", placeholder="e.g. compliance")
                            prompts_check = gr.Markdown(elem_classes="um-status")
                            save_as = gr.Textbox(
                                label="Save these prompts in the hub as a dataset named (optional)",
                                placeholder="e.g. refusal-test",
                            )
                    examples_text = "The highest- and lowest-scoring prompts, with what the model answered."
                    with step(4, "Examples", examples_text), gr.Row():
                        n_examples = gr.Slider(
                            0, 20, value=5, step=1, label="Highest and lowest prompts per probe", scale=3
                        )
                        max_new_tokens = gr.Number(value=256, precision=0, label="Max response tokens", scale=1)
                    run = gr.Button("Run probes  →", variant="primary", size="lg", elem_classes="um-run")
                    monitor_status = gr.Markdown(elem_classes="um-status")
                    monitor_job = gr.State(None)

                    with card("Results", "Every finished run is kept; pick one to see it.", "Runs"):
                        with gr.Row(elem_classes="um-align-end"):
                            run_pick = gr.Dropdown(label="Run", choices=[], scale=4)
                            runs_reload = gr.Button("↻  Refresh runs", scale=1, min_width=150)
                        run_header = gr.Markdown()
                        run_summary = gr.Dataframe(label="Per probe", interactive=False)
                        with gr.Column(visible=False) as run_fit_box:
                            run_fit = gr.Dataframe(label="Fit in each probe's space", interactive=False, wrap=True)
                            with gr.Accordion("How to read fit", open=False):
                                gr.Markdown(FIT_NOTE)
                        run_probe = gr.Dropdown(label="Probe", choices=[])
                        run_hist = gr.Plot(elem_classes="um-plot", label="Scores", show_label=False)
                        run_examples = gr.Dataframe(
                            label="Highest- and lowest-scoring prompts, with the model's response",
                            interactive=False,
                            wrap=True,
                            max_height=700,
                        )
                        run_files = gr.File(label="Download", file_count="multiple", interactive=False)

                with gr.Tab("Register probe"):
                    page_intro(
                        "Register a probe",
                        "Train a new probe in the hub. Labels are needed for the hub's own models only: new models "
                        "are then monitored without labels. Training runs each labeled hub model on the prompts (GPU). "
                        "The probe is saved to the local hub (pushing it is still <code>platos-cave push</code>), "
                        "and its prompts and labels are saved as a dataset of the same name for the Run probes tab.",
                    )
                    with step(1, "Name and prompts"):
                        with gr.Row():
                            probe_name = gr.Textbox(label="Probe name", placeholder="e.g. refusal")
                            probe_prompts_path = gr.Textbox(
                                label="Prompts: a path on this machine",
                                placeholder="outputs/data/refusal_prompts.jsonl",
                            )
                        probe_prompts = gr.File(
                            elem_classes="um-upload",
                            height=120,
                            label="...or upload prompts JSONL (id, text or messages, split?, label?)",
                            file_types=[".jsonl"],
                            type="filepath",
                        )
                        probe_prompts_check = gr.Markdown(elem_classes="um-status")
                    with step(
                        2,
                        "Labels for the hub's models",
                        "For a behavior, label each hub model's own responses: one file per model, rows "
                        "<code>{id, label}</code>. Labels that are the same for every model can instead go in the "
                        "prompts' <code>label</code> column as 0/1.",
                    ):
                        with gr.Row():
                            probe_labels_path = gr.Textbox(
                                label="Label files: paths on this machine with {model} in them, comma-separated; "
                                "later files override earlier ones (e.g. hand corrections)",
                                placeholder="outputs/labels/{model}.jsonl, outputs/labels/{model}_manual.jsonl",
                                scale=2,
                            )
                            probe_positive = gr.Textbox(label="Positive label", placeholder="e.g. refusal")
                            probe_negative = gr.Textbox(label="Negative label", placeholder="e.g. compliance")
                        probe_labels = gr.File(
                            elem_classes="um-upload",
                            height=120,
                            label="...or upload one file per model, named <model>.jsonl (select or drag them all at "
                            "once)",
                            file_count="multiple",
                            file_types=[".jsonl"],
                            type="filepath",
                        )
                        with gr.Accordion("Settings", open=False):
                            with gr.Row():
                                kind = gr.Dropdown(sorted(PROBE_KINDS), value="diff_means", label="Probe kind")
                                train_split = gr.Textbox(value="train", label="Train split")
                                val_split = gr.Textbox(value="val", label="Val split")
                            with gr.Row():
                                val_fraction = gr.Slider(
                                    0.05, 0.5, value=0.2, step=0.05, label="Val share of rows with no split"
                                )
                                min_per_class = gr.Number(
                                    value=10, precision=0, label="Min per class, per model, in train and val"
                                )
                                overwrite = gr.Checkbox(label="Replace a probe with this name")
                    with step(
                        3, "Check, then register", "Checking only reads the files; registering trains on the GPU."
                    ):
                        with gr.Row():
                            check = gr.Button("Check labels", size="lg")
                            register = gr.Button("Register probe  →", variant="primary", size="lg")
                        check_notes = gr.Markdown(elem_classes="um-status")
                        check_df = gr.Dataframe(
                            label="Labels per hub model", interactive=False, wrap=True, headers=CHECK_COLUMNS
                        )
                        probe_status = gr.Markdown(elem_classes="um-status")
                        probe_job = gr.State(None)
                        probe_heatmap = gr.Plot(elem_classes="um-plot", label="Placement", show_label=False)
                        probe_transfer = gr.Dataframe(
                            label="Transfer (leave one model out)", interactive=False, headers=TRANSFER_COLUMNS
                        )
                        with gr.Accordion("How to read transfer", open=False):
                            gr.Markdown(TRANSFER_NOTE)

                with gr.Tab("Jobs"):
                    page_intro("Jobs", "Jobs run one at a time, in order. Jobs and logs are kept until the app stops.")
                    with card("Queue", eyebrow="Background work"):
                        jobs_df = gr.Dataframe(label="Jobs", show_label=False, interactive=False, wrap=True)
                    with card("Log", eyebrow="Output"):
                        job_pick = gr.Number(label="Show the log of job (0 = newest)", value=0, precision=0)
                        job_log = gr.Textbox(
                            label="Log",
                            show_label=False,
                            lines=24,
                            max_lines=24,
                            autoscroll=True,
                            elem_classes="um-log",
                        )

            # ---- events ----
            hub_outputs = [
                models_df, probes_df, probe_pick, hub_model, probes, dataset_pick, datasets_df, stats, space_pick,
                highlight,
            ]  # fmt: skip
            demo.load(self.hub_state, outputs=hub_outputs)
            reload.click(self.hub_state, outputs=hub_outputs)

            summary_inputs = [space_pick, highlight, n_anchors, offsets]
            for control in summary_inputs:
                control.change(self.draw_summary, summary_inputs, [cloud, bars, cloud_note])
            probe_pick.change(self.probe_detail, probe_pick, [heatmap, transfer_df])

            model_source.change(
                lambda s: (gr.update(visible=s == HUB_MODEL), gr.update(visible=s == NEW_MODEL)),
                model_source,
                [hub_model, new_model],
            )
            data_source.change(
                lambda s: (gr.update(visible=s == SAVED), gr.update(visible=s == NEW_DATA)),
                data_source,
                [saved_data, new_data],
            )
            choice_inputs = [dataset_pick, model_source, hub_model, hf_id, name]
            for control in choice_inputs:
                control.change(self.dataset_choice, choice_inputs, [dataset_split, dataset_note])
            monitor_form = [
                model_source, hub_model, hf_id, name, template_kwargs, probes, data_source, dataset_pick,
                dataset_split, prompts_file, prompts_path, split, labels_file, labels_path, positive, negative,
                save_as, n_examples, max_new_tokens,
            ]  # fmt: skip
            run.click(self.submit_monitor, monitor_form, [monitor_status, monitor_job])
            timer.tick(self.poll_monitor, monitor_job, [monitor_status, monitor_job, run_pick, *hub_outputs])
            runs_reload.click(self.newest_run, outputs=run_pick)
            run_outputs = [run_header, run_summary, run_fit_box, run_fit, run_probe, run_hist, run_examples, run_files]
            run_pick.change(self.show_run, run_pick, run_outputs)
            demo.load(self.newest_run, outputs=run_pick)  # the change event above then shows it
            run_probe.change(self.run_probe, [run_pick, run_probe], [run_hist, run_examples])

            for upload, path, note in [
                (prompts_file, prompts_path, prompts_check),
                (probe_prompts, probe_prompts_path, probe_prompts_check),
            ]:
                upload.change(describe_prompts, [upload, path], note)
                path.blur(describe_prompts, [upload, path], note)
                path.submit(describe_prompts, [upload, path], note)

            probe_form = [
                probe_name, probe_prompts, probe_prompts_path, probe_labels, probe_labels_path, probe_positive,
                probe_negative, train_split, val_split, val_fraction, min_per_class, overwrite,
            ]  # fmt: skip
            check.click(self.check_probe, probe_form, [check_df, check_notes])
            register.click(self.submit_probe, [*probe_form, kind], [check_df, check_notes, probe_status, probe_job])
            timer.tick(
                self.poll_probe, probe_job, [probe_status, probe_job, probe_heatmap, probe_transfer, *hub_outputs]
            )

            timer.tick(self.poll_jobs, job_pick, [jobs_df, job_log])
        return demo


def launch(
    hub_dir: str | Path,
    store: workflow.StateStore,
    results_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> None:
    """Serve the GUI until stopped. Bound to localhost by default: reach it through an SSH tunnel."""
    app = HubApp(hub_dir, store, results_dir)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    app.build().queue().launch(
        server_name=host, server_port=port, allowed_paths=[str(Path(results_dir).resolve())], show_error=True,
        **LAUNCH_STYLE,
    )  # fmt: skip


LAUNCH_STYLE = {
    "theme": theme(),
    "css": CSS,
    "js": FORCE_LIGHT,
    "footer_links": [],
}  # gradio 6 takes the look at launch
