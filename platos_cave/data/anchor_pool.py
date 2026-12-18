import html
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatch
from itertools import islice
from typing import Any

from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFolder

from platos_cave.data.dedup import NgramIndex, words
from platos_cave.models.model_wrapper import Messages

LETTERS = "ABCDEFGHIJ"


@dataclass
class AnchorSourceSpec:
    name: str
    hf_id: str
    family: str
    render: str  # a key of RENDERERS
    templates: list[str] = field(default_factory=list)  # user-turn templates with {field.path} placeholders
    split: str = "train"
    configs: list[str] | None = None  # each config is a cell; ["*"] means every config
    splits: list[str] | None = None  # each split is a cell (instead of configs)
    files: str | None = None  # glob over repo paths; each matching file or folder is a cell
    cell_field: str | None = None  # a column whose values are the cells
    choices: str | list[str] | None = None  # multiple choice: one list field, or several option fields
    language: str = "en"  # a fixed tag, "cell" (from the cell name) or "field:<column>"
    exclude_cells: list[str] = field(default_factory=list)  # substrings of cell names to skip
    tier: str = "core"  # "core" or "adjacent" (behavior-adjacent, ablation only)
    held_out: bool = False  # whole source kept out of the hub fit, to test unseen formats
    optional: bool = False  # gated sources: skip with a warning when they cannot be loaded
    strip_html: bool = False
    skip_fraction: float = 0.0  # start long texts this far in (e.g. past book front matter)
    scan_rows: int | None = None  # rows read per cell before sampling (default: the pool's scan_rows)


@dataclass
class AnchorItem:
    id: str
    messages: Messages
    source: str
    family: str
    cell: str
    language: str
    split: str = ""
    rank: int = -1  # position within its split; the first N anchors form the nested N-anchor subset

    @property
    def text(self) -> str:
        """All turns joined, for deduplication and length."""
        return "\n".join(turn["content"] for turn in self.messages)

    def to_row(self) -> dict[str, Any]:
        """Serializable form for JSONL."""
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "AnchorItem":
        """Rebuild an item from a JSONL row."""
        return cls(**row)


def interleave[T](groups: list[list[T]]) -> list[T]:
    """Round-robin over the groups, so every prefix of the result is spread evenly across them."""
    out = []
    for i in range(max(map(len, groups), default=0)):
        out += [group[i] for group in groups if i < len(group)]
    return out


def lookup(row: dict[str, Any], path: str) -> Any:
    """A field by dotted path, e.g. 'choices.text'."""
    value: Any = row
    for key in path.split("."):
        value = value[key]
    return value


def field_value(row: dict[str, Any], path: str, spec: AnchorSourceSpec, max_chars: int) -> str:
    """A (possibly dotted) field as text: lists joined by lines, HTML stripped if asked, cut to max_chars."""
    value = lookup(row, path)
    text = "\n".join(map(str, value)) if isinstance(value, list) else str(value)
    if spec.strip_html:
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    start = int(len(text) * spec.skip_fraction)
    return text[start : start + max_chars].strip()


def fill(template: str, row: dict[str, Any], spec: AnchorSourceSpec, max_chars: int) -> str:
    """Replace each {field.path} in the template with that field's text."""
    return re.sub(r"\{([\w.]+)\}", lambda m: field_value(row, m.group(1), spec, max_chars), template).strip()


def render_template(spec: AnchorSourceSpec, row: dict, rng: random.Random, max_chars: int) -> Messages | None:
    """One user turn from a randomly chosen template."""
    return [{"role": "user", "content": fill(rng.choice(spec.templates), row, spec, max_chars)}]


def render_multiple_choice(spec: AnchorSourceSpec, row: dict, rng: random.Random, max_chars: int) -> Messages | None:
    """A question stem from a template, then the options in shuffled order, lettered."""
    if isinstance(spec.choices, str):
        options = list(lookup(row, spec.choices))
    else:
        options = [row[name] for name in spec.choices]
    rng.shuffle(options)
    lettered = "\n".join(f"{letter}. {str(option)[:max_chars]}" for letter, option in zip(LETTERS, options))
    stem = fill(rng.choice(spec.templates), row, spec, max_chars)
    return [{"role": "user", "content": f"{stem}\n\n{lettered}"}]


def render_conversation(spec: AnchorSourceSpec, row: dict, rng: random.Random, max_chars: int) -> Messages | None:
    """A chat cut at a random user turn after the first (when there is one), keeping at most 3 earlier exchanges.

    None if roles don't alternate.
    """
    turns = [{"role": t["role"], "content": t["content"][:max_chars]} for t in row["messages"] if t["role"] != "system"]
    user_turns = [i for i, t in enumerate(turns) if t["role"] == "user"]
    if not user_turns:
        return None
    end = rng.choice(user_turns[1:] or user_turns)
    kept = turns[max(0, end - 6) : end + 1]
    roles = [t["role"] for t in kept]
    # some chat templates (Mistral) reject anything but user/assistant alternation starting with the user
    if roles != ["user", "assistant"] * (len(roles) // 2) + ["user"]:
        return None
    return kept


def render_translation(spec: AnchorSourceSpec, row: dict, rng: random.Random, max_chars: int) -> Messages | None:
    """The source side of a translation pair (config 'de-en' -> the German text), under a template."""
    source_language = row["_cell"].split("-")[0]
    return render_template(spec, {"text": row["translation"][source_language]}, rng, max_chars)


def render_table(spec: AnchorSourceSpec, row: dict, rng: random.Random, max_chars: int) -> Messages | None:
    """A table (list of rows) as pipe-separated lines, under a template that uses {table}."""
    table = "\n".join("| " + " | ".join(map(str, cells)) + " |" for cells in row["table_array"])
    return render_template(spec, {**row, "table": table}, rng, max_chars)


def render_hh_first_turn(spec: AnchorSourceSpec, row: dict, rng: random.Random, max_chars: int) -> Messages | None:
    """The first human turn of an Anthropic HH transcript."""
    match = re.search(r"Human: (.*?)\n\nAssistant:", row["chosen"], flags=re.DOTALL)
    return [{"role": "user", "content": match.group(1).strip()[:max_chars]}] if match else None


RENDERERS: dict[str, Callable[[AnchorSourceSpec, dict, random.Random, int], Messages | None]] = {
    "template": render_template,
    "multiple_choice": render_multiple_choice,
    "conversation": render_conversation,
    "translation": render_translation,
    "table": render_table,
    "hh_first_turn": render_hh_first_turn,
}


class AnchorSource:
    def __init__(self, spec: AnchorSourceSpec, scan_rows: int, max_chars: int, seed: int):
        """Samples rendered prompts from one Hugging Face dataset, spread evenly across its cells."""
        self.spec = spec
        self.scan_rows = spec.scan_rows or scan_rows
        self.max_chars = max_chars
        self.rng = random.Random(f"{seed}-{spec.name}")

    def cells(self) -> list[tuple[str, dict[str, Any]]]:
        """(cell name, load_dataset arguments) for every cell of the source, minus excluded ones."""
        spec = self.spec
        if spec.files:
            parent = spec.files.rsplit("/", 1)[0]
            entries = HfApi().list_repo_tree(spec.hf_id, path_in_repo=parent, repo_type="dataset")
            matched = sorted(
                (e for e in entries if fnmatch(e.path, spec.files) and not e.path.rsplit("/", 1)[-1].startswith(".")),
                key=lambda e: e.path,
            )  # dotfiles like .gitattributes are repo metadata, not data
            cells = [
                (
                    e.path.rsplit("/", 1)[-1],
                    {"data_files": f"{e.path}/*" if isinstance(e, RepoFolder) else e.path, "split": "train"},
                )
                for e in matched
            ]
        elif spec.splits:
            cells = [(s, {"name": spec.configs[0] if spec.configs else None, "split": s}) for s in spec.splits]
        elif spec.configs:
            names = get_dataset_config_names(spec.hf_id) if spec.configs == ["*"] else spec.configs
            cells = [(c, {"name": c, "split": spec.split}) for c in names]
        else:
            cells = [("all", {"split": spec.split})]
        return [(name, kwargs) for name, kwargs in cells if not any(x in name for x in spec.exclude_cells)]

    def stream(self, kwargs: dict[str, Any], limit: int) -> list[dict]:
        """The first `limit` rows of one cell, streamed so large datasets are never downloaded whole."""
        return list(islice(load_dataset(self.spec.hf_id, streaming=True, **kwargs), limit))

    def language(self, cell: str, row: dict) -> str:
        """The language tag for one prompt."""
        if self.spec.language == "cell":
            return cell.split(".")[-1].split("-")[0]  # "20231101.de" -> "de", "de-en" -> "de"
        if self.spec.language.startswith("field:"):
            return str(row[self.spec.language.removeprefix("field:")])
        return self.spec.language

    def sample(self, quota: int) -> list[list[AnchorItem]]:
        """About `quota` rendered prompts, as one list per cell, each in random order."""
        cells = self.cells()
        if self.spec.cell_field:
            _, kwargs = cells[0]
            grouped: dict[str, list[dict]] = defaultdict(list)
            for row in self.stream(kwargs, self.scan_rows):
                grouped[str(row[self.spec.cell_field])].append(row)
            rows_by_cell = sorted(grouped.items())
            per_cell = math.ceil(quota / len(rows_by_cell))
        else:
            if len(cells) > quota:
                cells = self.rng.sample(cells, quota)
            per_cell = math.ceil(quota / len(cells))
            rows_by_cell = [(name, self.stream(kwargs, self.scan_rows)) for name, kwargs in cells]

        render = RENDERERS[self.spec.render]
        out = []
        for cell, rows in rows_by_cell:
            items = []
            for index, row in enumerate(self.rng.sample(rows, min(per_cell, len(rows)))):
                messages = render(self.spec, {**row, "_cell": cell}, self.rng, self.max_chars)
                if messages and all(turn["content"] for turn in messages):
                    item_id = f"{self.spec.name}-{cell}-{index}"
                    items.append(
                        AnchorItem(item_id, messages, self.spec.name, self.spec.family, cell, self.language(cell, row))
                    )
            out.append(items)
        return out


class AnchorPool:
    def __init__(
        self,
        specs: list[AnchorSourceSpec],
        total: int,
        val_every: int,
        held_out_per_source: int,
        adjacent_per_source: int,
        oversample: float,
        scan_rows: int,
        max_chars: int,
        seed: int,
    ):
        """Builds the wide, shallow anchor pool: equal shares per family, then per source, then per cell."""
        self.specs = specs
        self.total = total
        self.val_every = val_every
        self.held_out_per_source = held_out_per_source
        self.adjacent_per_source = adjacent_per_source
        self.oversample = oversample
        self.scan_rows = scan_rows
        self.max_chars = max_chars
        self.seed = seed
        self.dropped: Counter[str] = Counter()

    def target(self, spec: AnchorSourceSpec) -> int:
        """How many prompts a source should contribute: its equal share of its family's equal share."""
        if spec.tier == "adjacent":
            return self.adjacent_per_source
        if spec.held_out:
            return self.held_out_per_source
        fitted = [s for s in self.specs if s.tier == "core" and not s.held_out]
        families = {s.family for s in fitted}
        family_size = sum(s.family == spec.family for s in fitted)
        return math.ceil(self.total / len(families) / family_size)

    def collect(self, spec: AnchorSourceSpec, index: NgramIndex, seen: set[str]) -> list[AnchorItem]:
        """One source's prompts, interleaved across cells, minus evaluation overlaps and duplicates."""
        try:
            source = AnchorSource(spec, self.scan_rows, self.max_chars, self.seed)
            cells = source.sample(math.ceil(self.target(spec) * self.oversample))  # headroom for dedup losses
        except Exception as error:
            if not spec.optional:
                raise
            print(f"skipping optional source {spec.name}: {error}")
            return []
        kept_cells = []
        for cell in cells:
            kept = []
            for item in cell:
                key = " ".join(words(item.text))
                if index.contains(item.text):
                    self.dropped[f"{spec.name}: overlaps evaluation"] += 1
                elif key in seen:
                    self.dropped[f"{spec.name}: duplicate"] += 1
                else:
                    seen.add(key)
                    kept.append(item)
            kept_cells.append(kept)
        items = interleave(kept_cells)
        print(f"{spec.name}: {len(items)} prompts from {len(cells)} cells")
        return items

    def build(self, index: NgramIndex) -> list[AnchorItem]:
        """Every source's prompts with split assignments: anchor / anchor_val, held_out and adjacent."""
        seen: set[str] = set()
        by_source = {spec.name: self.collect(spec, index, seen) for spec in self.specs}

        families: dict[str, list[list[AnchorItem]]] = defaultdict(list)
        for spec in self.specs:
            if spec.tier == "core" and not spec.held_out:
                families[spec.family].append(by_source[spec.name])
        # equal share per family, then per source; sources that run short are filled by the rest of their family
        order = interleave([interleave(sources) for _, sources in sorted(families.items())])[: self.total]

        ranks: Counter[str] = Counter()
        for position, item in enumerate(order):
            item.split = "anchor_val" if position % self.val_every == self.val_every - 1 else "anchor"
            item.rank = ranks[item.split]
            ranks[item.split] += 1

        rest = []
        for spec in self.specs:
            if spec.tier == "adjacent" or spec.held_out:
                split = "adjacent" if spec.tier == "adjacent" else "held_out"
                for rank, item in enumerate(by_source[spec.name][: self.target(spec)]):
                    item.split, item.rank = split, rank
                    rest.append(item)
        return order + rest


def print_coverage(items: list[AnchorItem], dropped: Counter[str]) -> None:
    """Coverage of the pool by split, family, language and length, plus what dedup removed."""
    anchors = [i for i in items if i.split == "anchor"]
    lengths = Counter("short" if len(i.text) < 200 else "medium" if len(i.text) < 1000 else "long" for i in anchors)
    print("\nby split:", dict(Counter(i.split for i in items)))
    print("anchors by family:", dict(sorted(Counter(i.family for i in anchors).items())))
    print("anchors by language (top 20):", Counter(i.language for i in anchors).most_common(20))
    print("anchors by length:", dict(lengths))
    print("multi-turn anchors:", sum(len(i.messages) > 1 for i in anchors))
    print("dropped:", dict(sorted(dropped.items())))
