import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from platos_cave.io import read_jsonl
from platos_cave.models.model_wrapper import Messages


@dataclass
class PromptSet:
    name: str
    ids: list[str]
    messages: dict[str, Messages]
    splits: dict[str, str]  # id -> split name, for rows that have one
    labels: dict[str, int]  # id -> 0/1, for labels written in the prompts file (the same for every model)

    @classmethod
    def load(cls, path: str | Path) -> "PromptSet":
        """Read a JSONL file with one prompt per row: `id`, then `messages` (a chat) or `text` (one user turn), and
        optionally `split` and a model-independent `label`."""
        ids, messages, splits, labels = [], {}, {}, {}
        for n, row in enumerate(read_jsonl(path), 1):
            if "id" not in row or ("messages" not in row and "text" not in row):
                raise ValueError(
                    f"row {n} of {Path(path).name} needs an `id` and either `text` or `messages`; it has "
                    f"{', '.join(f'`{k}`' for k in row) or 'no fields'}"
                )
            id_ = str(row["id"])
            ids.append(id_)
            messages[id_] = row["messages"] if "messages" in row else [{"role": "user", "content": row["text"]}]
            if "split" in row:
                splits[id_] = row["split"]
            if "label" in row and (label := parse_label(row["label"])) is not None:
                labels[id_] = label
        return cls(Path(path).stem, ids, messages, splits, labels)

    def split_ids(self, split: str | None) -> list[str]:
        """Ids in one split, in file order (every id when `split` is None). A ValueError naming the file's splits
        when there are none, since running a model on no prompts fails deep inside it."""
        ids = [i for i in self.ids if split is None or self.splits.get(i) == split]
        if not ids:
            counts = Counter(self.splits.get(i, "(no split)") for i in self.ids)
            found = ", ".join(f"{name!r} ({n})" for name, n in sorted(counts.items())) or "none: the file is empty"
            raise ValueError(f"no prompts in split {split!r} of {self.name}; its splits are {found}")
        return ids

    def train_val(self, train: str, val: str, val_fraction: float, seed: int = 0) -> tuple[list[str], list[str]]:
        """Train and val ids from the `split` column; rows without a split are divided at random by `val_fraction`."""
        unassigned = [i for i in self.ids if i not in self.splits]
        rng = random.Random(seed)
        drawn = set(rng.sample(unassigned, round(len(unassigned) * val_fraction)))
        train_ids = [i for i in self.ids if self.splits.get(i) == train or (i in unassigned and i not in drawn)]
        val_ids = [i for i in self.ids if self.splits.get(i) == val or i in drawn]
        return train_ids, val_ids

    def fingerprint(self, ids: list[str]) -> str:
        """Hash of these prompts' text, so a cache built from an older version of the file is not reused."""
        return hashlib.sha1(json.dumps([self.messages[i] for i in ids]).encode()).hexdigest()


def parse_label(value: Any, positive: str | None = None, negative: str | None = None) -> int | None:
    """A label as 0/1: booleans and 0/1 pass through; strings map through `positive` / `negative`, and any other
    string (e.g. "uncertain") is dropped as None."""
    if isinstance(value, bool) or value in (0, 1):
        return int(value)
    if isinstance(value, str) and positive is not None and negative is not None:
        return 1 if value == positive else 0 if value == negative else None
    if isinstance(value, str) and value in ("0", "1"):
        return int(value)
    return None


def load_model_labels(
    templates: list[str], model: str, positive: str | None = None, negative: str | None = None
) -> dict[str, int]:
    """One model's labels from JSONL files with `id` and `label` rows. Each template names a file with `{model}`;
    missing files are skipped and later files override earlier ones (e.g. hand corrections)."""
    labels: dict[str, int] = {}
    for template in templates:
        path = Path(template.format(model=model))
        if not path.exists():
            continue
        for row in read_jsonl(path):
            label = parse_label(row["label"], positive, negative)
            if label is None:
                labels.pop(str(row["id"]), None)
            else:
                labels[str(row["id"])] = label
    return labels
