import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from platos_cave.hub.prompts import PromptSet
from platos_cave.io import read_jsonl, write_jsonl


class DatasetLibrary:
    def __init__(self, hub_dir: str | Path):
        """Prompt sets kept in a hub for reuse, as `datasets/<name>/`: prompts.jsonl (id, messages, split, and a
        `label` when it is the same for every model), labels/<model>.jsonl (0/1 labels that differ by model) and
        meta.json (where it came from). A probe's training data is saved here under the probe's name."""
        self.root = Path(hub_dir) / "datasets"

    def prompts_path(self, name: str) -> Path:
        """The prompts file of one saved dataset."""
        return self.root / name / "prompts.jsonl"

    def labels_path(self, name: str, model: str) -> Path | None:
        """One model's labels in a saved dataset, if it has any."""
        path = self.root / name / "labels" / f"{model}.jsonl"
        return path if path.exists() else None

    def save(
        self,
        name: str,
        prompts: PromptSet,
        splits: dict[str, str | None],
        labels: dict[str, dict[str, int]],
        meta: dict[str, Any],
    ) -> Path:
        """Write the prompts in `splits` (id -> split or None, in the file's order) and each model's labels for them,
        replacing any dataset of the same name. Returns the prompts file."""
        folder = self.root / name
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        for old in (folder / "labels").glob("*.jsonl"):
            old.unlink()
        rows = []
        for i in (i for i in prompts.ids if i in splits):
            row = {"id": i, "messages": prompts.messages[i], **({"split": splits[i]} if splits[i] else {})}
            if i in prompts.labels:
                row["label"] = prompts.labels[i]
            rows.append(row)
        write_jsonl(folder / "prompts.jsonl", rows)
        for model, model_labels in labels.items():
            write_jsonl(folder / "labels" / f"{model}.jsonl", [{"id": i, "label": y} for i, y in model_labels.items()])
        (folder / "meta.json").write_text(json.dumps({**meta, "saved": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
        return folder / "prompts.jsonl"

    def names(self) -> list[str]:
        """Saved datasets, by name."""
        return sorted(p.parent.name for p in self.root.glob("*/prompts.jsonl"))

    def describe(self, name: str) -> dict[str, Any]:
        """One dataset's size, splits, which models it has labels for, and where it came from."""
        folder = self.root / name
        rows = read_jsonl(folder / "prompts.jsonl")
        meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").exists() else {}
        splits = Counter(row.get("split", "(none)") for row in rows)
        return {
            "name": name,
            "source": meta.get("source", ""),
            "saved": meta.get("saved", ""),
            "prompts": len(rows),
            "splits": dict(sorted(splits.items())),
            "label_models": sorted(p.stem for p in (folder / "labels").glob("*.jsonl")),
            "prompt_labels": sum(1 for row in rows if "label" in row),  # labels that hold for every model
            "train_split": meta.get("train_split"),  # set for a probe's training data
            "val_split": meta.get("val_split"),
        }
