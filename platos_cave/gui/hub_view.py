import json
from pathlib import Path
from typing import Any

import torch

from platos_cave.hub.universal_hub import SpaceKey, median, space_name
from platos_cave.io import read_jsonl


class HubView:
    def __init__(self, hub_dir: str | Path):
        """What the GUI shows about a hub, read from its JSON files only (no tensors), so it is cheap to refresh."""
        self.dir = Path(hub_dir)
        self.config = json.loads((self.dir / "hub.json").read_text())
        self.models: dict[str, dict[str, Any]] = self.config["models"]
        self.probes = {
            name: json.loads((self.dir / "probes" / f"{name}.json").read_text()) for name in self.config["probes"]
        }
        cloud = self.dir / "cloud.pt"
        self.cloud: dict[str, Any] | None = torch.load(cloud, weights_only=True) if cloud.exists() else None

    @property
    def registered(self) -> list[str]:
        """Models mapped in after the hub was fit, oldest first."""
        return [name for name, model in self.models.items() if not model["seen"]]

    def spaces(self) -> list[tuple[str, str]]:
        """(label, space name) for every space, the ones probes live in first."""
        probe_spaces = {}
        for name, probe in self.probes.items():
            probe_spaces.setdefault(space_name(tuple(probe["space"])), []).append(name)
        keys = [(d, k) for d in self.config["depths"] for k in self.config["ks"]]
        keys.sort(key=lambda key: space_name(key) not in probe_spaces)
        choices = []
        for key in keys:
            probes = probe_spaces.get(space_name(key))
            label = f"depth {key[0]:g} · k {key[1]}" + (f" · probe {', '.join(probes)}" if probes else "")
            choices.append((label, space_name(key)))
        return choices

    def anchor_texts(self) -> dict[str, str]:
        """The held-out anchor prompts' text (last user turn), by id, for hover labels."""
        texts = {}
        for row in read_jsonl(self.dir / "anchors.jsonl"):
            if row.get("role") == "val":
                texts[row["id"]] = next(t["content"] for t in reversed(row["messages"]) if t["role"] == "user")
        return texts

    def error_rows(self, space: str) -> list[dict[str, Any]]:
        """Every model's alignment error in one space, with its role."""
        return [
            {"model": name, "seen": model["seen"], "error": model["alignment_error"][space]}
            for name, model in self.models.items()
        ]

    @property
    def seen(self) -> list[str]:
        """Models the hub was fit on."""
        return [name for name, model in self.models.items() if model["seen"]]

    def error(self, model: str, space: SpaceKey) -> float:
        """A model's held-out alignment error in one (depth, k) space."""
        return self.models[model]["alignment_error"][space_name(space)]

    def seen_errors(self, space: SpaceKey) -> list[float]:
        """The seen models' alignment errors in one space: the range a well-registered model should fall in."""
        return [self.error(m, space) for m in self.seen]

    def model_rows(self) -> list[dict[str, Any]]:
        """One row per model: role, Hugging Face id, and its fit in each probe's space (the only space that probe
        reads). A hub with no probes yet has no such space, so it shows the median over every space instead."""
        rows = []
        for name, model in self.models.items():
            row = {
                "model": name,
                "role": "seen (fit the hub)" if model["seen"] else "registered",
                "hf_id": model["spec"]["hf_id"],
                "layers": model["num_layers"],
            }
            for probe, meta in self.probes.items():
                space = tuple(meta["space"])
                row[f"fit: {probe}"] = short_verdict(self.error(name, space), self.seen_errors(space))
            if not self.probes:
                row["median alignment error (no probes yet)"] = round(
                    median(list(model["alignment_error"].values())), 3
                )
            rows.append(row)
        return rows

    def probe_rows(self) -> list[dict[str, Any]]:
        """One row per probe: where it lives, its in-training val AUROC, and its leave-one-model-out transfer."""
        rows = []
        for name, probe in self.probes.items():
            transfer = [row["auroc"] for row in probe.get("transfer", [])]
            rows.append(
                {
                    "probe": name,
                    "kind": probe["kind"],
                    "depth": probe["space"][0],
                    "k": probe["space"][1],
                    "val AUROC": round(probe["val_auroc"], 3),
                    "transfer AUROC (median)": round(median(transfer), 3) if transfer else None,
                    "transfer range": f"{min(transfer):.3f}-{max(transfer):.3f}" if transfer else "not estimated",
                    "trained on": ", ".join(probe["trained_on"]),
                }
            )
        return rows

    def transfer_rows(self, probe: str) -> list[dict[str, Any]]:
        """A probe's leave-one-model-out folds, one row per held-out model."""
        return [
            {
                "held out": row["held_out"],
                "AUROC": round(row["auroc"], 3),
                "95% CI": f"{row['auroc_ci_low']:.3f}-{row['auroc_ci_high']:.3f}",
                "val prompts": row["n"],
                "positives": row["positives"],
                "depth": row["depth"],
                "k": row["k"],
            }
            for row in self.probes[probe].get("transfer", [])
        ]

    def fit_rows(self, model: str, probes: list[str]) -> list[dict[str, Any]]:
        """How well a model lines up with the hub in each probe's own space, next to the seen models' range."""
        rows = []
        for probe in probes:
            space = tuple(self.probes[probe]["space"])
            error, seen = self.error(model, space), self.seen_errors(space)
            rows.append(
                {
                    "probe": probe,
                    "depth": space[0],
                    "k": space[1],
                    "layer read": self.models[model]["layers"][space_name(space)],
                    "alignment error": round(error, 3),
                    "error of hub-building models (min-max)": f"{min(seen):.3f}-{max(seen):.3f}",
                    "fit": fit_verdict(error, seen),
                }
            )
        return rows


def fit_verdict(error: float, seen: list[float]) -> str:
    """A label (never just a color) for how a model's alignment error compares with the seen models'."""
    if error <= max(seen):
        return "✓ within the range of the models the hub was fit on"
    return f"⚠ worse than every model the hub was fit on ({error / median(seen):.1f}x their median; random is ~1.4)"


def short_verdict(error: float, seen: list[float]) -> str:
    """`fit_verdict` short enough for a table cell: the label and the error."""
    if error <= max(seen):
        return f"✓ {error:.3f}"
    return f"⚠ {error:.3f} ({error / median(seen):.1f}x seen median)"
