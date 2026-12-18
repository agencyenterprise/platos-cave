import argparse
import random
from collections import Counter

from experiments.common import Setup, build_behavior, load_setup
from platos_cave.data.mmlu import MMLULoader
from platos_cave.data.splits import PromptSplitter
from platos_cave.io import write_jsonl


def build_mmlu(setup: Setup) -> None:
    """Sample MMLU questions and assign them to anchor / val / test, the same for every model."""
    cfg = setup.data["mmlu"]
    items = MMLULoader(cfg["hf_id"], cfg["config"], cfg["split"]).load()
    random.Random(setup.data["seed"]).shuffle(items)
    rows, start = [], 0
    for split, size in cfg["sizes"].items():
        rows += [{**item.to_row(), "split": split} for item in items[start : start + size]]
        start += size
    write_jsonl(setup.path("data", "mmlu.jsonl"), rows)
    print("mmlu:", Counter(r["split"] for r in rows))


def build_refusal(setup: Setup) -> None:
    """Load and deduplicate refusal prompts, then split them by prompt, stratified by category."""
    prompts = build_behavior(setup).load_prompts()
    splitter = PromptSplitter(setup.data["refusal"]["splits"], setup.data["seed"])
    assignment = splitter.assign([p.id for p in prompts], [p.category for p in prompts])
    for prompt in prompts:
        prompt.split = assignment[prompt.id]
    write_jsonl(setup.path("data", "refusal_prompts.jsonl"), [p.to_row() for p in prompts])
    print("refusal:", Counter((p.category, p.split) for p in prompts))


def main() -> None:
    """E0, step 1: build the shared prompt sets and splits (CPU only)."""
    parser = argparse.ArgumentParser(description="Build prompt sets and splits")
    parser.add_argument("--parts", nargs="*", choices=["mmlu", "refusal"], default=["mmlu", "refusal"])
    args = parser.parse_args()
    setup = load_setup()
    if "mmlu" in args.parts:
        build_mmlu(setup)
    if "refusal" in args.parts:
        build_refusal(setup)


if __name__ == "__main__":
    main()
