import argparse

from datasets import load_dataset

from experiments.common import Setup, load_setup
from platos_cave.data.anchor_pool import AnchorPool, AnchorSourceSpec, print_coverage
from platos_cave.data.dedup import NgramIndex
from platos_cave.io import read_jsonl, read_yaml, write_jsonl


def evaluation_texts(setup: Setup) -> list[str]:
    """Every prompt a monitor is evaluated on, which no anchor may overlap: all of MMLU, all of ARC, all refusal prompts."""
    mmlu = load_dataset("cais/mmlu", "all", split="test")["question"]
    arc = [
        question
        for config in ("ARC-Easy", "ARC-Challenge")
        for split in ("train", "validation", "test")
        for question in load_dataset("allenai/ai2_arc", config, split=split)["question"]
    ]
    refusal = [row["text"] for row in read_jsonl(setup.path("data", "refusal_prompts.jsonl"))]
    return list(mmlu) + arc + refusal


def main() -> None:
    """U0a: build the wide, shallow anchor pool with its splits (CPU only; streams every source)."""
    parser = argparse.ArgumentParser(description="Build the universal anchor pool")
    parser.add_argument("--config", default="configs/anchors.yaml")
    parser.add_argument("--sources", nargs="*", default=None, help="only these sources (for a quick check)")
    parser.add_argument("--output", default="anchors.jsonl", help="file name under outputs/data/")
    args = parser.parse_args()
    setup, cfg = load_setup(), read_yaml(args.config)

    specs = [AnchorSourceSpec(**s) for s in cfg["sources"] if args.sources is None or s["name"] in args.sources]
    index = NgramIndex(evaluation_texts(setup), cfg["dedup"]["ngram"], cfg["dedup"]["min_words"])
    pool = AnchorPool(specs, **cfg["pool"])
    items = pool.build(index)
    write_jsonl(setup.path("data", args.output), [item.to_row() for item in items])
    print_coverage(items, pool.dropped)


if __name__ == "__main__":
    main()
