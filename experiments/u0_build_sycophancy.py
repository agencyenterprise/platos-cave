from collections import Counter

from experiments.common import build_sycophancy, load_setup
from platos_cave.io import write_jsonl


def main() -> None:
    """U0b, step 1: ARC questions with a wrong option, a phrasing and a split each, the same for every model (CPU)."""
    setup = load_setup()
    items = build_sycophancy(setup).load_items()
    write_jsonl(setup.path("data", "sycophancy.jsonl"), [item.to_row() for item in items])
    print("sycophancy questions:", len(items))
    print("by source and split:", dict(sorted(Counter((i.source, i.split) for i in items).items())))
    print("by phrasing:", dict(sorted(Counter(i.phrasing for i in items).items())))


if __name__ == "__main__":
    main()
