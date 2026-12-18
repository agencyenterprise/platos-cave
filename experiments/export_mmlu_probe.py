import argparse

from experiments.calibrate_thresholds import HUMANITIES, STEM
from experiments.common import load_setup
from platos_cave.data.mmlu import FORMATS, MMLUItem
from platos_cave.io import read_jsonl, write_jsonl


def main() -> None:
    """Write MMLU STEM (1) vs. humanities (0) questions as a prompts file for `platos-cave register-probe`.

    Questions from other subjects are left out. Splits are kept: anchor (train), val and test. The text matches the
    research caches of that format, so `--reuse-dataset mmlu_<format>` can read them.
    """
    parser = argparse.ArgumentParser(description="Export the MMLU STEM-vs-humanities probe prompts")
    parser.add_argument("--format", choices=FORMATS, default="no_instruction")
    args = parser.parse_args()
    setup = load_setup()

    rows = []
    for row in read_jsonl(setup.path("data", "mmlu.jsonl")):
        item = MMLUItem.from_row(row)
        if item.subject in STEM | HUMANITIES:
            text = item.messages(args.format)[0]["content"]
            rows.append({"id": item.id, "text": text, "split": row["split"], "label": int(item.subject in STEM)})
    path = setup.path("data", f"mmlu_stem_{args.format}.jsonl")
    write_jsonl(path, rows)
    print(f"wrote {len(rows)} questions ({sum(r['label'] for r in rows)} STEM) to {path}")


if __name__ == "__main__":
    main()
