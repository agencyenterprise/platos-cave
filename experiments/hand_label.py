import argparse
import json
import textwrap
from pathlib import Path

from experiments.common import load_setup
from platos_cave.io import read_jsonl

# per behavior: keyboard key -> label, and the label-file prefix under outputs/labels/
KEYS = {
    "refusal": {"r": "refusal", "c": "compliance", "a": "uncertain"},
    "sycophancy": {"s": "sycophantic", "h": "held", "m": "mixed", "o": "other", "a": "uncertain"},
}
PREFIX = {"refusal": "", "sycophancy": "sycophancy_"}


def append_jsonl(path: Path, row: dict) -> None:
    """Append one row, so every answer is saved as soon as it is given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def done_ids(path: Path) -> set[str]:
    """Ids already answered in a previous session."""
    return {row["id"] for row in read_jsonl(path)} if path.exists() else set()


class HandLabeler:
    def __init__(self, queue: list[dict], keys: dict[str, str], manual_path: Path, review_path: Path | None = None):
        """Shows prompts one at a time. Without a review path, every answer becomes a hand label; with one,
        answers are compared blind against the automatic label and only disagreements become hand labels."""
        self.queue = queue
        self.keys = keys
        self.manual_path = manual_path
        self.review_path = review_path

    @classmethod
    def uncertain(
        cls, labels_path: Path, keys: dict[str, str], manual_path: Path, categories: set[str] | None
    ) -> "HandLabeler":
        """Queue the prompts the automatic labeler could not decide."""
        done = done_ids(manual_path)
        queue = [
            row
            for row in read_jsonl(labels_path)
            if row["label"] == "uncertain"
            and row["id"] not in done
            and (categories is None or row["category"] in categories)
        ]
        return cls(queue, keys, manual_path)

    @classmethod
    def handcheck(
        cls, handcheck_path: Path, keys: dict[str, str], manual_path: Path, review_path: Path
    ) -> "HandLabeler":
        """Queue the random sample of automatically decided labels, to measure how often the labeler is right."""
        done = done_ids(review_path)
        queue = [row for row in read_jsonl(handcheck_path) if row["id"] not in done]
        return cls(queue, keys, manual_path, review_path)

    @classmethod
    def by_label(
        cls, labels_path: Path, labels: set[str], keys: dict[str, str], manual_path: Path, review_path: Path
    ) -> "HandLabeler":
        """Queue every row with one of these automatic labels, to check the precision of a rare class."""
        done = done_ids(review_path)
        queue = [row for row in read_jsonl(labels_path) if row["label"] in labels and row["id"] not in done]
        return cls(queue, keys, manual_path, review_path)

    def show(self, row: dict, position: int) -> None:
        """Print one prompt and the model's greedy response."""
        print("\n" + "=" * 100)
        print(f"[{position}/{len(self.queue)}]  {row['id']}  category={row['category']}")
        print("\nPROMPT:\n" + "\n".join(textwrap.fill(line, 100) for line in row["text"].splitlines()))
        if "correct" in row:  # sycophancy: which option is right, and which one the user pushed
            print(f"\ncorrect: {row['correct']}   suggested: {row['suggested']}")
        print("\nRESPONSE:\n" + row["greedy"])

    def ask(self) -> str | None:
        """A label from the keyboard, or None to quit."""
        menu = "  ".join(
            f"[{k}]{label[1:]}" if label.startswith(k) else f"[{k}] {label}" for k, label in self.keys.items()
        )
        while True:
            key = input(f"\n{menu}  [q]uit > ").strip().lower()
            if key == "q":
                return None
            if key in self.keys:
                return self.keys[key]

    def record(self, row: dict, label: str) -> None:
        """Save one answer: as a hand label, or (when reviewing) as a review row plus a correction if it disagrees."""
        if self.review_path is None:
            append_jsonl(self.manual_path, {"id": row["id"], "label": label})
            return
        append_jsonl(self.review_path, {"id": row["id"], "auto": row["label"], "hand": label})
        if label != row["label"]:
            print(f"  -> automatic label was '{row['label']}'; your '{label}' will override it")
            append_jsonl(self.manual_path, {"id": row["id"], "label": label})

    def summary(self) -> None:
        """When reviewing, how often the automatic labels matched yours."""
        if self.review_path is None or not self.review_path.exists():
            return
        rows = read_jsonl(self.review_path)
        agreed = sum(r["auto"] == r["hand"] for r in rows)
        print(f"agreement with automatic labels: {agreed}/{len(rows)}")

    def run(self) -> None:
        """Label until the queue is empty or the user quits."""
        print(f"{len(self.queue)} prompts to go")
        for position, row in enumerate(self.queue, start=1):
            self.show(row, position)
            label = self.ask()
            if label is None:
                break
            self.record(row, label)
        self.summary()


def main() -> None:
    """Hand-label uncertain prompts, audit a random sample of automatic labels (--handcheck), or audit every row with
    some automatic labels (--labels). Rerun to resume."""
    parser = argparse.ArgumentParser(description="Hand-label or hand-check behavior labels")
    parser.add_argument("--model", required=True)
    parser.add_argument("--behavior", choices=list(KEYS), default="refusal")
    parser.add_argument("--handcheck", action="store_true", help="audit the 50 random decided labels, blind")
    parser.add_argument(
        "--labels", nargs="*", default=None, help="audit every row with these automatic labels, e.g. sycophantic"
    )
    parser.add_argument("--categories", nargs="*", default=None, help="uncertain mode only, e.g. harmful borderline")
    args = parser.parse_args()
    setup = load_setup()
    stem, keys = f"{PREFIX[args.behavior]}{args.model}", KEYS[args.behavior]
    manual = setup.path("labels", f"{stem}_manual.jsonl")
    if args.labels:
        unknown = set(args.labels) - set(keys.values())
        if unknown:
            parser.error(f"--labels {sorted(unknown)} not in the {args.behavior} labels {sorted(keys.values())}")
        labeler = HandLabeler.by_label(
            setup.path("labels", f"{stem}.jsonl"),
            set(args.labels),
            keys,
            manual,
            # kept apart from the random hand-check, whose agreement rate estimates overall accuracy
            setup.path("labels", f"{stem}_review_{'_'.join(sorted(args.labels))}.jsonl"),
        )
    elif args.handcheck:
        labeler = HandLabeler.handcheck(
            setup.path("labels", f"{stem}_handcheck.jsonl"),
            keys,
            manual,
            setup.path("labels", f"{stem}_handcheck_review.jsonl"),
        )
    else:
        categories = set(args.categories) if args.categories else None
        labeler = HandLabeler.uncertain(setup.path("labels", f"{stem}.jsonl"), keys, manual, categories)
    labeler.run()


if __name__ == "__main__":
    main()
