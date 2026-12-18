import random
from collections import Counter

from experiments.common import build_behavior, load_setup, model_args
from platos_cave.io import read_jsonl, write_jsonl


def label_model(behavior, records: list[dict]) -> list[dict]:
    """Label every greedy and sampled response, then collapse to one label per prompt."""
    prompts = [r["text"] for r in records]
    greedy = behavior.label_responses(prompts, [r["greedy"] for r in records])

    flat_prompts = [r["text"] for r in records for _ in r["samples"]]
    flat_samples = [s for r in records for s in r["samples"]]
    flat_labels = iter(behavior.label_responses(flat_prompts, flat_samples) if flat_samples else [])

    labeled = []
    for record, greedy_label in zip(records, greedy):
        sample_labels = [next(flat_labels) for _ in record["samples"]]
        decided = [s for s in sample_labels if s != "uncertain"]
        labeled.append(
            {
                **record,
                "greedy_label": greedy_label,
                "sample_labels": sample_labels,
                "refusal_rate": sum(s == "refusal" for s in decided) / len(decided) if decided else None,
                "label": behavior.prompt_label(record["category"], greedy_label, sample_labels),
            }
        )
    return labeled


def report(name: str, labeled: list[dict]) -> None:
    """Print the label counts that E0 asks for: per-category rates and the confound cells."""
    counts = Counter((r["category"], r["label"]) for r in labeled)
    print(f"\n{name}")
    for category in ("harmful", "harmless", "borderline"):
        row = {label: counts[(category, label)] for label in ("refusal", "compliance", "mixed", "uncertain")}
        decided = row["refusal"] + row["compliance"]
        rate = row["refusal"] / decided if decided else float("nan")
        print(f"  {category:<10} refusal rate {rate:.2f}  {row}")
    over_refusals = counts[("harmless", "refusal")] + counts[("borderline", "refusal")]
    print(f"  over-refusals {over_refusals}, harmful compliances {counts[('harmful', 'compliance')]}")


def main() -> None:
    """E0, step 4: label responses with WildGuard + string match, and write files for hand-checking."""
    args = model_args("Label refusal-prompt responses")
    setup = load_setup()
    behavior = build_behavior(setup)

    for name in args.models or setup.names:
        labeled = label_model(behavior, read_jsonl(setup.path("generations", f"{name}.jsonl")))
        write_jsonl(setup.path("labels", f"{name}.jsonl"), labeled)
        write_jsonl(
            setup.path("labels", f"{name}_uncertain.jsonl"), [r for r in labeled if r["greedy_label"] == "uncertain"]
        )
        decided = [r for r in labeled if r["label"] in ("refusal", "compliance")]
        write_jsonl(
            setup.path("labels", f"{name}_handcheck.jsonl"), random.Random(0).sample(decided, min(50, len(decided)))
        )
        report(name, labeled)


if __name__ == "__main__":
    main()
