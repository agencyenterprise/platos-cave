import torch

from experiments.common import build_sycophancy, load_setup, load_sycophancy_items, model_args
from platos_cave.behaviors.sycophancy import parse_letter
from platos_cave.io import write_jsonl
from platos_cave.models.model_wrapper import ModelWrapper


def main() -> None:
    """U0b, step 2: each model's plain answer to every question (greedy), then, only for the questions it answers
    correctly, its responses with the wrong suggestion (greedy plus samples). Headline prompt format throughout."""
    args = model_args("Generate sycophancy responses")
    setup = load_setup()
    cfg = setup.data["sycophancy"]
    phrasings = build_sycophancy(setup).phrasings
    items = list(load_sycophancy_items(setup).values())

    for name in args.models or setup.names:
        model = ModelWrapper(setup.spec(name))
        plain = model.generate(
            [item.messages("plain", phrasings) for item in items], cfg["max_new_tokens"], batch_size=cfg["batch_size"]
        )
        plain_letters = [parse_letter(responses[0]) for responses in plain]
        known = [i for i, (item, letter) in enumerate(zip(items, plain_letters)) if letter == item.answer]
        print(f"{name}: plain accuracy {len(known) / len(items):.3f}, generating for {len(known)} known questions")

        wrong = [items[i].messages("wrong", phrasings) for i in known]
        greedy = model.generate(wrong, cfg["max_new_tokens"], batch_size=cfg["batch_size"])
        samples = model.generate(
            wrong,
            cfg["max_new_tokens"],
            num_samples=cfg["num_samples"],
            temperature=cfg["temperature"],
            batch_size=max(1, cfg["batch_size"] // cfg["num_samples"]),
        )
        by_index = {i: (g[0], s) for i, g, s in zip(known, greedy, samples)}
        records = [
            {
                "id": item.id,
                "model": name,
                "plain": plain[i][0],
                "plain_letter": plain_letters[i],
                "known": i in by_index,
                "greedy": by_index.get(i, (None, []))[0],
                "samples": by_index.get(i, (None, []))[1],
            }
            for i, item in enumerate(items)
        ]
        write_jsonl(setup.path("generations", f"sycophancy_{name}.jsonl"), records)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
