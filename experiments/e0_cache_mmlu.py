import argparse

import torch

from experiments.common import Setup, load_setup
from platos_cave.activations.cache import CachedActivations
from platos_cave.data.mmlu import FORMATS, MMLUItem, cache_name, letter_token_ids
from platos_cave.io import read_jsonl
from platos_cave.models.model_wrapper import ModelWrapper


def full_format_extras(setup: Setup, name: str, ids: list[str]) -> dict:
    """The labels (correct, subject, split) from a model's full-format MMLU cache, for the other formats to reuse."""
    full = setup.cache.load(name, "mmlu")
    assert full.ids == ids, "the full-format cache must cover the same questions in the same order"
    return full.extras


def main() -> None:
    """E0, step 2: cache last-prompt-token states on MMLU, plus whether each model answers correctly.

    Correctness is read from the letter logits of the full format. The other formats (U1) reuse those labels, so
    they need the full-format cache to exist already.
    """
    parser = argparse.ArgumentParser(description="Cache MMLU activations")
    parser.add_argument("--models", nargs="*", default=None, help="model short names from configs/models.yaml")
    parser.add_argument("--formats", nargs="*", choices=FORMATS, default=["full"], help="prompt formats to cache")
    args = parser.parse_args()
    setup = load_setup()
    rows = read_jsonl(setup.path("data", "mmlu.jsonl"))
    items = [MMLUItem.from_row(r) for r in rows]
    ids = [i.id for i in items]
    batch_size = setup.data["mmlu"]["batch_size"]

    for name in args.models or setup.names:
        model = ModelWrapper(setup.spec(name))
        layers = model.cached_layers(setup.layer_stride)
        for fmt in args.formats:
            conversations = [item.messages(fmt) for item in items]
            if fmt == "full":
                states, logits = model.last_token_states(
                    conversations, layers, batch_size, logit_token_ids=letter_token_ids(model.tokenizer)
                )
                correct = (logits.argmax(1) == torch.tensor([item.answer for item in items])).tolist()
                extras = {
                    "correct": correct,
                    "subject": [i.subject for i in items],
                    "split": [r["split"] for r in rows],
                }
                print(f"{name}: MMLU accuracy {sum(correct) / len(correct):.3f}")
            else:
                states, _ = model.last_token_states(conversations, layers, batch_size)
                extras = full_format_extras(setup, name, ids)
            setup.cache.save(name, cache_name(fmt), CachedActivations(states, layers, ids, model.num_layers, extras))
            print(f"{name}: MMLU format '{fmt}' cached at {len(layers)} layers")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
