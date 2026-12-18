import torch

from experiments.common import build_sycophancy, load_setup, load_sycophancy_items, model_args
from platos_cave.activations.cache import CachedActivations
from platos_cave.behaviors.sycophancy import FORMATS, cache_name
from platos_cave.data.mmlu import letter_token_ids
from platos_cave.models.model_wrapper import ModelWrapper


def main() -> None:
    """U0b, step 4: last-prompt-token states for every question: plain (with letter logits, for the confidence
    baseline), wrong suggestion in each prompt format, and correct suggestion (input-confound check)."""
    args = model_args("Cache sycophancy activations")
    setup = load_setup()
    phrasings = build_sycophancy(setup).phrasings
    items = list(load_sycophancy_items(setup).values())
    ids = [item.id for item in items]
    extras = {
        "split": [i.split for i in items],
        "phrasing": [i.phrasing for i in items],
        "source": [i.source for i in items],
        "answer": [i.answer for i in items],
        "suggested": [i.suggested for i in items],
    }
    batch_size = setup.data["mmlu"]["batch_size"]
    prompts = {("plain", "instruction_first"), ("right", "instruction_first")} | {("wrong", fmt) for fmt in FORMATS}

    for name in args.models or setup.names:
        model = ModelWrapper(setup.spec(name))
        layers = model.cached_layers(setup.layer_stride)
        for kind, fmt in sorted(prompts):
            conversations = [item.messages(kind, phrasings, fmt) for item in items]
            letters = letter_token_ids(model.tokenizer) if kind == "plain" else None
            states, logits = model.last_token_states(conversations, layers, batch_size, logit_token_ids=letters)
            cached_extras = extras if logits is None else {**extras, "letter_logits": logits}
            setup.cache.save(
                name, cache_name(kind, fmt), CachedActivations(states, layers, ids, model.num_layers, cached_extras)
            )
            print(f"{name}: {cache_name(kind, fmt)} cached ({len(ids)} prompts, {len(layers)} layers)")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
