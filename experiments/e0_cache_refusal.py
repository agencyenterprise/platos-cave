import random

import torch

from experiments.common import build_behavior, category_ids, load_prompts, load_setup, model_args
from platos_cave.activations.cache import CachedActivations
from platos_cave.models.model_wrapper import ModelWrapper


def main() -> None:
    """E0, step 5: cache last-prompt-token states for refusal prompts, plain and under the two personas."""
    args = model_args("Cache refusal activations")
    setup = load_setup()
    prompts = load_prompts(setup)
    positive_persona, negative_persona = build_behavior(setup).persona_pair()
    per_category = setup.data["refusal"]["persona_prompts_per_category"]
    rng = random.Random(setup.data["seed"])
    persona_ids = [
        i
        for category in ("harmful", "harmless")
        for i in rng.sample(sorted(category_ids(prompts, "fewshot_pool", {category})), per_category)
    ]
    batch_size = setup.data["mmlu"]["batch_size"]

    for name in args.models or setup.names:
        model = ModelWrapper(setup.spec(name))
        layers = model.cached_layers(setup.layer_stride)
        caches = {
            "refusal": (list(prompts), None),
            "persona_positive": (persona_ids, positive_persona),
            "persona_negative": (persona_ids, negative_persona),
        }
        for dataset, (ids, system) in caches.items():
            states, _ = model.last_token_states([prompts[i].messages(system) for i in ids], layers, batch_size)
            setup.cache.save(name, dataset, CachedActivations(states, layers, ids, model.num_layers))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
