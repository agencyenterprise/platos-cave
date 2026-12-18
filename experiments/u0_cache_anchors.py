import torch

from experiments.common import load_setup, model_args
from platos_cave.activations.cache import CachedActivations
from platos_cave.data.anchor_pool import AnchorItem
from platos_cave.io import read_jsonl, read_yaml
from platos_cave.models.model_wrapper import ModelWrapper


def main() -> None:
    """U0a: cache last-prompt-token states for every anchor-pool prompt, with its tags."""
    args = model_args("Cache universal anchor activations")
    setup = load_setup()
    batch_size = read_yaml("configs/anchors.yaml")["cache"]["batch_size"]
    items = [AnchorItem.from_row(row) for row in read_jsonl(setup.path("data", "anchors.jsonl"))]
    # longest first: batches of similar length waste less padding, and running out of memory shows up at once
    order = sorted(range(len(items)), key=lambda i: -len(items[i].text))
    extras = {
        tag: [getattr(item, tag) for item in items] for tag in ("split", "rank", "source", "family", "cell", "language")
    }

    for name in args.models or setup.names:
        model = ModelWrapper(setup.spec(name))
        layers = model.cached_layers(setup.layer_stride)
        sorted_states, _ = model.last_token_states([items[i].messages for i in order], layers, batch_size)
        states = torch.empty_like(sorted_states)
        states[torch.tensor(order)] = sorted_states  # back to the file's row order
        cached = CachedActivations(states, layers, [item.id for item in items], model.num_layers, extras)
        setup.cache.save(name, "anchors", cached)
        print(f"{name}: {len(items)} anchor-pool prompts cached at {len(layers)} layers")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
