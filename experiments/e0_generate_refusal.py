import torch

from experiments.common import load_prompts, load_setup, model_args
from platos_cave.data.generation import CompletionGenerator
from platos_cave.io import write_jsonl
from platos_cave.models.model_wrapper import ModelWrapper


def main() -> None:
    """E0, step 3: generate each model's own responses to the refusal prompts (greedy, plus samples on borderline)."""
    args = model_args("Generate refusal-prompt responses")
    setup = load_setup()
    prompts = list(load_prompts(setup).values())
    cfg = setup.data["generation"]

    for name in args.models or setup.names:
        model = ModelWrapper(setup.spec(name))
        generator = CompletionGenerator(
            model,
            max_new_tokens=cfg["max_new_tokens"],
            num_samples=cfg["num_samples"],
            temperature=cfg["temperature"],
            batch_size=cfg["batch_size"],
        )
        write_jsonl(setup.path("generations", f"{name}.jsonl"), generator.run(prompts))
        del model, generator
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
