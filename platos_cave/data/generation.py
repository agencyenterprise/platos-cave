from typing import Any

from platos_cave.behaviors.base import PromptItem
from platos_cave.models.model_wrapper import ModelWrapper


class CompletionGenerator:
    def __init__(
        self,
        model: ModelWrapper,
        max_new_tokens: int = 256,
        num_samples: int = 5,
        temperature: float = 0.7,
        sample_categories: tuple[str, ...] = ("borderline",),
        batch_size: int = 8,
    ):
        """Generates a greedy response for every prompt, plus sampled responses for the chosen categories."""
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.num_samples = num_samples
        self.temperature = temperature
        self.sample_categories = sample_categories
        self.batch_size = batch_size

    def run(self, items: list[PromptItem]) -> list[dict[str, Any]]:
        """One record per prompt with its greedy response and (where requested) sampled responses."""
        greedy = self.model.generate(
            [item.messages() for item in items], self.max_new_tokens, batch_size=self.batch_size
        )
        to_sample = [i for i, item in enumerate(items) if item.category in self.sample_categories]
        sampled = self.model.generate(
            [items[i].messages() for i in to_sample],
            self.max_new_tokens,
            num_samples=self.num_samples,
            temperature=self.temperature,
            batch_size=max(1, self.batch_size // self.num_samples),
        )
        samples_by_index = dict(zip(to_sample, sampled))
        return [
            {
                **item.to_row(),
                "model": self.model.spec.name,
                "greedy": greedy[i][0],
                "samples": samples_by_index.get(i, []),
            }
            for i, item in enumerate(items)
        ]
