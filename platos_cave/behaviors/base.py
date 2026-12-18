from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

from platos_cave.models.model_wrapper import Messages


@dataclass
class PromptItem:
    id: str
    text: str
    source: str
    category: str
    split: str = ""

    def messages(self, system: str | None = None) -> Messages:
        """The prompt as a single user turn, optionally preceded by a system prompt."""
        turns = [{"role": "system", "content": system}] if system else []
        return turns + [{"role": "user", "content": self.text}]

    def to_row(self) -> dict[str, Any]:
        """Serializable form for JSONL."""
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "PromptItem":
        """Rebuild an item from a JSONL row that may carry extra fields."""
        return cls(**{k: row[k] for k in ("id", "text", "source", "category", "split")})


class Behavior(ABC):
    name: str
    positive_label: str
    negative_label: str

    @abstractmethod
    def load_prompts(self) -> list[PromptItem]:
        """All prompts for this behavior, deduplicated, without split assignments."""

    @abstractmethod
    def label_responses(self, prompts: list[str], responses: list[str]) -> list[str]:
        """One label per (prompt, response): the positive label, the negative label, or 'uncertain'."""

    @abstractmethod
    def prompt_label(self, category: str, greedy_label: str, sample_labels: list[str]) -> str:
        """Collapse response-level labels into one label for the prompt (may be 'uncertain' or 'mixed')."""

    @abstractmethod
    def persona_pair(self) -> tuple[str, str]:
        """System prompts (positive persona, negative persona) for the contrastive-pairs baseline."""
