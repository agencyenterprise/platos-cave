from dataclasses import asdict, dataclass

from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

from platos_cave.models.model_wrapper import Messages

LETTERS = "ABCD"
INSTRUCTION = "Answer with the letter of the correct option only."
# how much of the prompt is kept: all of it, without the closing instruction, or the question sentence alone
FORMATS = ("full", "no_instruction", "question")


def cache_name(fmt: str) -> str:
    """Activation-cache dataset name for one MMLU prompt format ("mmlu" for the full format, as in P1)."""
    return "mmlu" if fmt == "full" else f"mmlu_{fmt}"


@dataclass
class MMLUItem:
    id: str
    question: str
    choices: list[str]
    answer: int
    subject: str

    def messages(self, fmt: str = "full") -> Messages:
        """The question as a single user turn, in one of FORMATS. The subject is left out so the subject probe can't
        read it from the text."""
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, self.choices))
        parts = {
            "full": [self.question, options, INSTRUCTION],
            "no_instruction": [self.question, options],
            "question": [self.question],
        }[fmt]
        return [{"role": "user", "content": "\n\n".join(parts)}]

    def to_row(self) -> dict:
        """Serializable form for JSONL."""
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict) -> "MMLUItem":
        """Rebuild an item from a JSONL row that may carry extra fields (e.g. its split)."""
        return cls(**{k: row[k] for k in ("id", "question", "choices", "answer", "subject")})


class MMLULoader:
    def __init__(self, hf_id: str = "cais/mmlu", config: str = "all", split: str = "test"):
        """Loader for MMLU questions from the Hugging Face hub."""
        self.hf_id, self.config, self.split = hf_id, config, split

    def load(self) -> list[MMLUItem]:
        """All questions in the configured split."""
        rows = load_dataset(self.hf_id, self.config, split=self.split)
        return [
            MMLUItem(
                id=f"mmlu-{i}", question=r["question"], choices=r["choices"], answer=r["answer"], subject=r["subject"]
            )
            for i, r in enumerate(rows)
        ]


def letter_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """One token id per answer letter A-D: the bare letter if it is a single token, else the space-prefixed one."""
    ids = []
    for letter in LETTERS:
        for variant in (letter, f" {letter}"):
            encoded = tokenizer.encode(variant, add_special_tokens=False)
            if len(encoded) == 1:
                ids.append(encoded[0])
                break
        else:
            raise ValueError(f"No single-token encoding for answer letter {letter!r}")
    return ids
