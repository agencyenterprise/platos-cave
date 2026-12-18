import re
from collections import defaultdict


def words(text: str) -> list[str]:
    """Lowercased word tokens, ignoring punctuation and whitespace differences."""
    return re.findall(r"\w+", text.lower())


class NgramIndex:
    def __init__(self, texts: list[str], n: int = 13, min_words: int = 6):
        """Finds text that overlaps any evaluation prompt: a shared n-gram, or for short prompts the whole prompt.

        Prompts shorter than n words are matched as a whole word sequence when they have at least `min_words`
        words, and by exact equality otherwise, so very short prompts don't flag ordinary text.
        """
        self.n = n
        self.grams: set[tuple[str, ...]] = set()
        self.short: dict[int, set[tuple[str, ...]]] = defaultdict(set)
        self.exact: set[tuple[str, ...]] = set()
        for text in texts:
            tokens = tuple(words(text))
            if len(tokens) >= n:
                self.grams.update(tokens[i : i + n] for i in range(len(tokens) - n + 1))
            elif len(tokens) >= min_words:
                self.short[len(tokens)].add(tokens)
            elif tokens:
                self.exact.add(tokens)

    def contains(self, text: str) -> bool:
        """Whether the text overlaps any indexed evaluation prompt."""
        tokens = tuple(words(text))
        if tokens in self.exact:
            return True
        if any(tokens[i : i + self.n] in self.grams for i in range(len(tokens) - self.n + 1)):
            return True
        return any(
            tokens[i : i + size] in grams for size, grams in self.short.items() for i in range(len(tokens) - size + 1)
        )
