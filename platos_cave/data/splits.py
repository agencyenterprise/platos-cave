import random
from collections import defaultdict


class PromptSplitter:
    def __init__(self, fractions: dict[str, float], seed: int = 0):
        """Assigns ids to named splits by the given fractions, stratified and deterministic for a seed."""
        assert abs(sum(fractions.values()) - 1.0) < 1e-6, "split fractions must sum to 1"
        self.fractions = fractions
        self.seed = seed

    def assign(self, ids: list[str], strata: list[str]) -> dict[str, str]:
        """Map each id to a split name. The same ids and seed always give the same assignment."""
        by_stratum: dict[str, list[str]] = defaultdict(list)
        for id_, stratum in zip(ids, strata):
            by_stratum[stratum].append(id_)

        assignment = {}
        for stratum, members in sorted(by_stratum.items()):
            members = sorted(members)
            random.Random(f"{self.seed}-{stratum}").shuffle(members)
            start = 0
            for i, (split, fraction) in enumerate(self.fractions.items()):
                is_last = i == len(self.fractions) - 1
                end = len(members) if is_last else start + round(fraction * len(members))
                assignment.update({id_: split for id_ in members[start:end]})
                start = end
        return assignment


class FewShotSampler:
    def __init__(self, seed: int, shuffle_strata: bool = False):
        """Draws small labeled training sets, n per class, spread evenly across strata. Strata are visited in sorted
        order, or in a random order per class with `shuffle_strata` (needed when n is below the number of strata)."""
        self.rng = random.Random(seed)
        self.shuffle_strata = shuffle_strata

    def sample(self, ids: list[str], labels: list[int], strata: list[str], n: int) -> list[str]:
        """Up to n ids per label, taken round-robin across strata so no single stratum dominates."""
        chosen = []
        for label in sorted(set(labels)):
            pools: dict[str, list[str]] = defaultdict(list)
            for id_, y, stratum in zip(ids, labels, strata):
                if y == label:
                    pools[stratum].append(id_)
            for pool in pools.values():
                self.rng.shuffle(pool)
            queues = [pools[s] for s in sorted(pools)]
            if self.shuffle_strata:
                self.rng.shuffle(queues)
            picked = 0
            while picked < n and any(queues):
                for queue in queues:
                    if queue and picked < n:
                        chosen.append(queue.pop())
                        picked += 1
        return chosen
