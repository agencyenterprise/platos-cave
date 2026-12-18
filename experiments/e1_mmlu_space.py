import torch
from jaxtyping import Float, Int
from torch import Tensor

from experiments.common import build_hub, fold_args, folds, load_setup, mmlu_split_ids, write_csv
from platos_cave.activations.cache import CachedActivations
from platos_cave.alignment.procrustes import PCAReducer
from platos_cave.evaluation.metrics import auroc, retention
from platos_cave.io import read_yaml
from platos_cave.probes.linear_probe import LogisticProbe, accuracy


class MMLUTasks:
    def __init__(self, caches: dict[str, CachedActivations], split_ids: dict[str, list[str]]):
        """The two label-free MMLU probe tasks: subject (multiclass) and 'answers correctly' (binary)."""
        first = next(iter(caches.values()))
        subjects = sorted(set(first.extras["subject"]))
        subject_by_id = dict(zip(first.ids, first.extras["subject"]))
        self.split_ids = split_ids
        self.subject = {i: subjects.index(subject_by_id[i]) for i in first.ids}
        self.correct = {name: dict(zip(c.ids, c.extras["correct"])) for name, c in caches.items()}

    def subject_labels(self, split: str) -> Int[Tensor, "n"]:
        """Subject index per question in a split (the same for every model)."""
        return torch.tensor([self.subject[i] for i in self.split_ids[split]])

    def correct_labels(self, model: str, split: str) -> Int[Tensor, "n"]:
        """Whether this model answered each question in a split correctly."""
        return torch.tensor([int(self.correct[model][i]) for i in self.split_ids[split]])


def probe_scores(
    train_x: Float[Tensor, "n d"],
    train_subject: Int[Tensor, "n"],
    train_correct: Int[Tensor, "n"],
    test_x: Float[Tensor, "m d"],
    test_subject: Int[Tensor, "m"],
    test_correct: Int[Tensor, "m"],
    c: float,
) -> dict[str, float]:
    """Train both MMLU probes and score them: subject accuracy and correctness AUROC."""
    subject_probe = LogisticProbe(c).fit(train_x, train_subject)
    correct_probe = LogisticProbe(c).fit(train_x, train_correct)
    return {
        "subject_acc": accuracy(subject_probe.predict(test_x), test_subject),
        "correct_auroc": auroc(correct_probe.score(test_x), test_correct),
    }


def main() -> None:
    """E1: fit the MMLU hub on the seen models, map the unseen one in, and test whether MMLU probes transfer."""
    args = fold_args("E1: is the MMLU space valid?", "configs/e1.yaml")
    setup, cfg = load_setup(), read_yaml(args.config)
    caches = {name: setup.cache.load(name, "mmlu") for name in setup.names}
    split_ids = mmlu_split_ids(setup)
    tasks = MMLUTasks(caches, split_ids)
    rows = []

    for seen, unseen in folds(setup.names, args.unseen):
        for depth in cfg["depths"]:
            layers = {n: caches[n].nearest_layer(depth) for n in setup.names}
            x = {n: {s: caches[n].select(ids, layers[n]) for s, ids in split_ids.items()} for n in setup.names}
            reducers = {n: PCAReducer(max(cfg["ks"])).fit(x[n]["anchor"]) for n in setup.names}
            test_subject = tasks.subject_labels("test")
            test_correct = tasks.correct_labels(unseen, "test")
            # majority-class rate: the subject accuracy a probe gets with no information
            subject_chance = float(test_subject.bincount().max() / len(test_subject))

            native = probe_scores(
                x[unseen]["anchor"],
                tasks.subject_labels("anchor"),
                tasks.correct_labels(unseen, "anchor"),
                x[unseen]["test"],
                test_subject,
                test_correct,
                cfg["probe_c"],
            )
            base = {"unseen": unseen, "depth": depth, "unseen_layer": layers[unseen]}
            rows.append({**base, "condition": "native", **native})

            for k in cfg["ks"]:
                for map_type in cfg["maps"]:
                    hub = build_hub(
                        {n: x[n]["anchor"] for n in setup.names},
                        {n: x[n]["val"] for n in setup.names},
                        seen,
                        unseen,
                        k,
                        map_type,
                        reducers,
                        cfg["ridge_alphas"],
                    )
                    transferred = probe_scores(
                        torch.cat([hub.to_hub(n, x[n]["anchor"]) for n in seen]),
                        tasks.subject_labels("anchor").repeat(len(seen)),
                        torch.cat([tasks.correct_labels(n, "anchor") for n in seen]),
                        hub.to_hub(unseen, x[unseen]["test"]),
                        test_subject,
                        test_correct,
                        cfg["probe_c"],
                    )
                    kept = {
                        "subject_acc_retention": retention(
                            transferred["subject_acc"], native["subject_acc"], subject_chance
                        ),
                        "correct_auroc_retention": retention(
                            transferred["correct_auroc"], native["correct_auroc"], 0.5
                        ),
                    }
                    rows.append({**base, "condition": "hub", "k": hub.k, "map": map_type, **transferred, **kept})
                    print(rows[-1])

    write_csv(setup.path("results", args.output or "e1_mmlu_space.csv"), rows)


if __name__ == "__main__":
    main()
