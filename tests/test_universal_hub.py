import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from platos_cave.activations.cache import CachedActivations
from platos_cave.hub import workflow
from platos_cave.hub.datasets import DatasetLibrary
from platos_cave.hub.prompts import PromptSet, load_model_labels, parse_label
from platos_cave.hub.universal_hub import UniversalHub, linear_form
from platos_cave.io import write_jsonl
from platos_cave.models.model_wrapper import ModelSpec
from platos_cave.probes.linear_probe import DiffMeansProbe, LogisticProbe

LATENT = 12
# fake models: depth, width, and the blocks that carry the shared latent (others are pure noise)
FAKE = {
    "a": {"num_layers": 10, "d": 32, "signal": set(range(10))},
    "b": {"num_layers": 12, "d": 40, "signal": set(range(12))},
    "c": {"num_layers": 8, "d": 24, "signal": set(range(8))},
    "new": {"num_layers": 10, "d": 36, "signal": {2, 5}},  # one signal block in each depth's search window
    "newer": {"num_layers": 12, "d": 28, "signal": {3, 6}},  # likewise
}
LOADS: list[str] = []  # names of the fake models loaded, in order


def latent(text: str) -> torch.Tensor:
    """A prompt's shared latent, fixed by its text; the first coordinate has the most variance."""
    seed = int(hashlib.sha1(text.encode()).hexdigest()[:8], 16)
    scales = torch.linspace(3.0, 0.5, LATENT)
    return torch.randn(LATENT, generator=torch.Generator().manual_seed(seed)) * scales


def fake_model(spec: ModelSpec, device: str = "cpu") -> SimpleNamespace:
    """Stand-in for loading a model; records the load."""
    LOADS.append(spec.name)
    return SimpleNamespace(spec=spec, num_layers=FAKE[spec.name]["num_layers"])


def fake_states(model, ids, conversations, layers_for, batch_size=8) -> CachedActivations:
    """Stand-in for running a model: each model sees the latent through its own random rotation, plus noise."""
    spec = model.spec
    cfg = FAKE[spec.name]
    layers = layers_for(cfg["num_layers"])
    generator = torch.Generator().manual_seed(sum(map(ord, spec.name)))
    q, _ = torch.linalg.qr(torch.randn(cfg["d"], LATENT, generator=generator))
    z = torch.stack([latent(c[-1]["content"]) for c in conversations])
    states = []
    for layer in layers:
        noise = 0.05 * torch.randn(len(z), cfg["d"], generator=generator)
        signal = z @ q.T if layer in cfg["signal"] else 3 * torch.randn(len(z), cfg["d"], generator=generator)
        states.append(signal + noise)
    return CachedActivations(torch.stack(states, dim=1), layers, list(ids), cfg["num_layers"])


@pytest.fixture
def hub_dir(tmp_path, monkeypatch):
    """A built hub over models a, b, c with 'new' registered and a probe for 'first latent coordinate > 0'."""
    monkeypatch.setattr(workflow, "extract_states", fake_states)
    monkeypatch.setattr(workflow, "ModelWrapper", fake_model)
    write_jsonl(tmp_path / "anchors.jsonl", [{"id": f"a{i}", "text": f"anchor {i}"} for i in range(330)])
    specs = [ModelSpec(name, f"fake/{name}") for name in ("a", "b", "c")]
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": [vars(s) for s in specs]}))

    prompts, splits = [], ["train"] * 3 + ["val"] + ["test"]
    for i in range(500):
        prompts.append({"id": f"p{i}", "text": f"prompt {i}", "split": splits[i % 5]})
    write_jsonl(tmp_path / "prompts.jsonl", prompts)
    for name in FAKE:
        rows = [{"id": p["id"], "label": "yes" if latent(p["text"])[0] > 0 else "no"} for p in prompts]
        rows[0]["label"] = "uncertain"
        write_jsonl(tmp_path / f"labels_{name}.jsonl", rows)

    hub = tmp_path / "hub"
    store = workflow.StateStore(hub / "cache", device="cpu")
    loaded = workflow.load_specs(tmp_path / "models.yaml")
    workflow.build_hub(hub, loaded, tmp_path / "anchors.jsonl", store, 300, None, [0.3, 0.5], [4, 8], 1, 0.1)
    workflow.register_model(hub, ModelSpec("new", "fake/new"), store)
    workflow.register_probe(
        hub, "first", tmp_path / "prompts.jsonl", store, [str(tmp_path / "labels_{model}.jsonl")],
        positive="yes", negative="no",
    )  # fmt: skip
    return hub


def test_unseen_model_is_read_at_its_signal_block(hub_dir):
    hub = UniversalHub.load(hub_dir)
    assert hub.seen == ["a", "b", "c"]
    assert hub.models["new"].layers[(0.5, 8)] == 5
    # the registered model lines up with the hub about as well as the seen models do
    seen = max(hub.models[m].alignment_error[(0.5, 8)] for m in hub.seen)
    assert hub.models["new"].alignment_error[(0.5, 8)] < 2 * seen + 0.05


def test_probe_transfers_to_the_unseen_model(hub_dir, tmp_path):
    store = workflow.StateStore(hub_dir / "cache", device="cpu")
    summary = workflow.evaluate(
        hub_dir, "new", tmp_path / "prompts.jsonl", store, ["first"], [str(tmp_path / "labels_{model}.jsonl")],
        "test", "yes", "no", tmp_path / "scores.jsonl",
    )  # fmt: skip
    assert summary[0]["n"] == 100
    assert summary[0]["auroc"] > 0.95
    assert (tmp_path / "scores.jsonl").exists()


def test_saved_hub_scores_the_same_after_reload(hub_dir, tmp_path):
    hub = UniversalHub.load(hub_dir)
    hub.save(tmp_path / "copy")
    again = UniversalHub.load(tmp_path / "copy")
    prompts = PromptSet.load(tmp_path / "prompts.jsonl")
    model = fake_model(ModelSpec("new", "fake/new"))
    states = fake_states(model, prompts.ids, [prompts.messages[i] for i in prompts.ids], lambda n: list(range(n)))
    assert torch.allclose(
        hub.score("first", "new", states, prompts.ids), again.score("first", "new", states, prompts.ids)
    )


def test_linear_form_matches_probe_scores():
    x, y = torch.randn(200, 6), torch.randint(0, 2, (200,))
    for probe in (DiffMeansProbe().fit(x, y), LogisticProbe().fit(x, y)):
        weight, bias = linear_form(probe)
        assert torch.allclose(x @ weight + bias, probe.score(x), atol=1e-4)


def test_labels_parse_and_override(tmp_path):
    assert parse_label(True) == 1 and parse_label(0) == 0 and parse_label("1") == 1
    assert parse_label("refusal", "refusal", "compliance") == 1
    assert parse_label("uncertain", "refusal", "compliance") is None
    write_jsonl(tmp_path / "m.jsonl", [{"id": "x", "label": "refusal"}, {"id": "y", "label": "compliance"}])
    write_jsonl(tmp_path / "m_manual.jsonl", [{"id": "x", "label": "compliance"}, {"id": "y", "label": "uncertain"}])
    templates = [str(tmp_path / "{model}.jsonl"), str(tmp_path / "{model}_manual.jsonl"), str(tmp_path / "missing")]
    assert load_model_labels(templates, "m", "refusal", "compliance") == {"x": 0}


def test_an_empty_split_names_the_splits_there_are(tmp_path):
    write_jsonl(tmp_path / "p.jsonl", [{"id": "1", "text": "t", "split": "test"}, {"id": "2", "text": "t"}])
    with pytest.raises(ValueError, match=r"split 'tset'.*'\(no split\)' \(1\), 'test' \(1\)"):
        PromptSet.load(tmp_path / "p.jsonl").split_ids("tset")


def test_train_val_assigns_unsplit_rows(tmp_path):
    write_jsonl(
        tmp_path / "p.jsonl",
        [{"id": str(i), "text": "t"} for i in range(100)] + [{"id": "v", "text": "t", "split": "val"}],
    )
    train, val = PromptSet.load(tmp_path / "p.jsonl").train_val("train", "val", 0.2)
    assert len(train) == 80 and len(val) == 21 and "v" in val


def test_summary_explains_the_numbers(hub_dir):
    text = UniversalHub.load(hub_dir).summary()
    assert "about 1.4 = a random map" in text and "x the seen models' median" in text
    assert "error here: new" in text
    assert "transfer: a " in text


def test_transfer_estimate_holds_out_each_training_model(hub_dir):
    probe = UniversalHub.load(hub_dir).probes["first"]  # also checks the estimate survives save and reload
    assert [row["held_out"] for row in probe.transfer] == ["a", "b", "c"]
    for row in probe.transfer:
        assert row["held_out"] not in row["trained_on"]
        assert row["n"] == 100 and row["auroc"] > 0.95


def test_evaluate_registers_a_new_model_with_one_load(hub_dir, tmp_path):
    store = workflow.StateStore(hub_dir / "cache", device="cpu")
    LOADS.clear()
    summary = workflow.evaluate(
        hub_dir, "newer", tmp_path / "prompts.jsonl", store, None, [str(tmp_path / "labels_{model}.jsonl")],
        "test", "yes", "no", spec=ModelSpec("newer", "fake/newer"),
    )  # fmt: skip
    assert LOADS == ["newer"]
    assert summary[0]["auroc"] > 0.95
    assert "newer" in UniversalHub.load(hub_dir).models
    with pytest.raises(ValueError, match="not in the hub"):
        workflow.evaluate(hub_dir, "unknown", tmp_path / "prompts.jsonl", store)


def test_hf_hub_is_downloaded_once_and_then_reused(hub_dir, tmp_path, monkeypatch):
    calls = []

    def fake_download(repo_id, revision, local_dir):
        calls.append((repo_id, revision))
        shutil.copytree(hub_dir, local_dir, ignore=shutil.ignore_patterns("cache"))

    monkeypatch.setattr(workflow, "snapshot_download", fake_download)
    local = workflow.resolve_hub("hf:org/my-hub@v1", tmp_path / "downloaded")
    assert local == tmp_path / "downloaded" and calls == [("org/my-hub", "v1")]
    assert workflow.resolve_hub("hf:org/my-hub", tmp_path / "downloaded") == local and len(calls) == 1
    assert "first" in UniversalHub.load(local).probes
    assert workflow.resolve_hub("hubs/org") == Path("hubs/org")


def test_cloud_is_stored_and_can_be_backfilled_from_caches(hub_dir):
    hub = UniversalHub.load(hub_dir)
    assert set(hub.cloud) == {"a", "b", "c", "new"}
    key = (0.5, 8)
    consensus = hub.cloud_axes[key].project(hub.val_consensus[key])
    assert hub.cloud["new"][key].shape == (len(hub.val_ids), 3)
    # every model, the registered one included, puts the held-out anchors near the consensus
    spread = consensus.norm(dim=1).mean()
    assert all((hub.cloud[m][key] - consensus).norm(dim=1).mean() < 0.2 * spread for m in hub.cloud)

    (hub_dir / "cloud.pt").unlink()  # as in a hub saved before the cloud existed
    assert not UniversalHub.load(hub_dir).cloud
    missing = workflow.backfill_cloud(hub_dir, workflow.StateStore(hub_dir / "cache", device="cpu"))
    again = UniversalHub.load(hub_dir)
    assert missing == []
    assert all(torch.allclose(again.cloud[m][key], hub.cloud[m][key], atol=1e-4) for m in hub.cloud)


def test_probe_data_is_saved_and_its_activations_reused(hub_dir):
    library = DatasetLibrary(hub_dir)
    info = library.describe("first")
    assert library.names() == ["first"] and info["prompts"] == 400
    assert info["splits"] == {"train": 300, "val": 100} and info["label_models"] == ["a", "b", "c"]
    LOADS.clear()
    store = workflow.StateStore(hub_dir / "cache", device="cpu")
    summary = workflow.evaluate(
        hub_dir, "a", library.prompts_path("first"), store, ["first"], [str(library.labels_path("first", "a"))], "val"
    )
    assert LOADS == []  # scored from the activations cached when the probe was registered
    assert summary[0]["n"] == 100 and summary[0]["auroc"] > 0.95


def test_a_prompt_row_without_text_names_its_fields(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text('{"id": "q1", "text": "hi"}\n{"id": "q2", "question": "why?", "split": "val"}\n')
    with pytest.raises(ValueError, match=r"row 2 of questions.jsonl .* `id`, `question`, `split`"):
        PromptSet.load(path)
