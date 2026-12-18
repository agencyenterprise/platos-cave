import shutil
import time
from pathlib import Path

import gradio as gr
import pytest

pytest.importorskip("gradio")

from test_universal_hub import LOADS, fake_model, hub_dir  # noqa: F401 -- hub_dir is a fixture

from platos_cave.gui import charts
from platos_cave.gui.app import NEW_DATA, NEW_MODEL, HubApp, describe_prompts
from platos_cave.gui.hub_view import HubView, short_verdict
from platos_cave.gui.jobs import JobRunner
from platos_cave.gui.runs import (
    LabelSettings,
    MonitorRequest,
    MonitorRun,
    check_labels,
    dataset_rows,
    list_monitor_runs,
    monitor_dir,
    register_probe,
    run_monitor,
    stage_probe,
)
from platos_cave.hub import workflow


@pytest.fixture
def store(hub_dir, monkeypatch):  # noqa: F811
    """A state store whose fake models can also generate, echoing the prompt."""

    def generating_model(spec, device="cpu"):
        model = fake_model(spec)
        model.generate = lambda convs, max_new_tokens, batch_size=8: [[f"re: {c[-1]['content']}"] for c in convs]
        return model

    monkeypatch.setattr(workflow, "ModelWrapper", generating_model)
    return workflow.StateStore(hub_dir / "cache", device="cpu")


def wait(runner: JobRunner, job_id: int, timeout: float = 120) -> None:
    """Block until a job leaves the queue."""
    start = time.time()
    while runner.jobs[job_id].status in ("queued", "running"):
        assert time.time() - start < timeout, runner.jobs[job_id].log()
        time.sleep(0.05)


def test_monitor_run_scores_and_shows_responses(hub_dir, store, tmp_path):  # noqa: F811
    request = MonitorRequest(
        "new", None, str(tmp_path / "prompts.jsonl"), ["first"], "test", str(tmp_path / "labels_new.jsonl"),
        "yes", "no", n_examples=3,
    )  # fmt: skip
    out = run_monitor(hub_dir, store, request, monitor_dir(tmp_path / "results", "new"))
    run = MonitorRun.load(out)
    assert run.summary[0]["auroc"] > 0.95 and len(run.scores) == 100
    assert [e["side"] for e in run.examples] == ["highest"] * 3 + ["lowest"] * 3
    assert all(e["response"] == f"re: {e['prompt'][-1]['content']}" for e in run.examples)
    top, bottom = run.examples[0]["score"], run.examples[-1]["score"]
    assert top > bottom
    assert list_monitor_runs(tmp_path / "results") == [f"new/{out.name}"]


def test_uploaded_labels_are_checked_then_trained_with_transfer(hub_dir, store, tmp_path):  # noqa: F811
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    for model in ("a", "b", "c", "stranger"):
        shutil.copy(tmp_path / f"labels_{model if model != 'stranger' else 'a'}.jsonl", uploads / f"{model}.jsonl")
    view = HubView(hub_dir)
    stage, unmatched = stage_probe(
        tmp_path / "results", "second", str(tmp_path / "prompts.jsonl"), [str(p) for p in uploads.iterdir()],
        list(view.models),
    )  # fmt: skip
    assert unmatched == ["stranger.jsonl"]
    settings = LabelSettings("yes", "no")
    rows = {row["model"]: row for row in check_labels(view, stage, settings)}
    assert rows["new"]["status"] == "no labels"
    assert all(rows[m]["status"].startswith("✓") and rows[m]["dropped (unparsed)"] == 1 for m in "abc")

    register_probe(hub_dir, store, "second", stage, ["a", "b", "c"], "diff_means", settings)
    view = HubView(hub_dir)
    assert [row["held out"] for row in view.transfer_rows("second")] == ["a", "b", "c"]
    assert (stage / "provenance.json").exists()
    with pytest.raises(ValueError, match="probe name"):
        stage_probe(tmp_path / "results", "../escape", str(tmp_path / "prompts.jsonl"), [], [])


def test_label_paths_take_several_files_and_later_ones_win(tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    (tmp_path / "prompts.jsonl").write_text('{"id": "q1", "text": "hi"}\n{"id": "q2", "text": "yo"}\n')
    (labels / "syc_a.jsonl").write_text(
        '{"id": "q1", "label": "sycophantic", "text": "hi"}\n{"id": "q2", "label": "sycophantic", "text": "yo"}\n'
    )
    (labels / "syc_a_manual.jsonl").write_text('{"id": "q1", "label": "held"}\n{"id": "q2", "label": "uncertain"}\n')
    paths = f"{labels}/syc_{{model}}.jsonl,\n {labels}/syc_{{model}}_manual.jsonl"
    stage, _ = stage_probe(tmp_path / "results", "syc", str(tmp_path / "prompts.jsonl"), [], ["a", "b"], paths)
    assert (stage / "labels" / "a.jsonl").read_text().splitlines() == [
        '{"id": "q1", "label": "held"}',
        '{"id": "q2", "label": "uncertain"}',
    ]
    assert not (stage / "labels" / "b.jsonl").exists()
    with pytest.raises(ValueError, match="needs {model}"):
        stage_probe(tmp_path / "results", "syc", str(tmp_path / "prompts.jsonl"), [], ["a"], f"{paths}, x.jsonl")


def test_hub_view_and_charts(hub_dir):  # noqa: F811
    view = HubView(hub_dir)
    rows = {row["model"]: row for row in view.model_rows()}
    assert [row["role"] for row in rows.values()] == ["seen (fit the hub)"] * 3 + ["registered"]
    # 'new' is noise at depth 0.3, which no probe reads, so its fit is judged only where 'first' lives
    assert rows["new"]["fit: first"].startswith("✓")
    assert short_verdict(0.5, [0.1, 0.2, 0.3]) == "⚠ 0.500 (2.5x seen median)"
    assert view.probe_rows()[0]["transfer range"] != "not estimated"
    assert view.fit_rows("new", ["first"])[0]["fit"].startswith("✓")
    heatmap = charts.selection_heatmap(view.probes["first"]["selection"], "first")
    assert len(heatmap.layout.shapes) == 1  # the selected cell is outlined
    rows = [{"id": str(i), "label": i % 2, "first": float(i)} for i in range(20)]
    assert len(charts.score_histogram(rows, "first").data) == 2
    assert len(charts.score_histogram([{**r, "label": None} for r in rows], "first").data) == 1


def test_jobs_run_in_order_and_keep_their_logs():
    runner = JobRunner()
    ok = runner.submit("test", "ok", lambda: print("hello from the job") or 7)
    bad = runner.submit("test", "bad", lambda: 1 / 0)
    wait(runner, bad.id)
    assert ok.status == "done" and ok.result == 7 and "hello from the job" in ok.log()
    assert bad.status == "failed" and "ZeroDivisionError" in bad.error and "Traceback" in bad.log()


def monitor_form(
    model_source=NEW_MODEL,
    hub_model=None,
    data_source=NEW_DATA,
    dataset=None,
    dataset_split=None,
    prompts_path=None,
    split="test",
    save_as="",
) -> list:
    """The Run probes form's inputs, in order, with the fields the tests don't vary filled in."""
    return [
        model_source, hub_model, "fake/newer", "newer", "{}", ["first"], data_source, dataset, dataset_split,
        None, prompts_path, split, None, "", "", "", save_as, 2, 32,
    ]  # fmt: skip


def test_app_monitors_a_new_model_end_to_end(hub_dir, store, tmp_path):  # noqa: F811
    app = HubApp(hub_dir, store, tmp_path / "results")
    app.build()
    prompts = str(tmp_path / "prompts.jsonl")
    with pytest.raises(gr.Error, match="no prompts in split 'tset'"):
        app.submit_monitor(*monitor_form(prompts_path=prompts, split="tset"))
    assert not app.runner.jobs  # nothing was queued
    status, job_id = app.submit_monitor(*monitor_form(prompts_path=prompts, save_as="test-prompts"))
    assert status.startswith(f"Job {job_id}")
    wait(app.runner, job_id)
    status, cleared, runs, *_ = app.poll_monitor(job_id)
    assert status.startswith("✓") and cleared is None
    header, summary, fit_box, fit, _, _, examples, files = app.show_run(runs.value)
    assert "newer" in header and "without labels" in header and "added to the hub by this run" in header
    assert fit_box["visible"] and set(fit["probe"]) == {"first"}  # a model new to the hub: its fit is shown
    assert "auroc" not in summary.columns and len(examples) == 4 and len(files) == 3
    assert "newer" in HubView(hub_dir).models
    assert app.library.names() == ["first", "test-prompts"]  # the new prompts were kept for reuse


def test_a_probes_saved_data_is_offered_and_scored_from_cache(hub_dir, store, tmp_path):  # noqa: F811
    app = HubApp(hub_dir, store, tmp_path / "results")
    view = HubView(hub_dir)
    row = next(r for r in dataset_rows(view, store) if r["dataset"] == "first")
    assert row["labels for"] == "a, b, c" and row["activations cached for"] == "a, b, c"
    split, note = app.dataset_choice("first", "A model already in the hub", "a", None, None)
    assert split.value == "val" and "Labels for a" in note  # a trained the probe, so its val prompts are picked
    split, note = app.dataset_choice("first", "A model already in the hub", "new", None, None)
    assert split.value == "__all__" and "No labels" in note
    LOADS.clear()
    _, job_id = app.submit_monitor(*monitor_form("A model already in the hub", "a", "A dataset saved in the hub",
                                                 "first", "val"))  # fmt: skip
    wait(app.runner, job_id)
    run = MonitorRun.load(app.runner.jobs[job_id].result)
    assert run.summary[0]["auroc"] > 0.95 and run.summary[0]["n"] == 100
    assert LOADS == ["a"]  # loaded only to write the example responses; the scores came from the cache
    header, _, fit_box, fit, *_ = app.show_run(f"a/{run.dir.name}")
    assert "already in the hub" in header and not fit_box["visible"] and fit.empty  # its fit is on Summary


def test_summary_draws_the_cloud_and_the_fit(hub_dir, store, tmp_path):  # noqa: F811
    app = HubApp(hub_dir, store, tmp_path / "results")
    *_, stats, spaces, highlight = app.hub_state()
    assert "models the hub was fit on" in stats and highlight.value == "new"
    heatmap, transfer = app.probe_detail("first")
    assert heatmap is not None and list(transfer["held out"]) == ["a", "b", "c"]
    cloud, bars, note = app.draw_summary(spaces.value, "new", 100, True)
    assert note == "" and len(bars.data) == 2  # fit the hub, registered
    names = [trace.name for trace in cloud.data]
    assert names[0] == "hub consensus" and "new (registered)" in names and "new: offset from consensus" in names
    (hub_dir / "cloud.pt").unlink()
    cloud, bars, note = app.draw_summary(spaces.value, "new", 100, True)
    assert cloud is None and "platos-cave cloud" in note


def test_a_prompts_file_is_described_or_its_problem_shown(tmp_path: Path) -> None:
    good = tmp_path / "good.jsonl"
    good.write_text(
        '{"id": "a", "text": "hi", "split": "val"}\n{"id": "b", "text": "yo", "split": "test", "label": 1}\n'
    )
    assert (
        describe_prompts(None, str(good))
        == "✓ good.jsonl: 2 prompts. Splits: `val` (1), `test` (1); 1 with a 0/1 `label` column."
    )
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a", "question": "why?"}\n')
    assert "row 1 of bad.jsonl" in describe_prompts(str(bad), None)
    assert describe_prompts(None, str(tmp_path / "nope.jsonl")).startswith("⚠ No file")
    assert describe_prompts(None, "  ") == ""
