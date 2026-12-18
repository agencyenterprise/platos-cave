import argparse
import json
from pathlib import Path

from platos_cave.hub import workflow
from platos_cave.hub.universal_hub import PROBE_KINDS, UniversalHub
from platos_cave.io import write_jsonl
from platos_cave.models.model_wrapper import ModelSpec

HUB_HELP = "hub directory, or hf:<org>/<name> to use a hub from the Hugging Face Hub"


def add_hub_args(parser: argparse.ArgumentParser) -> None:
    """Which hub to use, and where a downloaded hub is kept."""
    parser.add_argument("--hub", required=True, help=HUB_HELP)
    parser.add_argument("--hub-dir", default=None, help="where an hf: hub is downloaded (default: hubs/<name>)")


def add_store_args(parser: argparse.ArgumentParser) -> None:
    """Options for commands that may run models: how models are loaded and where activations are cached."""
    parser.add_argument("--device", default="auto", help="device_map for loading models: auto, cuda, cpu, ...")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cache-dir", default=None, help="where new activations are cached (default: <hub>/cache)")
    parser.add_argument(
        "--reuse-cache", nargs="*", default=[], help="read-only activation caches to reuse, e.g. outputs/activations"
    )
    parser.add_argument(
        "--reuse-dataset", default=None, help="name of the prompts' dataset in --reuse-cache (e.g. refusal)"
    )


def add_model_args(parser: argparse.ArgumentParser, name_flag: str) -> None:
    """How to name a model and find it on the Hugging Face Hub."""
    parser.add_argument(name_flag, default=None, help="short name for the model (default: from --hf-id)")
    parser.add_argument("--hf-id", default=None, help="Hugging Face model id, e.g. microsoft/phi-4")
    parser.add_argument(
        "--template-kwargs", default="{}", help='chat-template options as JSON, e.g. {"enable_thinking": false}'
    )
    parser.add_argument("--models", default=None, help="YAML file to look the name up in, instead of --hf-id")


def add_label_args(parser: argparse.ArgumentParser) -> None:
    """Options for reading per-model labels."""
    parser.add_argument(
        "--labels",
        nargs="*",
        default=[],
        help="per-model label files with {model} in the path (JSONL rows: id, label); later files override earlier",
    )
    parser.add_argument("--positive", default=None, help="string label that means 1 (with --negative)")
    parser.add_argument("--negative", default=None, help="string label that means 0; other strings are dropped")


def store(args: argparse.Namespace) -> workflow.StateStore:
    """The activation store the command's options describe."""
    cache_dir = args.cache_dir or Path(args.hub) / "cache"
    return workflow.StateStore(cache_dir, args.reuse_cache, args.batch_size, args.device, args.reuse_dataset)


def model_spec(name: str | None, args: argparse.Namespace) -> ModelSpec | None:
    """The model a command names: from --hf-id, or looked up by name in a --models YAML file (None if neither)."""
    if args.hf_id:
        return ModelSpec(name or args.hf_id.split("/")[-1].lower(), args.hf_id, json.loads(args.template_kwargs))
    if args.models and name:
        return workflow.load_specs(args.models, [name])[0]
    return None


def main() -> None:
    """Command-line entry point. Users: evaluate (and info). Hub maintainers: anchors -> build -> register-probe -> push."""
    parser = argparse.ArgumentParser(
        prog="platos-cave",
        description="Run monitors (probes) registered in a universal hub on any model, without labels for it.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    evaluate = commands.add_parser("evaluate", help="run a hub's probes on a model (registers the model if new)")
    add_hub_args(evaluate)
    add_model_args(evaluate, "--model")
    evaluate.add_argument("--prompts", required=True, help="prompt JSONL (id, text or messages, split?, label?)")
    evaluate.add_argument("--probes", nargs="*", default=None, help="default: every registered probe")
    evaluate.add_argument("--split", default=None, help="only prompts in this split")
    evaluate.add_argument("--scores", default=None, help="write per-prompt scores to this JSONL")
    evaluate.add_argument("--summary", default=None, help="write the summary to this JSONL")
    add_label_args(evaluate)
    add_store_args(evaluate)

    info = commands.add_parser("info", help="describe a hub: its models, how well they line up, and its probes")
    add_hub_args(info)

    reg_model = commands.add_parser("register-model", help="map a model into a hub without evaluating (no labels)")
    add_hub_args(reg_model)
    add_model_args(reg_model, "--name")
    add_store_args(reg_model)

    anchors = commands.add_parser("anchors", help="[maintainers] build the anchor prompt pool (CPU)")
    anchors.add_argument("--config", default="configs/anchors.yaml")
    anchors.add_argument("--output", required=True, help="anchor JSONL to write")
    anchors.add_argument("--exclude", nargs="*", default=[], help="prompt files no anchor may overlap (eval sets)")
    anchors.add_argument("--sources", nargs="*", default=None, help="only these sources (for a quick check)")

    build = commands.add_parser("build", help="[maintainers] fit a new hub on a list of models")
    build.add_argument("--hub", required=True, help="directory to write the hub to")
    build.add_argument("--models", required=True, help="YAML file with a `models:` list")
    build.add_argument("--only", nargs="*", default=None, help="only these models from --models")
    build.add_argument("--anchors", required=True, help="anchor JSONL (from `anchors`, or any prompts file)")
    build.add_argument("--n-anchors", type=int, default=5000, help="fit on the first N anchors")
    build.add_argument("--n-val", type=int, default=None, help="held-out anchors to keep (default: all)")
    build.add_argument("--depths", type=float, nargs="*", default=workflow.DEFAULT_DEPTHS)
    build.add_argument("--ks", type=int, nargs="*", default=workflow.DEFAULT_KS)
    build.add_argument("--layer-stride", type=int, default=2, help="consider every n-th block")
    build.add_argument(
        "--unseen-window", type=float, default=1.0, help="depth window searched for unseen models (1.0: every block)"
    )
    build.add_argument("--cache-only", action="store_true", help="cache activations only (one GPU job per model)")
    add_store_args(build)

    reg_probe = commands.add_parser("register-probe", help="[maintainers] train a probe in a hub from labeled prompts")
    add_hub_args(reg_probe)
    reg_probe.add_argument("--name", required=True, help="probe name")
    reg_probe.add_argument("--prompts", required=True, help="prompt JSONL (id, text or messages, split?, label?)")
    reg_probe.add_argument("--train-models", nargs="*", default=None, help="models to train on (default: seen)")
    reg_probe.add_argument("--kind", choices=sorted(PROBE_KINDS), default="diff_means")
    reg_probe.add_argument("--train-split", default="train")
    reg_probe.add_argument("--val-split", default="val")
    reg_probe.add_argument("--val-fraction", type=float, default=0.2, help="val share of rows with no split")
    add_label_args(reg_probe)
    add_store_args(reg_probe)

    cloud = commands.add_parser(
        "cloud", help="[maintainers] add the GUI's 3-D picture to an older hub, from cached anchor activations (CPU)"
    )
    add_hub_args(cloud)
    add_store_args(cloud)

    gui = commands.add_parser("gui", help="serve a web GUI over a hub: browse it, monitor a model, register probes")
    add_hub_args(gui)
    gui.add_argument("--results-dir", default="outputs/gui", help="where monitor runs and staged probes are kept")
    gui.add_argument("--host", default="127.0.0.1", help="interface to serve on (default: localhost; use a tunnel)")
    gui.add_argument("--port", type=int, default=7860)
    add_store_args(gui)

    push = commands.add_parser("push", help="[maintainers] upload a hub to the Hugging Face Hub")
    push.add_argument("--hub", required=True, help="local hub directory")
    push.add_argument("--repo", required=True, help="Hugging Face repo id, e.g. my-org/universal-hub")
    push.add_argument("--public", action="store_true", help="make the repo public (default: private)")

    args = parser.parse_args()
    if args.command not in ("anchors", "build", "push"):
        args.hub = workflow.resolve_hub(args.hub, args.hub_dir)

    if args.command == "evaluate":
        spec = model_spec(args.model, args)
        name = args.model or (spec.name if spec else None)
        if name is None:
            raise SystemExit("give --model (a model in the hub) or --hf-id (any model)")
        summary = workflow.evaluate(
            args.hub,
            name,
            args.prompts,
            store(args),
            args.probes,
            args.labels,
            args.split,
            args.positive,
            args.negative,
            args.scores,
            spec,
        )
        for row in summary:
            print(json.dumps(row))
        if args.summary:
            write_jsonl(args.summary, summary)
    elif args.command == "info":
        print(UniversalHub.load(args.hub).summary())
    elif args.command == "register-model":
        spec = model_spec(args.name, args)
        if spec is None:
            raise SystemExit("give --hf-id, or --models with a YAML file that lists --name")
        workflow.register_model(args.hub, spec, store(args))
    elif args.command == "anchors":
        workflow.build_anchor_pool(args.config, args.output, args.exclude, args.sources)
    elif args.command == "build":
        workflow.build_hub(
            args.hub,
            workflow.load_specs(args.models, args.only),
            args.anchors,
            store(args),
            args.n_anchors,
            args.n_val,
            args.depths,
            args.ks,
            args.layer_stride,
            args.unseen_window,
            args.cache_only,
        )
    elif args.command == "register-probe":
        workflow.register_probe(
            args.hub,
            args.name,
            args.prompts,
            store(args),
            args.labels,
            args.train_models,
            args.kind,
            args.train_split,
            args.val_split,
            args.val_fraction,
            args.positive,
            args.negative,
        )
    elif args.command == "cloud":
        missing = workflow.backfill_cloud(args.hub, store(args))
        if missing:
            print("for those, pass --reuse-cache with the caches they were built from, or re-register them")
    elif args.command == "gui":
        from platos_cave.gui.app import launch  # gradio is an optional extra: uv sync --extra gui

        launch(args.hub, store(args), args.results_dir, args.host, args.port)
    elif args.command == "push":
        print(f"pushed to {workflow.push_hub(args.hub, args.repo, private=not args.public)}")


if __name__ == "__main__":
    main()
