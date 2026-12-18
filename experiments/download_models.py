from huggingface_hub import snapshot_download

from experiments.common import load_setup, model_args


def main() -> None:
    """Download model weights into the Hugging Face cache once, before GPU jobs on several nodes load them (the
    shared cache's locks don't work across nodes)."""
    args = model_args("Download model weights")
    setup = load_setup()
    for name in args.models or setup.names:
        path = snapshot_download(setup.spec(name).hf_id)
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
