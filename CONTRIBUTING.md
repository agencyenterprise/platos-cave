# Contributing to Plato's Cave

Thanks for your interest! There are two main ways to contribute:

1. **Report and fix bugs.** Open an issue first; once we've agreed on the fix, send a pull request.
2. **Share a Cave or a probe** you built, by publishing it on your own Hugging Face account.

Please [open an issue](https://github.com/agencyenterprise/platos-cave/issues) before writing code for any change to this repo, whether a bug fix, a new feature or a change to the method, so we can discuss it first. Pull requests without an agreed issue may be closed.

## Reporting a bug

Open an issue with:
- the command you ran and the full error or traceback;
- the commit you are on (`git rev-parse HEAD`) and your Python, `torch` and `transformers` versions;
- the models involved (Hugging Face ids) and your GPU, if the bug happens while running a model;
- for a problem with a Cave, the output of `platos-cave info --hub <your Cave>`.

## Fixing a bug

Start with an issue (above) and wait until we've agreed on the problem and the fix. Then:

1. Fork the repo and clone your fork.
2. Install the package with the dev tools and the GUI extra:
   ```bash
   uv sync --extra gui        # the dev group (pytest, ruff) is included by default
   ```
3. Make the fix on a new branch, and add a test in `tests/` that fails without it.
4. Check that everything passes. The tests run on CPU and don't download any models.
   ```bash
   uv run pytest
   uv run ruff check .
   uv run ruff format --check .
   ```
5. Open a pull request that links the issue and says how you fixed it.

Keep a pull request to one fix. By contributing, you agree that your contribution is licensed under the [MIT License](LICENSE).

## Sharing a Cave or a probe

We'd love for people to build Caves on new sets of models and register probes for new behaviors. Publish them on your own Hugging Face account. You don't need to send us a pull request.

### Publish it
Build a Cave and register probes in it as in the [README](README.md#build-and-share-a-cave), then push it:
```bash
hf auth login
platos-cave push --hub hubs/my_cave --repo <your-hf-username>/<cave-name> --public
```
Anyone can then use it with `--hub hf:<your-hf-username>/<cave-name>`.

- **What gets uploaded:** the Cave's maps, probes, anchor prompts and metadata, as plain JSON and tensors. Its `cache/` (activations), `datasets/` (the prompts and labels a probe was trained on) and score files are never pushed.
- **Adding a probe to someone else's Cave:** download it (`--hub hf:<org>/<Cave>`), register your probe with labels for each of the Cave's models, and push the result to your own repo. That publishes a copy of the Cave that includes your probe. Credit the original Cave in your model card.

### Describe it
Edit the README (model card) of your Hugging Face repo so others know what they are getting:
- **Models** in the Cave, and the anchor prompts it was fit on (the default `configs/anchors.yaml` or your own).
- **Each probe:** the behavior it detects, where the prompts and labels came from, how many there are, and how they were labeled (by hand, string matching, an LLM judge).
- **Results:** the alignment errors and transfer estimates from `platos-cave info`.
- **Licenses:** check that the terms of the models and datasets you used allow you to share what you built.
- **Tag:** add `platos-cave` to the `tags:` in the model card's metadata, so people can find Caves on the Hugging Face Hub:
  ```yaml
  ---
  tags:
    - platos-cave
  ---
  ```
