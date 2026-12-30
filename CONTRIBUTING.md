# Development

Use **Python 3.13.x** and pip 25.1 or newer. Run these commands from the checkout root to
install uv and create the locked environment in `.venv/`.

```shell
python -m pip install --group uv
uv sync --locked --python 3.13 --extra train --extra cpu
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy metasr
uv run --no-sync python -m pytest -q
uv run --no-sync python -m build
```

For CUDA 13.2, use `--extra cu132` in place of `--extra cpu`. These mutually exclusive choices
select the PyTorch index in uv. Keep `--no-sync` on subsequent commands to reuse the selected environment.
For other CUDA builds, use the matching wheel index with pip. Keep torch and torchvision versions
together in `pyproject.toml` and regenerate `uv.lock` with `uv lock` when updating dependencies.

CI installs only the tool groups required by each job. The `dev` group includes those same groups plus pre-commit and pytest-cov.
All CI jobs use Python 3.13. Ruff, mypy and the package build run in separate Ubuntu jobs.
Pytest runs on Ubuntu and Windows. A new push cancels older runs for the same branch or pull request.

The default suite uses synthetic Parquet snapshots and small networks.
It uses no public weights or external services. On systems with Gloo, it also launches a local two-process CPU run.
The fused Adam overflow test runs only when CUDA is available.
The opt-in `tests/test_release.py` suite needs the published weights. Set `METASR_RELEASE_TESTS=1` only
on a machine allowed to download the archive and run full-image inference.
Optional Git hooks are available through `pre-commit install`.

## Code organization

The [CLI](metasr/cli.py) parses arguments and calls the same Python API used by library callers.
Follow a training run through these modules to see where each decision belongs.

1. [`train()`](metasr/engine/trainer.py) loads a [recipe](metasr/configs/). Each [configuration section](metasr/config.py)
   validates its own fields.
2. [`training_context()`](metasr/engine/runtime.py) resolves the device, rank and process count once.
   `Trainer.fit()` runs the epoch loop. Each `train_epoch()` prepares inputs with `prepare_batch()`
   and calls `train_batch()` to update MetaSR_RDN.
3. Training validation and standalone evaluation share [`evaluate_batches()`](metasr/engine/evaluator.py).
   Change metric calculations in [quality.py](metasr/metrics/quality.py) so both paths report consistent scores.
4. [checkpoint.py](metasr/utils/checkpoint.py) handles model weights and resumable training state.
   `TrainingRecords.save_artifacts()` writes best weights and CSV rows after the checkpoint is committed.
   The [engine tests](tests/test_engine.py) compare resumed training with an uninterrupted run.

Keep data loading and partitioning tests in [test_data.py](tests/test_data.py), image transformations in
[test_image.py](tests/test_image.py) and quality metrics in [test_metrics.py](tests/test_metrics.py).
Use [test_checkpoint.py](tests/test_checkpoint.py) for serialization and recovery checks.

| Module | Responsibility |
| --- | --- |
| `metasr/cli.py` | Command arguments and calls to the Python API |
| `metasr/config.py` | Recipe loading, typed fields and validation |
| `metasr/configs/` | Packaged recipe with pinned data sources and benchmark checks |
| `metasr/data/dataset.py` | Parquet schema checks, partitions, patch sampling and validation batches |
| `metasr/models/networks.py` | Residual dense trunk, Meta-Upscale coordinate matrix and upsampling head |
| `metasr/metrics/quality.py` | PSNR, SSIM and the evaluation result structure |
| `metasr/engine/` | Training, evaluation, prediction, device selection and experiment records |
| `metasr/utils/checkpoint.py` | Portable weights, legacy archive verification, training state and checkpoint writes |
| `metasr/utils/files.py` | Atomic file writes, weight download and checksum verification |
| `metasr/utils/image.py` | Image conversion, bicubic downsampling, benchmark pairs and image writes |

Keep implementations in named modules. Import internal symbols directly from their defining modules.
The root `metasr/__init__.py` exposes the public API lazily so downloading weights does not import PyTorch.
Setuptools discovers the subdirectories as implicit namespace packages.

Group related code by responsibility within these packages. Reuse common operations and avoid single-use forwarding functions.

## Naming

- Use `PascalCase` nouns for classes. Name configuration sections `*Config` and datasets `*Dataset`.
  Give state and result types a specific subject, such as `TrainingProgress` and `EvaluationResult`.
- Use `snake_case` verbs for functions and methods. Use `build_*` for construction, `compute_*` for metrics and paired
  `load_*` and `save_*` names for persisted data. Name conversions by direction, as in `bgr_to_tensor` and `tensor_to_bgr`.
- Prefix private helpers with a single underscore. Keep Python special methods and PyTorch hooks such as `forward` unchanged.
- Name tests `test_<subject>_<behavior>`. Use nouns for fixtures and `make_*` for test data factories.

Ruff checks class and function naming with [N801](https://docs.astral.sh/ruff/rules/non-camel-case-class-name/)
and [N802](https://docs.astral.sh/ruff/rules/non-lowercase-function-name/).

## Code style

Use `import torch` and write `torch.Tensor` in type hints and docstrings. Import `nn` with `from torch import nn` when needed.
Build filesystem paths with `Path(root, directory, filename)`. Pass each component as a separate argument.
Use Google-style docstrings for classes, functions and methods, including test helpers.
Start with a one-line summary. Add `Args:`, `Returns:` or `Yields:`, `Raises:` and `Attributes:` sections when applicable.
Describe tensor shapes, value ranges and side effects where they matter. Explain algorithm choices in nearby comments.
Begin every Python file with the Larry Apache 2.0 header. Put the first line of code directly below the header.
Omit module and package docstrings. Limit each Python line to 150 characters, including indentation, comments and docstrings.
Declare dependencies in `pyproject.toml`. Add behavioral tests alongside changes.

## Model releases

The [release workflow](.github/workflows/release-tests.yml) runs on manual dispatch, a published release
and the first day of each month at 04:17 UTC. It verifies that [Release v1.0.1](https://github.com/Lornatang/metasr/releases/tag/v1.0.1)
ships the same `SHA256SUMS` as the Python package, then checks reference tensor outputs and the bundled comic example.

For a local run, enable `METASR_RELEASE_TESTS=1` and execute `python -m pytest -q tests/test_release.py`.
`metasr download metasr-rdn` downloads `metasr-rdn.pt` from the versioned GitHub Release, stores it under
`results/pretrained_models/`, and checks [`metasr/SHA256SUMS`](metasr/SHA256SUMS).
The released checkpoint uses the standalone training-export format and converts the official
author's MetaSR_RDN `model_1000.pt` parameters without changing inference outputs. Never edit the
released model in place; update the tag URL, checksum and reference outputs together when publishing
a new release.
Keep experiment checkpoints, datasets and local model files out of Git.
