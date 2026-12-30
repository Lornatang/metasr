# Running experiments

Use the [locked Python 3.13 environment](../CONTRIBUTING.md). Run the commands from the repository root.
Use `.[data]` for PSNR and SSIM evaluation and `.[train]` for training. Prediction needs only the base package.

## Inputs

[metasr-rdn.yaml](../metasr/configs/metasr-rdn.yaml) pins these Hugging Face snapshots. Each source specifies its own split.
The first run fetches matching Parquet shards under `data/` and builds memory-mapped Arrow tables.
Keep space for both the original shards and the cache. The DIV2K training split alone contains about 8.1 GB of Parquet data.

| Dataset | Split | Revision | Selected images |
| --- | --- | --- | ---: |
| [DIV2K](https://huggingface.co/datasets/ChangyuLiu/DIV2K/tree/8610795f2867a6b9a0cacef5c7c2c8da2553f380) | train | `8610795f2867a6b9a0cacef5c7c2c8da2553f380` | 800 |
| [Set5](https://huggingface.co/datasets/ChangyuLiu/Set5/tree/dc763738f41206a7f195831e50f0cf16a4abd051) | test | `dc763738f41206a7f195831e50f0cf16a4abd051` | 5 |
| [Set14](https://huggingface.co/datasets/ChangyuLiu/Set14/tree/8dda982e72f45629547286319c2d10c7fd393d53) | test | `8dda982e72f45629547286319c2d10c7fd393d53` | 14 |
| [BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100/tree/fd7f0f514e6ca10583505ecafc6af7e74d4d6af0) | test | `fd7f0f514e6ca10583505ecafc6af7e74d4d6af0` | 100 |
| [Urban100](https://huggingface.co/datasets/ChangyuLiu/Urban100/tree/3b4ac9d19852fabf3463b1fa479fd6d29ae2add5) | test | `3b4ac9d19852fabf3463b1fa479fd6d29ae2add5` | 100 |

Use `HF_HOME` to choose a cache location before launching the process. After fetching all required snapshots,
set `HF_HUB_OFFLINE=1` for offline runs. The reader verifies shard numbering and schema, records SHA-256 digests
and rejects duplicate filenames or identical encoded training and validation images.

### Local snapshots

Supply the snapshot root containing `data/`. Omit `revision` for local paths. Shard numbers start at zero
and every shard must declare the same total. For example, a single test shard is `data/test-00000-of-00001.parquet`.

| Source | Required columns |
| --- | --- |
| Training originals | `filename` and `image` |
| Stored test pairs | `filename`, integer `scale`, `degradation`, `lr` and `gt` |
| Uncropped test originals | `filename` and `image` |

Store encoded images in the `bytes` field of each image struct. The reader ignores external paths.
For custom training originals set `data.hr_prefix` to the required prefix or an empty string and set
`expected_count` to the number of matching rows.

```shell
metasr evaluate --config metasr-rdn --datasets datasets/Set14 --scale 2.5
```

To include a local benchmark during training, append an entry to `evaluation.benchmarks` in a copy of the recipe.

```yaml
- dataset: datasets/Set14
  split: test
  expected_count: 14
```

### Training and validation

DIV2K has 11,200 rows in the pinned train split. The `DIV2K_train_HR/` prefix selects only the 800 originals.
The sampler draws distinct originals for a global batch, then partitions that batch across processes.
The run seed, epoch and step determine one isotropic scale shared by the batch. Each image has a repeatable crop,
rotation and flip. The dataset crops an HR square of `int(scale * patch_size)` pixels and resamples it to the
50 × 50 LR input with antialiased bicubic filtering, quantizing the LR pixels to 8-bit levels.

Validation groups images by shape and caches local batches in host memory. Standalone evaluation loads only the requested
datasets and scores one full image at a time. Neither path applies test-time augmentation.

## Recipes

`load_config("metasr-rdn")` reads the packaged YAML. Pass a YAML path or an immutable `Config` object to run a custom experiment.
Use `dataclasses.replace` to change fields in the Python API.

| Section | Settings |
| --- | --- |
| `model` | 3 input/output channels, 64 channel features, 64 growth channels, 16 residual dense blocks and 8 residual blocks per dense block. |
| `data` | Training source, HR prefix, LR patch size, expected count, global batch size, loader workers, prefetch and validation batch size. |
| `train` | Target epochs, steps per epoch, seed, log interval, AMP and EMA settings. |
| `optimizer` | Adam learning rate, betas, epsilon, weight decay, milestones and learning rate multiplier. |
| `loss` | Weight of the pixel L1 loss on unclipped RGB predictions. |
| `evaluation` | Scale, benchmark sources, pair generation, color space and selection metric. |

### Arbitrary-scale training

The recipe keeps the original MetaSR training scale grid: one factor is sampled
uniformly from 1.1, 1.2, ..., 4.0 for each batch. The default schedule uses Adam
with `lr: 1e-4`, `betas: [0.9, 0.99]`, weight decay zero, pixel L1 loss, 1,000 batches
per epoch and 200 epochs. `optimizer.milestones` and `gamma` are available for optional decay.

```shell
metasr train --config metasr-rdn
```

The official author's MetaSR_RDN weights, released as `metasr-rdn.pt`, can initialize a new run with `--initial-weights`.
Use `model.initial_weights: null` for random initialization.

### Training performance

CUDA uses channels-last convolutions, mixed precision by default, cuDNN tuning during training and fused Adam.
Set `train.amp: false` for FP32 training. The scaler can skip an optimizer step on overflow.
Only accepted updates advance the EMA. A whole epoch without an update fails.

Reduce `data.batch_size` first if device memory is tight. Set `data.workers: 0` to decode in the main process.
With workers, `prefetch_factor` controls the number of batches queued per worker. Increase `validation_batch_size`
to group more same-size validation images. Full-image validation and standalone evaluation use FP32.

The Meta-Upscale head predicts one 3 × 3 filter per candidate output coordinate. Repeated coordinates
share one filter prediction, and inference builds those filters in row chunks, keeping full-image
memory bounded for large inputs. Prediction tiling is also available for very large images.

### Distributed training

```shell
torchrun --standalone --nproc-per-node=2 --module metasr train --config metasr-rdn --device cuda
```

Use one process per GPU. The global batch size must divide evenly across ranks. Two processes receive eight
patches each with the default recipe. The training context uses NCCL for CUDA when available and Gloo otherwise.
CUDA processes using Gloo reduce gradients and metrics through host memory. Validation assigns each image to exactly one rank.
All ranks reduce the sums and counts for each dataset, including ranks with no local images in a benchmark.
Only rank zero writes run artifacts.

### Checkpoint selection

By default, each epoch validates the configured model at 4× and selects the highest mean PSNR.
Each dataset has equal weight. Set `evaluation.selection_metric: ssim` for the highest mean SSIM.
Earlier weights win ties. Set `train.ema_decay` to a value in `[0, 1)` to validate an EMA copy; leave it
`null` to validate the current model directly, as in the original MetaSR code. `ema_buffers: false` copies
the latest model buffers.

## Artifacts

New runs live under `results/train/metasr-rdn/<timestamp>/`. The `--output` option changes the parent of `metasr-rdn/`.

| File | Contents |
| --- | --- |
| `config.yaml`, `data.json`, `environment.json` | Initial configuration, selected snapshots with digests, device, precision, versions and Git revision when available |
| `history.jsonl` | One event for each start or accepted resume |
| `metrics.csv` | Epoch, steps, accepted updates, current and best scores, dataset metrics and image counts |
| `tensorboard/` | Training loss and learning rate by step, validation metrics by epoch |
| `last.pt` | Complete state for the last committed epoch, including per-rank RNGs, optimizer, scheduler, AMP, EMA and best records |
| `best_psnr.pt`, `best_ssim.pt` | Best standalone weights for each measured selection metric |
| `best.pt` | Standalone weights for the selected metric |
| `model.pt` | Final standalone weights for prediction or evaluation |

The checkpoint writer takes an independent CPU snapshot, atomically replaces `last.pt`, then updates the best
weights and CSV. An interrupted write leaves the previous complete checkpoint usable. To view logs, point
TensorBoard at the run's `tensorboard/` directory.

## Resume

Increase `train.epochs` in a copy of the saved YAML, then pass the checkpoint path. Replace `RUN` with the timestamp.

```shell
metasr train --config extended.yaml --resume results/train/metasr-rdn/RUN/last.pt
```

Resume continues in the checkpoint directory. Keep the data, architecture, device type, world size, optimizer,
scale grid, step budget, EMA and evaluation protocol unchanged. The target epoch, log interval, loader workers,
prefetch and validation batch size may change. Initial weights are ignored when restoring a run. The CLI rejects
simultaneous `--resume` and `--initial-weights`. Epoch-boundary recovery rebuilds best weights and CSV from the checkpoint.
CUDA kernels can introduce small numerical differences between runs.

## Evaluation protocol

```python
from metasr import evaluate

for scale in (2.0, 2.5, 3.0, 4.0):
    print(scale, evaluate("metasr-rdn", scale=scale)["datasets"])
```

The evaluator uses full-image FP32 inference. Use `--datasets Set5` to select a single benchmark.
`--output` writes one directory per benchmark. The predictor's CUDA autocast, aligned tiling and batch mode
are separate deployment options.

Measured results for the v1.0.1 official weights are listed in the [README benchmark table](../README.md#benchmark-results).

- For isotropic scales 2, 3 and 4, stored bicubic pairs are used by default. Predictions stay in floating point.
  The luminance coefficients are 65.481, 128.553 and 24.966 with a 16-level offset on the 8-bit scale.
- For other scales or `--paper`, start with the GT from the smallest stored scale (2× on these snapshots)
  or an uncropped `image` row. Crop from the top left to fit the rational factor, downsample using
  antialiased cubic filtering with symmetric boundaries and round the LR samples to 8-bit values.
  Trim the LR axes to even lengths, keeping their matching GT region. The paper protocol rounds predictions
  to 8-bit values and uses [65.738, 129.057, 25.064] / 256 for the luminance difference.
- Both protocols shave `ceil(scale)` columns from each side and `ceil(scale)` rows from the top and bottom.
  PSNR uses peak 255. SSIM uses an 11 × 11 Gaussian window with standard deviation 1.5.
  Set `evaluation.y_only: false` to score RGB.
- First average image scores within each benchmark, then average the dataset means equally.
  Scaling beyond the training range is extrapolation.

### Legacy results

The previous flat MetaSR-PyTorch README reported the following Set14 PSNR values from its own dataset
layout and resize pipeline. They are recorded here for provenance only; the Hub Parquet protocol above
generates pairs differently and may not reproduce them.

| Model | Dataset | Scale | Previous README PSNR | Value in parentheses |
|:---:|:---:|:---:|:---:|:---:|
| MetaSR_RDN | Set14 | 2.0 | 32.35 | 32.37 |
| MetaSR_RDN | Set14 | 2.5 | 30.45 | 29.85 |
| MetaSR_RDN | Set14 | 3.0 | 29.30 | 27.95 |
| MetaSR_RDN | Set14 | 3.5 | 28.32 | 27.29 |
| MetaSR_RDN | Set14 | 4.0 | 27.75 | 26.55 |
