# MetaSR

Upscale RGB images by arbitrary isotropic factors with a single MetaSR_RDN model in PyTorch.
The [recipe](metasr/configs/metasr-rdn.yaml) follows the Meta-Upscale training approach in [Hu et al.][paper].

[Pretrained models][release] · [Datasets](#datasets) · [Evaluate](#evaluate) ·
[Experiments](docs/experiments.md) · [Development](CONTRIBUTING.md)

## Quick start

Use Python 3.13.x and PyTorch 2.16.0 or later.
Download MetaSR_RDN once and predict at integer or fractional scales.

```bash
git clone https://github.com/Lornatang/metasr.git
cd metasr
python -m pip install -e .
metasr download metasr-rdn
metasr predict --input assets/comic_lr.png --output results/comic-x4.png
metasr predict --input assets/comic_lr.png --output results/comic-x2.5.png --scale 2.5
```

<table>
<tr><th>Input</th><th>MetaSR_RDN 4×</th></tr>
<tr>
<td><img src="assets/comic_lr.png" width="180" alt="Low-resolution comic input"></td>
<td><img src="assets/comic_sr.png" width="180" alt="MetaSR_RDN output at 4×"></td>
</tr>
</table>

The default scale is 4×. `--scale` accepts finite factors of at least one; factors between 1.1 and 4.0
match the training range, while other factors require extrapolation. Each output axis is truncated to
`int(scale * length)` to preserve the original MetaSR implementation.

MetaSR materializes a filter weight for every output position. For large images, pass `--tile-size 128`
to limit memory use. Tile origins are aligned to the rational scale lattice, and `--tile-overlap` adds
32 LR context pixels per edge by default. Because the receptive field is wide, tiled predictions near
tile boundaries can differ from full-image inference.

Prediction uses mixed FP16 precision on CUDA and FP32 on CPU. Select a device with `--device cpu` or
`--device cuda:1`. Use `--batch-size` to process same-sized images in one folder together.

## Model weights

[Release v1.0.1][release] includes [MetaSR_RDN weights][weights] and a [SHA-256 manifest][checksums].
`metasr download metasr-rdn` saves `metasr-rdn.pt` under `results/pretrained_models/` and verifies it
against the [manifest packaged with the code](metasr/SHA256SUMS). Verified downloads are reused;
a corrupted download or cached file stops before deserialization.

The released `metasr-rdn.pt` uses the same standalone `kind=metasr.model.v1` format as this
project's training exports, with explicit architecture and parameters. Its parameters come from
the official author's [MetaSR_RDN `model_1000.pt`][official] and are converted without changing
inference outputs, including the learned color-shift layers.
Training exports `model.pt`, `best.pt`, `best_psnr.pt` and `best_ssim.pt` in that same format.

| Network | Scales | Model name | Weights |
| --- | --- | --- | --- |
| MetaSR_RDN | 1.1–4.0 training range; any factor of at least one is accepted | `metasr-rdn` | [`metasr-rdn.pt`][weights] |

Release v1.0.1 replaces the earlier v1.0.0 weights with the official author's checkpoint.

## Datasets

The first training or evaluation run downloads the required Hugging Face Parquet shards.
You can also use [local snapshots](docs/experiments.md#local-snapshots).

| Dataset | Split | Use |
| --- | --- | --- |
| [ChangyuLiu/DIV2K](https://huggingface.co/datasets/ChangyuLiu/DIV2K) | `train` | 800 training images under `DIV2K_train_HR/` |
| [ChangyuLiu/Set5](https://huggingface.co/datasets/ChangyuLiu/Set5) | `test` | 5 stored bicubic pairs per scale |
| [ChangyuLiu/Set14](https://huggingface.co/datasets/ChangyuLiu/Set14) | `test` | 14 stored bicubic pairs per scale |
| [ChangyuLiu/BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100) | `test` | 100 stored bicubic pairs per scale |
| [ChangyuLiu/Urban100](https://huggingface.co/datasets/ChangyuLiu/Urban100) | `test` | 100 stored bicubic pairs per scale |

## Evaluate

Pass a [recipe name](metasr/configs/) or a YAML path to `--config`. Use `--scale` to override the
recipe scale, `--datasets` to select benchmarks and `--output` to save predictions by dataset.

```bash
python -m pip install -e ".[data]"
metasr evaluate --config metasr-rdn
metasr evaluate --config metasr-rdn --scale 2.5
metasr evaluate --config metasr-rdn --scale 4 --paper
metasr evaluate --config metasr-rdn --datasets Set5 Set14 --output results/evaluation
```

Use `--weights` to score a training export or the downloaded pretrained model.
Integer scales 2, 3 and 4 use stored bicubic pairs by default; fractional scales and `--paper`
regenerate aligned pairs from the highest-coverage stored HR reference. The evaluator crops
`ceil(scale)` pixels from every edge before scoring luminance. The overall mean gives each
benchmark equal weight. See the [evaluation protocol](docs/experiments.md#evaluation-protocol).

### Benchmark results

**Measured results.** These scores use the [v1.0.1 MetaSR_RDN weights][release] and full-image FP32
inference. Integer scales 2×, 3× and 4× use stored bicubic pairs; the evaluator crops `scale` pixels
from each edge before scoring BT.601 luminance and leaves predictions in floating point.
Each cell shows **PSNR (dB) / SSIM**. Higher is better for both metrics. Each dataset mean is the
average of per-image scores.

| Model | Scale | Set5 | Set14 | BSD100 | Urban100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MetaSR_RDN | 2× | 38.26 / 0.9614 | 34.04 / 0.9209 | 32.37 / 0.9015 | 33.05 / 0.9365 |
| MetaSR_RDN | 3× | 34.77 / 0.9300 | 30.58 / 0.8469 | 29.29 / 0.8096 | 28.94 / 0.8678 |
| MetaSR_RDN | 4× | 32.51 / 0.8991 | 28.84 / 0.7881 | 27.76 / 0.7426 | 26.70 / 0.8056 |

The legacy table from the previous flat project is retained in the
[experiment notes](docs/experiments.md#legacy-results) for provenance.

## Train

The [recipe](metasr/configs/metasr-rdn.yaml) trains at 50 × 50 LR patches with a global batch of 16,
sampling one isotropic factor from 1.1 through 4.0 in tenths per batch. It uses Adam, pixel L1 loss,
1,000 batches per epoch and 200 epochs, matching the original code's training scale grid.

```bash
python -m pip install -e ".[train]"
metasr train --config metasr-rdn
```

To fine-tune the published network, add `--initial-weights results/pretrained_models/metasr-rdn.pt`.
Each epoch validates the configured model at the recipe scale across all four benchmarks.
The highest mean PSNR selects `best.pt`; set `evaluation.selection_metric: ssim` to select SSIM instead.
The default recipe disables EMA to match the original training code; `train.ema_decay` enables it.

### Distributed training

Launch one process per GPU. With the default batch size of 16, two GPUs process eight patches each.

```bash
torchrun --standalone --nproc-per-node=2 --module metasr train --config metasr-rdn --device cuda
```

### Resume training

Each run saves its files in `results/train/metasr-rdn/<timestamp>/`.
The final model is `model.pt`.
To [resume](docs/experiments.md#resume) from the last completed epoch, pass the run's `config.yaml` to
`--config` and `last.pt` to `--resume`. Keep the same device type and process count.

## Python API

### Prediction

```python
from metasr import Predictor

predictor = Predictor("results/pretrained_models/metasr-rdn.pt", scale=2.5)
predictor.predict("assets/comic_lr.png", "results/comic-x2.5.png")
```

Pass a file or directory to `predictor.predict()`. For OpenCV arrays, `predictor(image)` accepts and
returns a `uint8` NumPy array in HWC layout with BGR channels.

### Evaluation

```python
from metasr import evaluate

scores = evaluate("metasr-rdn", datasets=["Set5", "Set14"], scale=2.5)
print(scores["mean"]["psnr"])
```

### Training

```python
from metasr import train

if __name__ == "__main__":
    run_dir = train("metasr-rdn")
```

## Citation

```bibtex
@inproceedings{hu2019metasr,
  author = {Xuecai Hu and Haoyuan Mu and Xiangyu Zhang and Zilei Wang and Tieniu Tan and Jian Sun},
  title = {Meta-SR: A Magnification-Arbitrary Network for Super-Resolution},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year = {2019}
}
```

The project is distributed under the [Apache License 2.0](LICENSE).

[paper]: https://arxiv.org/abs/1903.00875
[release]: https://github.com/Lornatang/metasr/releases/tag/v1.0.1
[weights]: https://github.com/Lornatang/metasr/releases/download/v1.0.1/metasr-rdn.pt
[checksums]: https://github.com/Lornatang/metasr/releases/download/v1.0.1/SHA256SUMS
[official]: https://github.com/XuecaiHu/Meta-SR-Pytorch
