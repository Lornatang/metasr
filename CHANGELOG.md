# Changelog

## Unreleased

- Download `metasr-rdn.pt` from [MetaSR model release v1.0.1](https://github.com/Lornatang/metasr/releases/tag/v1.0.1).
- Use the official author's MetaSR_RDN `model_1000.pt` weights, including their learned color-shift layers, and convert them into the standalone `metasr.model.v1` training-export format.
- Add `sub_mean` and `add_mean` affine layers to `MetaSRRDN` so official weights reproduce the author's inference outputs.
- Deduplicate repeated Meta-Upscale coordinate predictions and build filters in row chunks, reducing full-image memory without changing outputs.
- Document measured Set5, Set14, BSD100 and Urban100 PSNR/SSIM at 2×, 3× and 4× with the official v1.0.1 weights.
- Require Python 3.13.x and PyTorch 2.16.0 or later.
- Replace flat root scripts with the installable `metasr` package, YAML recipes, Python API and CLI.
- Implement MetaSRRDN as the network class with standalone `metasr.model.v1` exports.
- Verify the original MetaSR_RDN archive against a pinned SHA-256 manifest before deserialization.
- Add vectorized Meta-Upscale coordinate generation with exact output scaling semantics.
- Read pinned DIV2K training originals and full-image benchmarks from Hugging Face Parquet snapshots.
- Add arbitrary-scale training with 30 isotropic factors, EMA option, distributed training and recoverable checkpoints.
- Add evaluation for storage-backed and synthesized pairs, aligned prediction tiling and mixed-size folder batches.
- Add model, data, image, metric, checkpoint, engine and opt-in release tests.
- Remove the previous root launchers, dataset preparation scripts and requirements.txt.
