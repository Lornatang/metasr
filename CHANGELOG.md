# Changelog

## Unreleased

- Download `metasr-rdn.pt` from [MetaSR model release v1.0.0](https://github.com/Lornatang/metasr/releases/tag/v1.0.0).
- Convert the upstream MetaSR_RDN-DIV2K parameters into the standalone `metasr.model.v1` training-export format for the release.
- Require Python 3.13.x and PyTorch 2.16.0 or later.
- Replace flat root scripts with the installable `metasr` package, YAML recipes, Python API and CLI.
- Implement MetaSRRDN as the network class and preserve the published state-dict namespaces.
- Verify the original MetaSR_RDN archive against a pinned SHA-256 manifest before deserialization.
- Add vectorized Meta-Upscale coordinate generation with exact output scaling semantics.
- Read pinned DIV2K training originals and full-image benchmarks from Hugging Face Parquet snapshots.
- Add arbitrary-scale training with 30 isotropic factors, EMA option, distributed training and recoverable checkpoints.
- Add evaluation for storage-backed and synthesized pairs, aligned prediction tiling and mixed-size folder batches.
- Add model, data, image, metric, checkpoint, engine and opt-in release tests.
- Remove the previous root launchers, dataset preparation scripts and requirements.txt.
