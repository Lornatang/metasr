# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import encode_image, make_image_pair, write_shard

from metasr.config import BenchmarkSource, Config
from metasr.data.dataset import BenchmarkDataset, TrainingDataset, build_training_data, prepare_batch


def test_training_batches(sample_config: Config) -> None:
    """Check deterministic crops, per-step scales and exact alignment.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    cfg = sample_config
    loader, valid, meta = build_training_data(cfg, torch.device("cpu"))
    assert meta["train"]["num_images"] == 3 and len(valid["B"]) == 2
    loader.batch_sampler.epoch = 2
    first = next(iter(loader))
    torch.testing.assert_close(first["gt"], next(iter(loader))["gt"])
    lr, gt, scale = prepare_batch(first, 10, torch.device("cpu"))
    assert lr.shape == (2, 3, 10, 10) and gt.shape == (2, 3, int(scale * 10), int(scale * 10))
    assert 0 <= lr.min() <= lr.max() <= 1
    assert (lr * 255).round().equal(lr * 255)


def test_distributed_partition(sample_config: Config) -> None:
    """Give ranks unique rows, the same shape and full metadata, including empty validation partitions.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    parts = [build_training_data(sample_config, torch.device("cpu"), rank=r, world_size=2) for r in range(2)]
    assert parts[0][2] == parts[1][2] and not parts[1][1]["A"]
    for a, b in zip(parts[0][0], parts[1][0], strict=True):
        assert a["name"] != b["name"] and a["gt"].shape == b["gt"].shape
    with pytest.raises(ValueError, match="divisible"):
        build_training_data(sample_config, torch.device("cpu"), world_size=3)


def test_overlap_and_track_filter(sample_config: Config) -> None:
    """Reject identical bytes across splits and missing HR tracks.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    cfg = sample_config
    with pytest.raises(ValueError, match="HR images"):
        TrainingDataset(replace(cfg, data=replace(cfg.data, hr_prefix="missing/")))
    path = Path(cfg.data.train.dataset)
    rows = [{"filename": f"{i}.png", "image": make_image_pair(value=i)["gt"]} for i in range(2)]
    write_shard(path, rows, "validation-00000-of-00001.parquet")
    with pytest.raises(ValueError, match="overlap"):
        build_training_data(cfg, torch.device("cpu"))


def test_select_or_generate_pairs(sample_config: Config, tmp_path: Path) -> None:
    """Use the stored pair or generate a fractional pair from the highest coverage GT.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
    """
    ev = sample_config.evaluation
    source = ev.benchmarks[0]
    assert BenchmarkDataset(source, ev)[0]["lr"].shape == (3, 32, 40)
    stored = BenchmarkDataset(source, replace(ev, scale=8))[0]
    assert stored["lr"].shape == (3, 32, 40) and stored["gt"].shape == (3, 256, 320)
    fractional = replace(ev, scale=2.5)
    for row in [{"filename": "x.png", "image": encode_image(np.zeros((64, 80, 3), np.uint8))}, make_image_pair()]:
        root = tmp_path / ("raw" if "image" in row else "paired")
        write_shard(root, [row])
        pair = BenchmarkDataset(BenchmarkSource(str(root)), fractional)[0]
        assert pair["lr"].shape == (3, 24, 32) and pair["gt"].shape == (3, 60, 80)


@pytest.mark.parametrize("problem", ["shard", "names", "size", "degradation", "scale", "count", "bytes", "traversal"])
def test_invalid_benchmarks(problem: str, tmp_path: Path, sample_config: Config) -> None:
    """Require complete shards, unambiguous names and decodable, aligned images.

    Args:
        problem (str): Defect introduced into the synthetic benchmark.
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    row = make_image_pair()
    if problem == "size":
        row["gt"] = make_image_pair(scale=3)["gt"]
    elif problem == "bytes":
        row["lr"]["bytes"] = b"invalid"
    elif problem == "traversal":
        row["filename"] = "../a.png"
    elif problem == "scale":
        row["scale"] = 2.0
    elif problem == "degradation":
        row["degradation"] = "unknown"
    rows = [row, row] if problem == "names" else [row]
    write_shard(tmp_path, rows, "test-00000-of-00002.parquet" if problem == "shard" else "test-00000-of-00001.parquet")
    source = BenchmarkSource(str(tmp_path), expected_count=2 if problem == "count" else None)
    with pytest.raises(ValueError):
        BenchmarkDataset(source, sample_config.evaluation)[0]


def test_training_scale_grid() -> None:
    """Sample all 30 isotropic factors from 1.1 through 4.0 in tenths."""
    from metasr.data.dataset import TRAINING_SCALES, sample_scale

    assert TRAINING_SCALES == tuple(round(i / 10, 1) for i in range(11, 41))
    assert len(set(TRAINING_SCALES)) == len(TRAINING_SCALES) == 30
    assert {sample_scale(42, 0, i) for i in range(1000)} == set(TRAINING_SCALES)


def test_extrapolation_without_stored_pairs(sample_config: Config) -> None:
    """Support unseen integer factors in addition to fractional scales.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    ev = replace(sample_config.evaluation, scale=5.0)
    pair = BenchmarkDataset(ev.benchmarks[0], ev)[0]
    assert pair["lr"].shape == (3, 12, 16)
    assert pair["gt"].shape == (3, 60, 80)
