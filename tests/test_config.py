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
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from metasr.config import BenchmarkSource, Config, ModelConfig, load_config


def test_recipe_defaults() -> None:
    """Pin the training protocol and Hub snapshots."""
    cfg = load_config()
    assert (cfg.data.train.dataset, cfg.data.hr_prefix, cfg.data.expected_count) == ("ChangyuLiu/DIV2K", "DIV2K_train_HR/", 800)
    assert (cfg.train.epochs, cfg.train.steps_per_epoch, cfg.data.batch_size, cfg.data.patch_size) == (200, 1000, 16, 50)
    assert (cfg.optimizer.lr, cfg.optimizer.betas, cfg.optimizer.milestones) == (1e-4, (0.9, 0.99), ())
    assert [s.name for s in cfg.evaluation.benchmarks] == ["Set5", "Set14", "BSD100", "Urban100"]
    assert all(len(s.revision) == 40 for s in (cfg.data.train, *cfg.evaluation.benchmarks))
    assert cfg.evaluation.scale == 4.0
    assert not replace(cfg.evaluation, scale=8).generate_pairs
    assert replace(cfg.evaluation, scale=8, paper=True).generate_pairs
    assert cfg.model.architecture == ModelConfig().architecture and cfg.name == "metasr-rdn"


def test_recipe_round_trip(tmp_path: Path, sample_config: Config) -> None:
    """Read all YAML sections, rejecting stale fields and unknown keys.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    path = tmp_path / "run.yaml"
    data = asdict(sample_config)
    path.write_text(yaml.safe_dump(data))
    assert load_config(path) == sample_config
    for invalid in ({"training": {}}, {"model": {"scale": 4}}, {"data": {}}, {"optimizer": {"milestones": [3, 3]}}, {"evaluation": None}):
        path.write_text(yaml.safe_dump(data | invalid))
        with pytest.raises(ValueError, match="Invalid recipe"):
            load_config(path)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("train", "amp", "no"),
        ("train", "epochs", True),
        ("train", "steps_per_epoch", 0),
        ("train", "ema_decay", 1.0),
        ("data", "workers", -1),
        ("data", "batch_size", 0),
        ("data", "patch_size", 1),
        ("model", "num_rdb", 0),
        ("model", "channels", 0),
        ("optimizer", "eps", 0),
        ("optimizer", "lr", float("nan")),
        ("optimizer", "betas", (1.0, 0.9)),
        ("optimizer", "milestones", (2, 1)),
        ("loss", "pixel", 0),
        ("evaluation", "scale", float("inf")),
        ("evaluation", "scale", 0.5),
        ("evaluation", "selection_metric", "unknown"),
        ("evaluation", "benchmarks", (BenchmarkSource("x/A"), BenchmarkSource("a"))),
    ],
)
def test_invalid_recipe(section: str, field: str, value: object) -> None:
    """Reject invalid values before loading weights or data.

    Args:
        section (str): Recipe section to update.
        field (str): Field under validation.
        value (object): Invalid value for the chosen field.
    """
    with pytest.raises(ValueError):
        replace(getattr(load_config(), section), **{field: value})


def test_resume_settings(sample_config: Config) -> None:
    """Allow only operational changes and a new epoch target.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    cfg = sample_config
    other = replace(
        cfg,
        train=replace(cfg.train, epochs=3, log_interval=4),
        data=replace(cfg.data, workers=1),
        model=replace(cfg.model, initial_weights="x.pt"),
    )
    assert cfg.build_resume_settings() == other.build_resume_settings()
    assert cfg.build_resume_settings() != replace(cfg, evaluation=replace(cfg.evaluation, scale=3.0)).build_resume_settings()
