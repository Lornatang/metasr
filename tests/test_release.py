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
import os
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import pytest
import torch

from metasr import Predictor, load_config
from metasr.utils.checkpoint import initialize_model, load_model
from metasr.utils.files import RELEASE_URL, download_weights

pytestmark = pytest.mark.skipif(os.getenv("METASR_RELEASE_TESTS") != "1", reason="Set METASR_RELEASE_TESTS=1 to fetch pretrained weights")


def test_release_manifest_matches_package() -> None:
    """Check that manual downloads and the installed CLI use identical checksums."""
    with urlopen(f"{RELEASE_URL}/SHA256SUMS", timeout=30) as response:
        assert response.read() == files("metasr").joinpath("SHA256SUMS").read_bytes()


def test_release_weights_match_reference() -> None:
    """Check state-dict count and numerical outputs from the released checkpoint."""
    path = download_weights("metasr-rdn")
    assert torch.load(path, map_location="cpu", weights_only=True)["kind"] == "metasr.model.v1"
    model = load_model(path, torch.device("cpu"))
    assert len(model.state_dict()) == 304
    torch.manual_seed(123)
    expected = {
        (6, 8, 1.5): (166.20013427734375, 0.5129633545875549),
        (7, 9, 2.5): (543.3505859375, 0.4842696785926819),
        (8, 10, 4.0): (1956.6278076171875, 0.509538471698761),
        (5, 6, 1.1): (44.567710876464844, 0.49519678950309753),
    }
    for (height, width, scale), (total, mean) in expected.items():
        x = torch.rand(1, 3, height, width)
        with torch.inference_mode():
            y = model(x, scale)
        assert y.shape == (1, 3, int(height * scale), int(width * scale))
        assert y.sum().item() == pytest.approx(total, abs=1e-4)
        assert y.mean().item() == pytest.approx(mean, abs=1e-6)


def test_release_weights_initialize_training() -> None:
    """Use the released weights as a valid starting point for new training runs."""
    path = download_weights("metasr-rdn")
    config = load_config()
    model = initialize_model(replace(config.model, initial_weights=str(path)), None)
    reference = load_model(path, torch.device("cpu"))
    assert model.training and all(parameter.requires_grad for parameter in model.parameters())
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)


def test_bundled_example() -> None:
    """Reproduce the bundled comic output with the released weights."""
    predictor = Predictor(download_weights("metasr-rdn"), device="cpu", scale=4.0)
    actual = predictor(Path("assets", "comic_lr.png"))
    expected = cv2.imread(str(Path("assets", "comic_sr.png")))
    assert actual.shape == expected.shape == (360, 240, 3)
    assert np.abs(actual.astype(int) - expected.astype(int)).max() <= 1


def test_default_recipe_uses_packaged_benchmarks() -> None:
    """Keep the packaged recipe independent of download caches."""
    config = load_config()
    assert config.name == "metasr-rdn"
    assert config.evaluation.scale == 4.0
    assert [benchmark.name for benchmark in config.evaluation.benchmarks] == ["Set5", "Set14", "BSD100", "Urban100"]
