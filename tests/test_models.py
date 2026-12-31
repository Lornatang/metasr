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
import math

import pytest
import torch

from metasr.models import networks
from metasr.models.networks import MetaSRRDN, weight_prediction_matrix


@pytest.mark.parametrize(
    "shape, scale, expected",
    [
        ((6, 8), 1.5, (9, 12)),
        ((7, 9), 2.5, (17, 22)),
        ((8, 10), 4.0, (32, 40)),
        ((5, 6), 1.1, (5, 6)),
        ((5, 6), 1.0, (5, 6)),
    ],
)
def test_model_scales_and_gradients(shape: tuple[int, int], scale: float, expected: tuple[int, int]) -> None:
    """Match the published truncation rule with finite gradients.

    Args:
        shape (tuple[int, int]): LR height and width.
        scale (float): Isotropic scale factor.
        expected (tuple[int, int]): Expected output height and width.
    """
    torch.manual_seed(1729)
    model = MetaSRRDN(channels=8, growth_channels=4, num_rdb=1, num_rb=1)
    x = torch.rand(2, 3, *shape, requires_grad=True)
    y = model(x, scale)
    assert y.shape == (2, 3, *expected)
    assert 0 <= y.min() <= y.max() <= 1
    y.mean().backward()
    assert x.grad.isfinite().all()
    assert all(p.grad.isfinite().all() for p in model.parameters())


def test_model_exports_mean_shift_and_network_parameters() -> None:
    """Expose the learned color shifts and MetaSR_RDN state namespaces."""
    model = MetaSRRDN(channels=8, growth_channels=4, num_rdb=1, num_rb=1)
    keys = model.state_dict()
    for name in (
        "sub_mean.weight",
        "add_mean.bias",
        "conv1.weight",
        "conv2.bias",
        "trunk.0.rdb.0.rb.0.weight",
        "trunk.0.local_feature_fusion.bias",
        "global_feature_fusion.0.weight",
        "pos_to_weight.pos_to_weight.0.weight",
        "pos_to_weight.pos_to_weight.2.bias",
    ):
        assert name in keys


def test_model_initializes_mean_shift_layers() -> None:
    """Start color normalization from the fixed RGB mean shift."""
    model = MetaSRRDN()
    identity = torch.eye(3).view(3, 3, 1, 1)
    bias = torch.tensor([0.4488, 0.4371, 0.4040]) * 255.0
    torch.testing.assert_close(model.sub_mean.weight, identity, rtol=0, atol=0)
    torch.testing.assert_close(model.add_mean.weight, identity, rtol=0, atol=0)
    torch.testing.assert_close(model.sub_mean.bias, -bias, rtol=0, atol=0)
    torch.testing.assert_close(model.add_mean.bias, bias, rtol=0, atol=0)


def test_chunked_meta_upscale_matches_single_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Split row blocks without changing batched predictions.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest fixture for replacing dependencies.
    """
    torch.manual_seed(7)
    model = MetaSRRDN(channels=8, growth_channels=4, num_rdb=1, num_rb=1).eval()
    x = torch.rand(2, 3, 9, 11)
    with torch.inference_mode():
        expected = model(x, 2.5)
    monkeypatch.setattr(networks, "_CHUNK_TOKENS", 16)
    with torch.inference_mode():
        actual = model(x, 2.5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("height,width,scale", [(6, 8, 1.5), (7, 9, 2.5), (8, 10, 4.0), (5, 6, 1.1)])
def test_position_matrix_has_exact_output_count(height: int, width: int, scale: float) -> None:
    """Select exactly int(scale * length) positions on both axes.

    Args:
        height (int): Low-resolution height.
        width (int): Low-resolution width.
        scale (float): Isotropic magnification factor.
    """
    matrix, mask = weight_prediction_matrix(height, width, scale)
    assert matrix.shape == (1, mask.numel(), 3)
    assert mask.shape == (math.ceil(scale) * height, math.ceil(scale) * width)
    assert int(mask.sum()) == int(scale * height) * int(scale * width)


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf"), 0.5])
def test_invalid_scale_rejected(scale: float) -> None:
    """Reject nonpositive, nonfinite and shrinking factors before upsampling.

    Args:
        scale (float): Invalid factor passed to the upsampler.
    """
    model = MetaSRRDN(channels=8, growth_channels=4, num_rdb=1, num_rb=1)
    with pytest.raises(ValueError, match="Scale"):
        model(torch.rand(1, 3, 9, 11), scale)
