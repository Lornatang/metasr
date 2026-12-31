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
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from metasr.utils.image import bgr_to_tensor, save_image, tensor_to_bgr


def test_bgr_file_and_array_round_trip(tmp_path: Path) -> None:
    """Keep RGB model inputs and OpenCV BGR outputs consistent.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
    """
    image = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(12, 8, 3)
    path = tmp_path / "nested" / "image.png"
    save_image(path, image)
    tensor = bgr_to_tensor(path)
    assert tensor.shape == (3, 12, 8)
    torch.testing.assert_close(tensor, bgr_to_tensor(image), rtol=0, atol=0)
    np.testing.assert_array_equal(tensor_to_bgr(tensor), cv2.imread(str(path)))


@pytest.mark.parametrize("image", [np.zeros((5, 7), np.uint8), np.zeros((5, 7, 3), np.float32)])
def test_reject_invalid_bgr_arrays(image: np.ndarray) -> None:
    """Reject grayscale and floating point inputs before inference.

    Args:
        image (np.ndarray): Array with an unsupported dtype or channel count.
    """
    with pytest.raises(ValueError, match="BGR"):
        bgr_to_tensor(image)


def test_fractional_pair_crop_and_antialiasing() -> None:
    """Crop each dimension on the reference lattice and keep even LR sides."""
    from metasr.utils.image import benchmark_pair, bicubic_downsample

    gt = torch.arange(3 * 111 * 157).reshape(3, 111, 157).remainder(2).float()
    lr, target = benchmark_pair(gt, 3.05, 1.6)
    assert lr.shape == (3, 60, 40)
    assert target.shape == (3, 96, 122)
    assert target.equal(gt[:, :96, :122])
    assert lr[:, 5:-5, 5:-5].sub(0.5).abs().max() < 0.01
    assert ((lr * 255).round() == lr * 255).all()
    assert bicubic_downsample(torch.ones(2, 3, 51, 83), 20, 31).eq(1).all()


def test_bicubic_matches_integer_kernel() -> None:
    """Check the cubic weights and reflected boundaries on a fixed impulse."""
    from metasr.utils.image import bicubic_downsample

    image = torch.zeros(1, 3, 8, 10)
    image[..., 0] = 1
    output = bicubic_downsample(image, 4, 5)
    # Keys weights at the first reflected pixel are 111/256 and 29/256.
    assert output[0, 0, 0].mul(255).tolist() == [139, 0, 0, 0, 0]
