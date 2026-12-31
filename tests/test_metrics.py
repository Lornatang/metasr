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

from metasr.metrics.quality import compute_psnr_ssim


@pytest.mark.parametrize("y_only", [True, False])
def test_metrics_crop_and_color(y_only: bool) -> None:
    """Check border exclusion and the original BT.601 coefficients.

    Args:
        y_only (bool): Whether to measure the luminance channel only.
    """
    gt = torch.zeros(2, 3, 15, 17)
    sr = gt.clone()
    sr[0, :, :2] = 1
    sr[1, 0] = 1
    psnr, ssim = compute_psnr_ssim(sr, gt, (2, 2), y_only=y_only)
    mse = 65.481**2 if y_only else 255**2 / 3
    assert psnr.tolist() == pytest.approx([10 * math.log10(255**2 / (1e-8 + value)) for value in (0, mse)])
    assert ssim[0] == 1 and ssim[1] < 1


def test_metrics_validate_window() -> None:
    """Reject images smaller than the SSIM window after shaving."""
    image = torch.zeros(1, 3, 14, 15)
    with pytest.raises(ValueError, match="SSIM"):
        compute_psnr_ssim(image, image, (2, 2))


def test_asymmetric_border() -> None:
    """Crop ceil(width) columns and ceil(height) rows independently."""
    gt = torch.zeros(1, 3, 21, 23)
    sr = gt.clone()
    sr[..., :2, :] = 1
    sr[..., :4] = 1
    assert compute_psnr_ssim(sr, gt, (4, 2))[1].item() == 1
    assert compute_psnr_ssim(sr, gt, (2, 4))[0].item() < 30


def test_paper_rounding_and_luma() -> None:
    """Check integer quantization before computing PSNR in the reference luma space."""
    gt = torch.zeros(1, 3, 24, 24)
    sr = gt.clone()
    sr[:, 0] = 10.6 / 255
    expected = 10 * math.log10(255**2 / ((11 * 65.738 / 256) ** 2 + 1e-8))
    value = compute_psnr_ssim(sr, gt, (2, 3), paper=True)[0].item()
    assert value == pytest.approx(expected, abs=1e-5)
