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
from functools import lru_cache
from typing import TypedDict

import torch
from torch.nn import functional as F


class EvaluationResult(TypedDict):
    """Report image counts and quality metrics for one model.

    Attributes:
        datasets (dict[str, dict[str, float]]): Sample count and per-image score
            averages keyed by dataset name.
        mean (dict[str, float]): Equally weighted dataset means for each quality metric.
    """

    datasets: dict[str, dict[str, float]]
    mean: dict[str, float]


@lru_cache(maxsize=8)
def _build_gaussian_kernel(device: torch.device) -> torch.Tensor:
    """Build one axis of the separable 11 by 11 SSIM window.

    Args:
        device (torch.device): Device on which to reuse the double-precision kernel.

    Returns:
        torch.Tensor: A normalized Gaussian row with standard deviation 1.5.
    """
    offsets = torch.arange(-5, 6, dtype=torch.float64)
    weights = torch.exp(-offsets.square() / (2 * 1.5**2))
    return (weights / weights.sum()).to(device)


def compute_psnr_ssim(
    sr: torch.Tensor,
    gt: torch.Tensor,
    border: tuple[int, int],
    y_only: bool = True,
    *,
    paper: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shave horizontal and vertical borders independently, then score per image.

    Args:
        sr (torch.Tensor): FP32 NCHW outputs in [0, 1].
        gt (torch.Tensor): Matching HR reference tensors.
        border (tuple[int, int]): Number of pixels removed from each side in width, height order.
        y_only (bool): Use luminance instead of RGB.
        paper (bool): Quantize predictions and use the reference code's luma coefficients.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Per-image PSNR and SSIM vectors.
    """
    if sr.shape != gt.shape or sr.ndim != 4 or sr.size(1) != 3:
        raise ValueError("Expected matching batches of RGB images")
    w, h = border
    if min(w, h) < 0 or sr.size(-2) < 2 * h + 11 or sr.size(-1) < 2 * w + 11:
        raise ValueError("SSIM requires at least 11x11 pixels after cropping")
    sr, gt = (im[..., h : im.size(-2) - h, w : im.size(-1) - w] for im in (sr, gt))
    if paper:
        sr = sr.mul(255).round().div_(255)
    if y_only:
        weights = sr.new_tensor([65.738, 129.057, 25.064]) * (255 / 256) if paper else sr.new_tensor([65.481, 128.553, 24.966])
        sr, gt = (((im.permute(0, 2, 3, 1) @ weights[:, None]).permute(0, 3, 1, 2) + 16) / 255 for im in (sr, gt))
    x, y = sr.double() * 255, gt.double() * 255
    mse = ((x - y).square() + 1e-8).mean((1, 2, 3))
    psnr = 10 * torch.log10(255.0**2 / mse)
    channels = x.size(1)
    horizontal = _build_gaussian_kernel(x.device).expand(channels, 1, 1, 11)
    vertical = horizontal.transpose(2, 3)

    # Smooth all five moments together with one horizontal and one vertical convolution.
    moments = torch.cat((x, y, x.square(), y.square(), x * y))
    rows = F.conv2d(moments, horizontal, groups=channels)
    del moments
    mx, my, xx, yy, xy = F.conv2d(rows, vertical, groups=channels).chunk(5)
    del rows
    vx = (xx - mx.square()).clamp_min(0)
    vy = (yy - my.square()).clamp_min(0)
    covariance = xy - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    luminance = (2 * mx * my + c1) / (mx.square() + my.square() + c1)
    contrast = (2 * covariance + c2) / (vx + vy + c2)
    return psnr, (luminance * contrast).mean((1, 2, 3))
