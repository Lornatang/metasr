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

import torch
from torch import nn
from torch.nn import functional as F

from metasr.config import validate_scale


class _ResidualBlock(nn.Module):
    """Concatenate one convolution and activation with the incoming features."""

    def __init__(self, channels: int, growth_channels: int) -> None:
        """Build one dense residual branch.

        Args:
            channels: Number of incoming feature channels.
            growth_channels: Number of channels appended by this branch.
        """
        super().__init__()
        self.rb = nn.Sequential(
            nn.Conv2d(channels, growth_channels, (3, 3), (1, 1), (1, 1)),
            nn.ReLU(True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Append the convolution output to the input features.

        Args:
            x: NCHW features from the previous branch.

        Returns:
            torch.Tensor: Channels concatenated along the channel axis.
        """
        return torch.cat([x, self.rb(x)], 1)


class _ResidualDenseBlock(nn.Module):
    """Apply local dense fusion before adding the block input."""

    def __init__(self, channels: int, growth_channels: int, layers: int) -> None:
        """Build dense residual branches and the 1x1 local fusion.

        Args:
            channels: Base feature width.
            growth_channels: Growth appended by each branch.
            layers: Number of dense residual branches.
        """
        super().__init__()
        self.rdb = nn.Sequential(*(_ResidualBlock(channels + index * growth_channels, growth_channels) for index in range(layers)))
        self.local_feature_fusion = nn.Conv2d(channels + layers * growth_channels, channels, (1, 1), (1, 1), (0, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse concatenated dense features and add the block input.

        Args:
            x: NCHW features with channels channels.

        Returns:
            torch.Tensor: Residual dense block output.
        """
        return self.local_feature_fusion(self.rdb(x)) + x


class _PosToWeight(nn.Module):
    """Predict the 3x3 meta-upscale filter at one output coordinate."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Build the coordinate-to-filter MLP.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output image channels.
        """
        super().__init__()
        self.pos_to_weight = nn.Sequential(
            nn.Linear(3, 256),
            nn.ReLU(True),
            nn.Linear(256, 3 * 3 * in_channels * out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict filter weights from scale and coordinate offsets.

        Args:
            x: Tensor of shape (N, 3) holding reciprocal scale and offsets.

        Returns:
            torch.Tensor: Flattened filter weights of shape (N, 27 * in * out).
        """
        return self.pos_to_weight(x)


def _axis_offsets(length: int, output: int, scale: float, grid: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fractional coordinates and validity masks for one spatial axis.

    Args:
        length: Low-resolution axis length.
        output: Low-resolution axis length multiplied by the scale and truncated.
        scale: Magnification factor.
        grid: Number of slots per low-resolution pixel, ceil(scale).
        device: Device on which to allocate the tensors.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Offsets and validity masks of shape (length, grid).
    """
    coordinates = torch.arange(output, device=device, dtype=torch.float32).mul(1.0 / scale)
    floors = coordinates.floor()
    indices = floors.long()
    fractions = coordinates - floors
    counts = torch.bincount(indices, minlength=length)
    first = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
    slots = torch.arange(output, device=device) - first[indices]
    offsets = torch.ones(length, grid, dtype=torch.float32, device=device)
    mask = torch.zeros(length, grid, dtype=torch.float32, device=device)
    offsets[indices, slots] = fractions
    mask[indices, slots] = 1.0
    return offsets, mask


def weight_prediction_matrix(lr_height: int, lr_width: int, scale: float, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the Meta-Upscale coordinate matrix and valid output mask.

    This vectorized form preserves the row-major layout of the original
    implementation: [1, ceil(scale)**2 * H * W, 3] and
    [ceil(scale) * H, ceil(scale) * W].

    Args:
        lr_height: Low-resolution height in pixels.
        lr_width: Low-resolution width in pixels.
        scale: Isotropic magnification factor of at least one.
        device: Optional allocation device. Defaults to CPU.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Float32 coordinate features and a
            Boolean mask selecting positions inside the target image.

    Raises:
        ValueError: If a dimension is not positive or the scale is invalid.
    """
    validate_scale(scale)
    if type(lr_height) is not int or lr_height < 1 or type(lr_width) is not int or lr_width < 1:
        raise ValueError("Expected positive integer image dimensions")
    output_height, output_width = int(scale * lr_height), int(scale * lr_width)
    if output_height < 1 or output_width < 1:
        raise ValueError("Scale factor produces an empty image")
    grid = math.ceil(scale)
    output_device = device or torch.device("cpu")
    height_offset, height_mask = _axis_offsets(lr_height, output_height, scale, grid, output_device)
    width_offset, width_mask = _axis_offsets(lr_width, output_width, scale, grid, output_device)
    rows, columns = lr_height * grid, lr_width * grid
    height_grid = height_offset.reshape(rows, 1).expand(rows, columns)
    width_grid = width_offset.reshape(1, columns).expand(rows, columns)
    mask = height_mask.reshape(rows, 1).expand(rows, columns) + width_mask.reshape(1, columns).expand(rows, columns) == 2
    scale_column = torch.full((1, rows * columns, 1), 1.0 / scale, dtype=torch.float32, device=output_device)
    coordinates = torch.stack((height_grid, width_grid), dim=-1).reshape(1, rows * columns, 2)
    return torch.cat((scale_column, coordinates), dim=2), mask


class MetaSRRDN(nn.Module):
    """Reconstruct RGB images at an arbitrary isotropic scale with MetaSR_RDN.

    The state-dict namespaces match the published MetaSR_RDN checkpoint.

    Attributes:
        architecture (dict[str, int]): Network dimensions saved with exported weights.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        channels: int = 64,
        growth_channels: int = 64,
        num_rdb: int = 16,
        num_rb: int = 8,
    ) -> None:
        """Register the RDN trunk and the meta-upsampling head.

        Args:
            in_channels: Number of RGB input channels.
            out_channels: Number of RGB output channels.
            channels: Width of the shared low-resolution features.
            growth_channels: Features appended by each dense residual branch.
            num_rdb: Number of residual dense blocks in the trunk.
            num_rb: Number of residual blocks inside each dense block.

        Raises:
            ValueError: If a channel width or block count is not positive.
        """
        super().__init__()
        for name, value in dict(
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            growth_channels=growth_channels,
            num_rdb=num_rdb,
            num_rb=num_rb,
        ).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.architecture = dict(
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            growth_channels=growth_channels,
            num_rdb=num_rdb,
            num_rb=num_rb,
        )
        self.out_channels = out_channels
        self.num_rdb = num_rdb
        self.sub_mean = nn.Conv2d(in_channels, in_channels, 1)
        self.add_mean = nn.Conv2d(out_channels, out_channels, 1)
        assert self.sub_mean.bias is not None and self.add_mean.bias is not None
        with torch.no_grad():
            self.sub_mean.weight.copy_(torch.eye(in_channels).view(in_channels, in_channels, 1, 1))
            self.add_mean.weight.copy_(torch.eye(out_channels).view(out_channels, out_channels, 1, 1))
            self.sub_mean.bias.zero_()
            self.add_mean.bias.zero_()
            if in_channels == out_channels == 3:
                bias = torch.tensor([0.4488, 0.4371, 0.4040]) * 255.0
                self.sub_mean.bias.copy_(-bias)
                self.add_mean.bias.copy_(bias)
        self.conv1 = nn.Conv2d(in_channels, channels, (3, 3), (1, 1), (1, 1))
        self.conv2 = nn.Conv2d(channels, channels, (3, 3), (1, 1), (1, 1))
        self.trunk = nn.Sequential(*(_ResidualDenseBlock(channels, growth_channels, num_rb) for _ in range(num_rdb)))
        self.global_feature_fusion = nn.Sequential(
            nn.Conv2d(num_rdb * channels, channels, (1, 1), (1, 1), (0, 0)),
            nn.Conv2d(channels, channels, (3, 3), (1, 1), (1, 1)),
        )
        self.pos_to_weight = _PosToWeight(channels, out_channels)

    def forward(self, x: torch.Tensor, scale: float, *, clamp: bool = True) -> torch.Tensor:
        """Upsample a batch of RGB images by one isotropic factor.

        Args:
            x: NCHW RGB batch in [0, 1].
            scale: Finite magnification factor of at least one.
            clamp: Clip predictions to [0, 1] for inference. Disable for pixel loss.

        Returns:
            torch.Tensor: NCHW RGB predictions with each spatial axis equal to
                int(scale * length).

        Raises:
            ValueError: If the input shape or scale cannot produce a valid image.
        """
        return self._forward_impl(x, scale, clamp=clamp)

    def _forward_impl(self, x: torch.Tensor, scale: float, *, clamp: bool = True) -> torch.Tensor:
        """Apply the RDN trunk and meta-upsampling projection.

        Args:
            x: NCHW RGB batch in [0, 1].
            scale: Isotropic magnification factor.
            clamp: Whether to clip the assembled image.

        Returns:
            torch.Tensor: NCHW RGB predictions.
        """
        validate_scale(scale)
        if x.ndim != 4 or x.size(1) != self.architecture["in_channels"] or min(x.shape[-2:]) < 1:
            raise ValueError("Expected an NCHW batch with the configured channel count")
        height, width = x.size(-2), x.size(-1)
        output_height, output_width = int(scale * height), int(scale * width)
        if output_height < 1 or output_width < 1:
            raise ValueError("Scale factor produces an empty image")
        grid = math.ceil(scale)
        pos_matrix, mask = weight_prediction_matrix(height, width, scale, device=x.device)

        out1 = self.conv1(self.sub_mean(x * 255.0))
        out = self.conv2(out1)
        features = []
        for index in range(self.num_rdb):
            out = self.trunk[index](out)
            features.append(out)
        out = self.global_feature_fusion(torch.cat(features, 1)) + out1

        pos_matrix = pos_matrix.view(pos_matrix.size(1), -1)
        local_weight = self.pos_to_weight(pos_matrix)
        repeat_out = _repeat(out, grid)
        cols = F.unfold(repeat_out, (3, 3), padding=1)
        cols = cols.contiguous().view(cols.size(0) // grid**2, grid**2, cols.size(1), cols.size(2), 1).permute(0, 1, 3, 4, 2).contiguous()
        local_weight = (
            local_weight.contiguous()
            .view(height, grid, width, grid, -1, self.out_channels)
            .permute(1, 3, 0, 2, 4, 5)
            .contiguous()
            .view(grid**2, height * width, -1, self.out_channels)
        )
        outputs = torch.matmul(cols, local_weight).permute(0, 1, 4, 2, 3)
        outputs = outputs.contiguous().view(x.size(0), grid, grid, self.out_channels, height, width).permute(0, 3, 4, 1, 5, 2)
        outputs = outputs.contiguous().view(x.size(0), self.out_channels, grid * height, grid * width)
        outputs = self.add_mean(outputs).div_(255.0)
        if clamp:
            outputs = outputs.clamp_(0.0, 1.0)
        return torch.masked_select(outputs, mask).contiguous().view(x.size(0), self.out_channels, output_height, output_width)


def _repeat(x: torch.Tensor, grid: int) -> torch.Tensor:
    """Repeat each low-resolution feature into a grid-by-grid block.

    Args:
        x: NCHW low-resolution features.
        grid: Integer ceiling of the magnification factor.

    Returns:
        torch.Tensor: Repeated features ordered as batch then row and column phase.
    """
    batch_size, channels, height, width = x.size()
    out = x.view(batch_size, channels, height, 1, width, 1)
    out = torch.cat([out] * grid, 3)
    out = torch.cat([out] * grid, 5).permute(0, 3, 5, 1, 2, 4)
    return out.contiguous().view(-1, channels, height, width)
