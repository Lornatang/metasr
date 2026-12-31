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

_CHUNK_TOKENS = 32768


class _ResidualBlock(nn.Module):
    """Concatenate one convolution and activation with the incoming features."""

    def __init__(self, channels: int, growth_channels: int) -> None:
        """Build one dense residual branch.

        Args:
            channels (int): Number of incoming feature channels.
            growth_channels (int): Number of channels appended by this branch.
        """
        super().__init__()
        self.rb = nn.Sequential(nn.Conv2d(channels, growth_channels, (3, 3), stride=(1, 1), padding=(1, 1)), nn.ReLU(True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Append the convolution output to the input features.

        Args:
            x (torch.Tensor): NCHW features from the previous branch.

        Returns:
            torch.Tensor: Channels concatenated along the channel axis.
        """
        return torch.cat([x, self.rb(x)], 1)


class _ResidualDenseBlock(nn.Module):
    """Apply local dense fusion before adding the block input."""

    def __init__(self, channels: int, growth_channels: int, layers: int) -> None:
        """Build dense residual branches and the 1x1 local fusion.

        Args:
            channels (int): Base feature width.
            growth_channels (int): Growth appended by each branch.
            layers (int): Number of dense residual branches.
        """
        super().__init__()
        self.rdb = nn.Sequential(*(_ResidualBlock(channels + index * growth_channels, growth_channels) for index in range(layers)))
        self.local_feature_fusion = nn.Conv2d(channels + layers * growth_channels, channels, (1, 1), stride=(1, 1), padding=(0, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse concatenated dense features and add the block input.

        Args:
            x (torch.Tensor): NCHW features with channels channels.

        Returns:
            torch.Tensor: Residual dense block output.
        """
        return self.local_feature_fusion(self.rdb(x)) + x


class _PosToWeight(nn.Module):
    """Predict the 3x3 meta-upscale filter at one output coordinate."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Build the coordinate-to-filter MLP.

        Args:
            in_channels (int): Number of input feature channels.
            out_channels (int): Number of output image channels.
        """
        super().__init__()
        self.pos_to_weight = nn.Sequential(nn.Linear(3, 256), nn.ReLU(True), nn.Linear(256, 3 * 3 * in_channels * out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict filter weights from scale and coordinate offsets.

        Args:
            x (torch.Tensor): Tensor of shape (N, 3) holding reciprocal scale and offsets.

        Returns:
            torch.Tensor: Flattened filter weights of shape (N, 27 * in * out).
        """
        return self.pos_to_weight(x)


class MetaSRRDN(nn.Module):
    """Reconstruct RGB images at an arbitrary isotropic scale with MetaSR_RDN.

    The learned color transforms and upsampling filters are included in exported weights.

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
            in_channels (int): Number of RGB input channels.
            out_channels (int): Number of RGB output channels.
            channels (int): Width of the shared low-resolution features.
            growth_channels (int): Features appended by each dense residual branch.
            num_rdb (int): Number of residual dense blocks in the trunk.
            num_rb (int): Number of residual blocks inside each dense block.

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
        self.conv1 = nn.Conv2d(in_channels, channels, (3, 3), stride=(1, 1), padding=(1, 1))
        self.conv2 = nn.Conv2d(channels, channels, (3, 3), stride=(1, 1), padding=(1, 1))
        self.trunk = nn.Sequential(*(_ResidualDenseBlock(channels, growth_channels, num_rb) for _ in range(num_rdb)))
        self.global_feature_fusion = nn.Sequential(
            nn.Conv2d(num_rdb * channels, channels, (1, 1), stride=(1, 1), padding=(0, 0)),
            nn.Conv2d(channels, channels, (3, 3), stride=(1, 1), padding=(1, 1)),
        )
        self.pos_to_weight = _PosToWeight(channels, out_channels)

    def forward(self, x: torch.Tensor, scale: float, *, clamp: bool = True) -> torch.Tensor:
        """Upsample a batch of RGB images by one isotropic factor.

        Args:
            x (torch.Tensor): NCHW RGB batch in [0, 1].
            scale (float): Finite magnification factor of at least one.
            clamp (bool): Clip predictions to [0, 1] for inference. Disable for pixel loss.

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
            x (torch.Tensor): NCHW RGB batch in [0, 1].
            scale (float): Isotropic magnification factor.
            clamp (bool): Whether to clip the assembled image.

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

        pos_grid = pos_matrix.view(height * grid, width * grid, 3)
        outputs = out.new_empty((x.size(0), self.out_channels, grid * height, grid * width))
        padded = F.pad(out, (1, 1, 1, 1)).unsqueeze(1).expand(-1, grid * grid, -1, -1, -1)
        rows_per_chunk = max(1, _CHUNK_TOKENS // (grid * grid * width))
        for row_start in range(0, height, rows_per_chunk):
            row_end = min(height, row_start + rows_per_chunk)
            pos_block = pos_grid[row_start * grid : row_end * grid].reshape(-1, 3)
            # Coordinates repeat across phases, so evaluate the filter MLP once per unique position.
            unique_pos, inverse = torch.unique(pos_block, dim=0, return_inverse=True)
            unique_weights = self.pos_to_weight(unique_pos).view(-1, 9 * out.size(1), self.out_channels)
            weights = unique_weights.index_select(0, inverse)
            patch = padded[:, :, :, row_start : row_end + 2, :].reshape(-1, out.size(1), row_end - row_start + 2, width + 2)
            cols = F.unfold(patch, (3, 3))
            cols = cols.view(x.size(0), grid, grid, cols.size(1), row_end - row_start, width)
            cols = cols.permute(0, 4, 1, 5, 2, 3).contiguous().view(x.size(0), -1, cols.size(3))
            prediction = torch.matmul(cols.unsqueeze(2), weights.unsqueeze(0)).squeeze(2)
            prediction = prediction.view(x.size(0), row_end - row_start, grid, width, grid, self.out_channels)
            outputs[:, :, row_start * grid : row_end * grid] = prediction.permute(0, 5, 1, 2, 3, 4).reshape(
                x.size(0),
                self.out_channels,
                (row_end - row_start) * grid,
                width * grid,
            )
        outputs = self.add_mean(outputs).div_(255.0)
        if clamp:
            outputs = outputs.clamp_(0.0, 1.0)
        return torch.masked_select(outputs, mask).contiguous().view(x.size(0), self.out_channels, output_height, output_width)


def _axis_offsets(length: int, output: int, scale: float, grid: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fractional coordinates and validity masks for one spatial axis.

    Args:
        length (int): Low-resolution axis length.
        output (int): Low-resolution axis length multiplied by the scale and truncated.
        scale (float): Magnification factor.
        grid (int): Number of slots per low-resolution pixel, ceil(scale).
        device (torch.device): Device on which to allocate the tensors.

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
        lr_height (int): Low-resolution height in pixels.
        lr_width (int): Low-resolution width in pixels.
        scale (float): Isotropic magnification factor of at least one.
        device (torch.device | None): Optional allocation device. Defaults to CPU.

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
    height_offset, height_mask = _axis_offsets(lr_height, output_height, scale, grid=grid, device=output_device)
    width_offset, width_mask = _axis_offsets(lr_width, output_width, scale, grid=grid, device=output_device)
    rows, columns = lr_height * grid, lr_width * grid
    height_grid = height_offset.reshape(rows, 1).expand(rows, columns)
    width_grid = width_offset.reshape(1, columns).expand(rows, columns)
    mask = height_mask.reshape(rows, 1).expand(rows, columns) + width_mask.reshape(1, columns).expand(rows, columns) == 2
    scale_column = torch.full((1, rows * columns, 1), 1.0 / scale, dtype=torch.float32, device=output_device)
    coordinates = torch.stack((height_grid, width_grid), dim=-1).reshape(1, rows * columns, 2)
    return torch.cat((scale_column, coordinates), dim=2), mask
