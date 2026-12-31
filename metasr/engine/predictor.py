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
from fractions import Fraction
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from metasr.config import validate_scale
from metasr.utils.checkpoint import load_model
from metasr.utils.files import WEIGHTS
from metasr.utils.image import bgr_to_tensor, save_image, tensor_to_bgr

from .runtime import select_device

IMAGE_SUFFIXES = {".bmp", ".png", ".jpeg", ".jpg", ".tiff", ".tif", ".webp", ".ppm", ".pgm", ".jp2"}


class Predictor:
    """Reuse a model for OpenCV arrays, single files and image folders.

    Attributes:
        model (torch.nn.Module): Model in evaluation mode.
        device (torch.device): Device used for inference.
        scale (float): Isotropic magnification factor.
        batch_size (int): Maximum number of folder images considered for one batch.
        tile_size (int | None): Tile side length in input pixels, or None for full images.
        tile_overlap (int): Number of context pixels included on each tile edge.
    """

    def __init__(
        self,
        weights: str | Path = WEIGHTS,
        device: str = "auto",
        *,
        scale: float = 4.0,
        batch_size: int = 1,
        tile_size: int | None = None,
        tile_overlap: int | None = None,
    ) -> None:
        """Load the network once for files, folders and OpenCV arrays.

        Args:
            weights (str | Path): Published weights or a standalone trained model.
            device (str): CPU, CUDA or automatic selection.
            scale (float): Isotropic magnification factor of at least one.
            batch_size (int): Maximum number of folder images per batch.
            tile_size (int | None): Size of each tile's central LR region.
            tile_overlap (int | None): Context on each side in LR pixels.
        """
        validate_scale(scale)
        self.scale = scale
        self.weights = Path(weights)
        if type(batch_size) is not int or batch_size < 1 or (tile_size is not None and (type(tile_size) is not int or tile_size < 1)):
            raise ValueError("batch_size and tile_size must be positive integers")
        if tile_overlap is not None and (tile_size is None or type(tile_overlap) is not int or tile_overlap < 0):
            raise ValueError("tile_overlap requires tile_size and a non-negative integer")
        self.batch_size = batch_size
        self.tile_size = tile_size
        self.device = select_device(device)
        self.model = load_model(self.weights, self.device)
        self.tile_overlap = tile_overlap if tile_overlap is not None else 32
        if self.device.type == "cuda":
            torch.nn.utils.convert_conv2d_weight_memory_format(self.model, torch.channels_last)

    def __call__(self, image: np.ndarray | Path) -> np.ndarray:
        """Upscale a uint8 BGR image, optionally stitching aligned tiles.

        Args:
            image (np.ndarray | Path): One 8-bit HWC BGR image or a path to decode.

        Returns:
            np.ndarray: Upscaled uint8 BGR image, with tiled regions stitched when enabled.
        """
        tensor = bgr_to_tensor(image)
        height, width = tensor.shape[-2:]
        size, margin = self.tile_size, self.tile_overlap
        if size is None or max(height, width) <= size:
            return self._predict_batch([tensor])[0]

        ratio = Fraction(str(self.scale))
        denominator = ratio.denominator
        # Align tile origins to the scale lattice so HR coordinates stitch without rescaling.
        step = max(denominator, size // denominator * denominator)
        total_height, total_width = int(self.scale * height), int(self.scale * width)
        result = np.empty((total_height, total_width, 3), dtype=np.uint8)
        for y in range(0, height, step):
            bottom = min(height, y + step)
            top = max(0, y - margin) // denominator * denominator
            extended_bottom = min(height, bottom + margin)
            if bottom < height and extended_bottom <= bottom:
                extended_bottom = min(height, bottom + 1)
            for x in range(0, width, step):
                right = min(width, x + step)
                left = max(0, x - margin) // denominator * denominator
                extended_right = min(width, right + margin)
                if right < width and extended_right <= right:
                    extended_right = min(width, right + 1)
                patch = tensor[:, top:extended_bottom, left:extended_right]
                tile = self._predict_batch([patch])[0]
                y0 = ratio.numerator * y // denominator
                y1 = total_height if bottom == height else ratio.numerator * bottom // denominator
                x0 = ratio.numerator * x // denominator
                x1 = total_width if right == width else ratio.numerator * right // denominator
                tile_y = ratio.numerator * top // denominator
                tile_x = ratio.numerator * left // denominator
                offset_y, offset_x = y0 - tile_y, x0 - tile_x
                tile_height, tile_width = min(y1 - y0, tile.shape[0] - offset_y), min(x1 - x0, tile.shape[1] - offset_x)
                if tile_height != y1 - y0 or tile_width != x1 - x0:
                    raise RuntimeError("Tiled prediction did not cover the aligned output region")
                result[y0:y1, x0:x1] = tile[offset_y : offset_y + tile_height, offset_x : offset_x + tile_width]
        return result

    def predict(self, source: str | Path, output: str | Path) -> None:
        """Upscale one file or a folder of images.

        Args:
            source (str | Path): Input file or directory.
            output (str | Path): Output file or corresponding directory.

        Raises:
            ValueError: If the source and output resolve to the same path, the input
                folder contains no supported files or an image cannot be read.
            OSError: If the output cannot be written.
        """
        source, output = Path(source), Path(output)
        if output.resolve() in {source.resolve(), self.weights.resolve()}:
            raise ValueError("Output cannot overwrite an input")
        if not source.is_dir():
            save_image(output, self(source))
            return

        paths = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"Image directory is empty: {source}")
        if self.tile_size is not None or self.batch_size == 1:
            for path in paths:
                save_image(Path(output, path.name), self(path))
            return

        for batch in batched(paths, self.batch_size, strict=False):
            groups: dict[torch.Size, list[tuple[Path, torch.Tensor]]] = {}
            for path in batch:
                tensor = bgr_to_tensor(path)
                groups.setdefault(tensor.shape, []).append((path, tensor))
            for group in groups.values():
                outputs = self._predict_batch([tensor for _, tensor in group])
                for (path, _), result in zip(group, outputs, strict=True):
                    save_image(Path(output, path.name), result)

    @torch.inference_mode()
    def _predict_batch(self, images: list[torch.Tensor]) -> list[np.ndarray]:
        """Run matching shapes together and convert predictions to uint8 BGR arrays.

        Args:
            images (list[torch.Tensor]): Equal-size CHW RGB inputs in [0, 1].

        Returns:
            list[np.ndarray]: Decoded uint8 BGR predictions matching the input order.
        """
        batch = torch.stack(images).to(self.device)
        if self.device.type == "cuda":
            batch = batch.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            output = self.model(batch, self.scale)
        return [tensor_to_bgr(image.float()) for image in output]
