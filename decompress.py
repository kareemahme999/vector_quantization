"""Image decompression with block vector quantization."""

import math
from pathlib import Path

import numpy as np
from PIL import Image

from vq_common import read_codebook, unpack_indices


def decompress(codebook_path: Path, stream_path: Path, output_path: Path) -> None:
    if output_path.resolve() in (codebook_path.resolve(), stream_path.resolve()):
        raise ValueError("The output image must not overwrite an input file.")
    metadata = read_codebook(codebook_path)
    fields = (
        "width",
        "height",
        "block_width",
        "block_height",
        "padded_width",
        "padded_height",
        "columns_of_blocks",
        "rows_of_blocks",
        "codebook_size",
    )
    try:
        values = {key: metadata[key] for key in fields}
        mode = metadata["mode"]
        codebook = np.asarray(metadata["codebook"], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Codebook is missing valid required fields.") from error

    if any(type(value) is not int or value < 1 for value in values.values()):
        raise ValueError("Codebook dimensions and size must be positive integers.")
    width, height = values["width"], values["height"]
    block_width, block_height = values["block_width"], values["block_height"]
    padded_width, padded_height = values["padded_width"], values["padded_height"]
    columns, rows, size = (
        values["columns_of_blocks"],
        values["rows_of_blocks"],
        values["codebook_size"],
    )
    if mode not in ("L", "RGB", "RGBA"):
        raise ValueError(f"Unsupported image mode in codebook: {mode!r}.")
    channels = {"L": 1, "RGB": 3, "RGBA": 4}[mode]
    if (
        padded_width != columns * block_width
        or padded_height != rows * block_height
        or width > padded_width
        or height > padded_height
        or codebook.shape != (size, block_width * block_height * channels)
        or not np.all(np.isfinite(codebook))
        or np.any((codebook < 0) | (codebook > 255))
    ):
        raise ValueError("Codebook dimensions or vector values are inconsistent.")

    bits = math.ceil(math.log2(size))
    indices = unpack_indices(stream_path.read_bytes(), columns * rows, bits, size)
    vectors = np.rint(codebook[indices]).clip(0, 255).astype(np.uint8)
    blocks = vectors.reshape(rows, columns, block_height, block_width, channels)
    pixels = blocks.transpose(0, 2, 1, 3, 4).reshape(
        padded_height, padded_width, channels
    )[:height, :width]
    if mode == "L":
        pixels = pixels[:, :, 0]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, mode=mode).save(output_path)
