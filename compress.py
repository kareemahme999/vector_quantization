"""Image compression with block vector quantization."""

import json
import math
from pathlib import Path

import numpy as np

from vq_common import (
    FORMAT_NAME,
    FORMAT_VERSION,
    image_array,
    make_vectors,
    nearest_indices,
    pack_indices,
    train_codebook,
)


def compress(
    image_path: Path,
    codebook_path: Path,
    stream_path: Path,
    block_height: int,
    block_width: int,
    codebook_size: int,
) -> tuple[float, int, int]:
    if block_height < 1 or block_width < 1 or codebook_size < 1:
        raise ValueError("Block dimensions and codebook size must be positive.")
    if codebook_path.resolve() == stream_path.resolve():
        raise ValueError("The codebook and bitstream paths must be different.")
    if image_path.resolve() in (codebook_path.resolve(), stream_path.resolve()):
        raise ValueError("Output files must not overwrite the input image.")

    pixels, mode = image_array(image_path)
    vectors, padded_height, padded_width = make_vectors(
        pixels, block_height, block_width
    )
    if codebook_size > len(vectors):
        raise ValueError(
            f"Codebook size ({codebook_size}) cannot exceed image blocks "
            f"({len(vectors)})."
        )

    codebook = train_codebook(vectors, codebook_size)
    indices = nearest_indices(vectors, codebook)
    stream = pack_indices(indices, math.ceil(math.log2(codebook_size)))
    metadata = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "width": int(pixels.shape[1]),
        "height": int(pixels.shape[0]),
        "mode": mode,
        "block_width": block_width,
        "block_height": block_height,
        "padded_width": padded_width,
        "padded_height": padded_height,
        "columns_of_blocks": padded_width // block_width,
        "rows_of_blocks": padded_height // block_height,
        "codebook_size": codebook_size,
        "codebook": codebook.tolist(),
    }

    codebook_path.parent.mkdir(parents=True, exist_ok=True)
    stream_path.parent.mkdir(parents=True, exist_ok=True)
    codebook_path.write_text(json.dumps(metadata, separators=(",", ":")), encoding="utf-8")
    stream_path.write_bytes(stream)
    original_size = image_path.stat().st_size
    combined_size = codebook_path.stat().st_size + stream_path.stat().st_size
    return original_size / combined_size, original_size, combined_size
