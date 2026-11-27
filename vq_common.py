"""Shared vector-quantization helpers."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

FORMAT_NAME = "vq-image"
FORMAT_VERSION = 1


def image_array(path: Path) -> tuple[np.ndarray, str]:
    with Image.open(path) as image:
        mode = (
            "L"
            if image.mode == "L"
            else "RGBA"
            if image.mode == "RGBA" or "transparency" in image.info
            else "RGB"
        )
        pixels = np.asarray(image.convert(mode), dtype=np.uint8)
    return pixels[:, :, np.newaxis] if pixels.ndim == 2 else pixels, mode


def make_vectors(
    pixels: np.ndarray, block_height: int, block_width: int
) -> tuple[np.ndarray, int, int]:
    height, width, channels = pixels.shape
    padded_height = math.ceil(height / block_height) * block_height
    padded_width = math.ceil(width / block_width) * block_width
    padded = np.pad(
        pixels,
        ((0, padded_height - height), (0, padded_width - width), (0, 0)),
        mode="edge",
    )
    vectors = (
        padded.reshape(
            padded_height // block_height,
            block_height,
            padded_width // block_width,
            block_width,
            channels,
        )
        .transpose(0, 2, 1, 3, 4)
        .reshape(-1, block_height * block_width * channels)
        .astype(np.float32)
    )
    return vectors, padded_height, padded_width


def nearest_indices(vectors: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    labels = np.empty(vectors.shape[0], dtype=np.int64)
    norms = np.sum(codebook * codebook, axis=1)
    for start in range(0, len(vectors), 4096):
        batch = vectors[start : start + 4096]
        distances = (
            np.sum(batch * batch, axis=1)[:, None]
            + norms[None, :]
            - 2 * batch @ codebook.T
        )
        labels[start : start + len(batch)] = np.argmin(distances, axis=1)
    return labels


def train_codebook(vectors: np.ndarray, size: int) -> np.ndarray:
    codebook = np.mean(vectors, axis=0, keepdims=True)
    while len(codebook) < size:
        labels = nearest_indices(vectors, codebook)
        errors = np.bincount(
            labels,
            weights=np.sum((vectors - codebook[labels]) ** 2, axis=1),
            minlength=len(codebook),
        )
        split = np.argsort(errors)[::-1][: min(len(codebook), size - len(codebook))]
        centers = []
        for index in split:
            members = vectors[labels == index]
            axis = int(np.argmax(np.var(members, axis=0)))
            delta = max(math.sqrt(float(np.var(members, axis=0)[axis])) * 0.1, 1e-3)
            codebook[index, axis] -= delta
            center = codebook[index].copy()
            center[axis] += 2 * delta
            centers.append(center)
        codebook = np.vstack((codebook, np.asarray(centers, dtype=np.float32)))

    for _ in range(30):
        labels = nearest_indices(vectors, codebook)
        updated = np.zeros_like(codebook)
        np.add.at(updated, labels, vectors)
        counts = np.bincount(labels, minlength=size)
        occupied = counts > 0
        updated[occupied] /= counts[occupied, None]
        updated[~occupied] = codebook[~occupied]
        if np.max(np.abs(updated - codebook)) < 1e-3:
            return updated
        codebook = updated
    return codebook


def pack_indices(indices: np.ndarray, bits: int) -> bytes:
    if not bits:
        return b""
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint8)
    values = ((indices[:, None] >> shifts) & 1).astype(np.uint8)
    return np.packbits(values.reshape(-1), bitorder="big").tobytes()


def unpack_indices(data: bytes, count: int, bits: int, size: int) -> np.ndarray:
    bit_count = count * bits
    expected_size = (bit_count + 7) // 8
    if len(data) != expected_size:
        raise ValueError(f"Bitstream has {len(data)} bytes; expected {expected_size}.")
    if not bits:
        return np.zeros(count, dtype=np.int64)
    values = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big")
    if np.any(values[bit_count:]):
        raise ValueError("Bitstream has non-zero padding bits.")
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint8)
    indices = np.sum(
        values[:bit_count].reshape(count, bits) << shifts, axis=1, dtype=np.int64
    )
    if np.any(indices >= size):
        raise ValueError("Bitstream contains an index outside the codebook.")
    return indices


def read_codebook(path: Path) -> dict[str, Any]:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read codebook JSON: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError("Codebook must be a JSON object.")
    if metadata.get("format") != FORMAT_NAME or metadata.get("version") != FORMAT_VERSION:
        raise ValueError("Unsupported codebook format or version.")
    return metadata
