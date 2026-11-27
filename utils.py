"""
utils.py - Helpers for the Vector Quantization project.

Contains:
  * image loading / padding / block splitting / block merging
  * Manhattan-distance nearest-codeword search
  * bit packing of indices (minimum bits per index)
  * binary (de)serialisation of codebook.bin and compressed.bin
  * small helpers (MSE, input parsing, optional image display)
"""

import os
import struct
import zlib

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------
# Constants / errors
# --------------------------------------------------------------------------
MODE_GRAY = 0
MODE_RGB = 1
MODE_NAMES = {MODE_GRAY: "grayscale", MODE_RGB: "RGB"}
MODE_CHANNELS = {MODE_GRAY: 1, MODE_RGB: 3}

MAX_CODEBOOK_SIZE = 65536

CODEBOOK_MAGIC = b"VQCB"
COMPRESSED_MAGIC = b"VQIM"
FORMAT_VERSION = 1

# codebook.bin header : magic, version, mode, block_h, block_w, K, crc32(payload)
CODEBOOK_HEADER = struct.Struct("<4sBBHHII")
# compressed.bin header: magic, version, mode, block_h, block_w, bits_per_index,
#                        K, orig_w, orig_h, padded_w, padded_h, crc32(payload)
COMPRESSED_HEADER = struct.Struct("<4sBBHHBIIIIII")


class VQError(Exception):
    """Raised for any user-facing error (bad input, corrupted file, ...)."""


# --------------------------------------------------------------------------
# Image I/O, padding and block handling
# --------------------------------------------------------------------------
def load_image(path):
    """Load an image as a uint8 array. Returns (array, mode).

    Grayscale images -> (H, W) array, MODE_GRAY.
    Everything else  -> (H, W, 3) array, MODE_RGB (alpha is dropped).
    """
    if not os.path.isfile(path):
        raise VQError(f"Image file not found: {path}")
    try:
        with Image.open(path) as img:
            img.load()
            if img.mode in ("L", "1", "LA"):
                arr = np.asarray(img.convert("L"), dtype=np.uint8)
                return arr, MODE_GRAY
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
            return arr, MODE_RGB
    except VQError:
        raise
    except Exception as exc:  # corrupted / unsupported file
        raise VQError(f"Could not read '{path}' as an image: {exc}")


def save_image(array, path):
    """Save a uint8 array (H,W) or (H,W,3) as an image file."""
    Image.fromarray(array).save(path)


def pad_image(arr, block_h, block_w):
    """Pad (replicating edge pixels) so both dimensions divide the block size."""
    h, w = arr.shape[:2]
    pad_h = (-h) % block_h
    pad_w = (-w) % block_w
    if pad_h == 0 and pad_w == 0:
        return arr
    widths = [(0, pad_h), (0, pad_w)] + [(0, 0)] * (arr.ndim - 2)
    return np.pad(arr, widths, mode="edge")


def image_to_blocks(arr, block_h, block_w):
    """Split a padded image into non-overlapping blocks, row-major order.

    Returns an (N, block_h*block_w*channels) array; each row is one vector.
    """
    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, c = arr.shape
    if h % block_h or w % block_w:
        raise VQError("Image dimensions are not divisible by the block size.")
    blocks = arr.reshape(h // block_h, block_h, w // block_w, block_w, c)
    blocks = blocks.swapaxes(1, 2)  # (ny, nx, bh, bw, c)
    return blocks.reshape(-1, block_h * block_w * c)


def blocks_to_image(blocks, padded_h, padded_w, block_h, block_w, channels):
    """Inverse of image_to_blocks."""
    ny, nx = padded_h // block_h, padded_w // block_w
    img = blocks.reshape(ny, nx, block_h, block_w, channels)
    img = img.swapaxes(1, 2).reshape(padded_h, padded_w, channels)
    return img[:, :, 0] if channels == 1 else img


# --------------------------------------------------------------------------
# Distance and nearest-codeword search
# --------------------------------------------------------------------------
def manhattan_distance(x, y):
    """d(x, y) = sum_i |x_i - y_i| for two vectors."""
    return float(np.abs(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)).sum())


def nearest_codewords(blocks, codebook, max_elems=8_000_000):
    """For every block find the nearest codeword (Manhattan distance).

    Works in chunks to keep memory bounded.
    Returns (indices, distances); ties go to the lowest index.
    """
    blocks = np.asarray(blocks, dtype=np.float32)
    codebook = np.asarray(codebook, dtype=np.float32)
    n = blocks.shape[0]
    k, d = codebook.shape
    chunk = max(1, max_elems // (k * d))
    indices = np.empty(n, dtype=np.int64)
    dists = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk):
        part = blocks[start:start + chunk]
        dist = np.abs(part[:, None, :] - codebook[None, :, :]).sum(axis=2)
        best = dist.argmin(axis=1)
        indices[start:start + chunk] = best
        dists[start:start + chunk] = dist[np.arange(len(part)), best]
    return indices, dists


# --------------------------------------------------------------------------
# Index bit packing
# --------------------------------------------------------------------------
def bits_per_index(codebook_size):
    """ceil(log2(K)), but at least 1 bit so the stream is never empty."""
    return max(1, (int(codebook_size) - 1).bit_length())


def pack_indices(indices, bits):
    """Pack indices into a compact byte string using `bits` bits each (MSB first)."""
    indices = np.asarray(indices, dtype=np.uint32)
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
    bit_matrix = ((indices[:, None] >> shifts) & 1).astype(np.uint8)
    return np.packbits(bit_matrix.ravel()).tobytes()


def unpack_indices(data, count, bits):
    """Inverse of pack_indices. Returns an array of `count` indices."""
    needed = (count * bits + 7) // 8
    if len(data) != needed:
        raise VQError(
            f"Compressed stream has {len(data)} bytes, expected {needed}. File is corrupted."
        )
    bit_array = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[: count * bits]
    bit_matrix = bit_array.reshape(count, bits).astype(np.uint32)
    weights = (1 << np.arange(bits - 1, -1, -1, dtype=np.uint32)).astype(np.uint32)
    return (bit_matrix * weights).sum(axis=1).astype(np.int64)


# --------------------------------------------------------------------------
# Binary file formats
# --------------------------------------------------------------------------
def write_codebook(path, codebook, mode, block_h, block_w):
    """Write codebook.bin: small header + K*D raw uint8 values."""
    payload = np.ascontiguousarray(codebook, dtype=np.uint8).tobytes()
    header = CODEBOOK_HEADER.pack(
        CODEBOOK_MAGIC, FORMAT_VERSION, mode, block_h, block_w,
        codebook.shape[0], zlib.crc32(payload) & 0xFFFFFFFF,
    )
    with open(path, "wb") as f:
        f.write(header + payload)


def read_codebook(path):
    """Read and validate codebook.bin. Returns (codebook, info dict)."""
    data = _read_file(path)
    if len(data) < CODEBOOK_HEADER.size:
        raise VQError("Codebook file is too small / truncated.")
    magic, version, mode, bh, bw, k, crc = CODEBOOK_HEADER.unpack_from(data)
    if magic != CODEBOOK_MAGIC:
        raise VQError("Not a valid codebook file (bad signature).")
    if version != FORMAT_VERSION:
        raise VQError(f"Unsupported codebook version {version}.")
    if mode not in MODE_CHANNELS or bh < 1 or bw < 1 or not (1 <= k <= MAX_CODEBOOK_SIZE):
        raise VQError("Codebook header contains invalid values.")
    dim = bh * bw * MODE_CHANNELS[mode]
    payload = data[CODEBOOK_HEADER.size:]
    if len(payload) != k * dim:
        raise VQError("Codebook file size does not match its header (truncated/corrupted).")
    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
        raise VQError("Codebook checksum mismatch - the file is corrupted.")
    codebook = np.frombuffer(payload, dtype=np.uint8).reshape(k, dim)
    return codebook, {"mode": mode, "block_h": bh, "block_w": bw, "k": k}


def write_compressed(path, indices, bits, mode, block_h, block_w, k,
                     orig_w, orig_h, padded_w, padded_h):
    """Write compressed.bin: metadata header + bit-packed indices."""
    payload = pack_indices(indices, bits)
    header = COMPRESSED_HEADER.pack(
        COMPRESSED_MAGIC, FORMAT_VERSION, mode, block_h, block_w, bits, k,
        orig_w, orig_h, padded_w, padded_h, zlib.crc32(payload) & 0xFFFFFFFF,
    )
    with open(path, "wb") as f:
        f.write(header + payload)


def read_compressed(path):
    """Read and validate compressed.bin. Returns (info dict, payload bytes)."""
    data = _read_file(path)
    if len(data) < COMPRESSED_HEADER.size:
        raise VQError("Compressed file is too small / truncated.")
    (magic, version, mode, bh, bw, bits, k,
     ow, oh, pw, ph, crc) = COMPRESSED_HEADER.unpack_from(data)
    if magic != COMPRESSED_MAGIC:
        raise VQError("Not a valid compressed image file (bad signature).")
    if version != FORMAT_VERSION:
        raise VQError(f"Unsupported compressed-file version {version}.")
    if mode not in MODE_CHANNELS:
        raise VQError("Compressed header has an invalid image mode.")
    if bh < 1 or bw < 1 or ow < 1 or oh < 1 or not (1 <= k <= MAX_CODEBOOK_SIZE):
        raise VQError("Compressed header contains invalid values.")
    if bits != bits_per_index(k):
        raise VQError("Bits-per-index in header does not match the codebook size.")
    if pw % bw or ph % bh or pw < ow or ph < oh or pw - ow >= bw or ph - oh >= bh:
        raise VQError("Padded image dimensions in header are inconsistent.")
    payload = data[COMPRESSED_HEADER.size:]
    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
        raise VQError("Compressed stream checksum mismatch - the file is corrupted.")
    info = {"mode": mode, "block_h": bh, "block_w": bw, "bits": bits, "k": k,
            "orig_w": ow, "orig_h": oh, "padded_w": pw, "padded_h": ph}
    return info, payload


def _read_file(path):
    if not os.path.isfile(path):
        raise VQError(f"File not found: {path}")
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as exc:
        raise VQError(f"Cannot read '{path}': {exc}")


# --------------------------------------------------------------------------
# Misc helpers
# --------------------------------------------------------------------------
def mean_squared_error(a, b):
    """MSE over all pixels (and channels)."""
    if a.shape != b.shape:
        raise VQError(f"Cannot compute MSE: shapes differ {a.shape} vs {b.shape}.")
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))


def parse_block_size(text):
    """Parse '4x4', '4 4', '4,8' or '4' (square) into (height, width)."""
    cleaned = text.lower().replace("x", " ").replace(",", " ").replace("*", " ").split()
    try:
        nums = [int(t) for t in cleaned]
    except ValueError:
        raise VQError("Block size must be integers, e.g. 4x4.")
    if len(nums) == 1:
        nums = [nums[0], nums[0]]
    if len(nums) != 2 or min(nums) < 1 or max(nums) > 256:
        raise VQError("Block size must be 1-2 integers between 1 and 256, e.g. 4x4.")
    return nums[0], nums[1]


def side_by_side(original, reconstructed):
    """Return a uint8 array with the two images next to each other."""
    def rgb(a):
        return np.stack([a] * 3, axis=-1) if a.ndim == 2 else a
    a, b = rgb(original), rgb(reconstructed)
    height = max(a.shape[0], b.shape[0])
    def fit(x):
        return np.pad(x, ((0, height - x.shape[0]), (0, 0), (0, 0)), mode="constant")
    gap = np.full((height, 8, 3), 255, dtype=np.uint8)
    return np.concatenate([fit(a), gap, fit(b)], axis=1)


def show_images(items):
    """Display [(title, array), ...] with matplotlib when available.

    Silently does nothing if matplotlib is missing, there is no display, or the
    environment variable VQ_NO_DISPLAY is set (used by the tests).
    """
    if os.environ.get("VQ_NO_DISPLAY"):
        return
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed - skipping on-screen display)")
        return
    if matplotlib.get_backend().lower() == "agg":
        return  # headless
    fig, axes = plt.subplots(1, len(items), figsize=(5 * len(items), 5))
    axes = np.atleast_1d(axes)
    for ax, (title, arr) in zip(axes, items):
        ax.imshow(arr, cmap="gray" if arr.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_title(f"{title}\n{arr.shape[1]}x{arr.shape[0]}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()
