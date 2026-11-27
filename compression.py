"""
compression.py - Image encoding / compression with Vector Quantization.

Pipeline: load -> pad -> split into blocks -> LBG codebook (splitting)
        -> nearest codeword (Manhattan) per block -> bit-packed indices
        -> codebook.bin + compressed.bin
"""

import os

import numpy as np

import utils
from decompression import reconstruct_image
from lbg import generate_codebook
from utils import VQError


def compress_image(image_path, block_h, block_w, codebook_size, out_dir=".",verbose=True, codebook_name="codebook.bin",compressed_name="compressed.bin"):
    """Compress an image and write codebook.bin + compressed.bin to `out_dir`.

    Returns a dictionary of statistics (sizes, compression ratio, ...).
    """
    if block_h < 1 or block_w < 1:
        raise VQError("Block dimensions must be positive.")
    if not (1 <= codebook_size <= utils.MAX_CODEBOOK_SIZE):
        raise VQError(f"Codebook size must be between 1 and {utils.MAX_CODEBOOK_SIZE}.")

    # 1-2. Load image (grayscale or RGB)
    image, mode = utils.load_image(image_path)
    height, width = image.shape[:2]
    channels = utils.MODE_CHANNELS[mode]

    # 3-5. Pad, split into blocks, flatten each block into a vector
    padded = utils.pad_image(image, block_h, block_w)
    padded_h, padded_w = padded.shape[:2]
    blocks = utils.image_to_blocks(padded, block_h, block_w)
    n_blocks, dim = blocks.shape

    k = codebook_size
    if k > n_blocks:
        if verbose:
            print(f"Note: only {n_blocks} blocks exist, so the codebook size is reduced "f"from {k} to {n_blocks}.")
        k = n_blocks

    if verbose:
        print(f"Image: {width}x{height} ({utils.MODE_NAMES[mode]}), "f"padded to {padded_w}x{padded_h}, {n_blocks} blocks of {block_h}x{block_w}")
        print(f"Generating codebook with {k} codewords (LBG + splitting)...")

    # 6, 8. LBG codebook generation; codewords are stored as 8-bit values
    codebook = generate_codebook(blocks, k, verbose=verbose)
    codebook = np.clip(np.rint(codebook), 0, 255).astype(np.uint8)

    # 7, 9. Final nearest-codeword assignment against the STORED codebook
    indices, _ = utils.nearest_codewords(blocks, codebook)

    # 10. Bit-pack indices using ceil(log2(K)) bits each and write the files
    bits = utils.bits_per_index(k)
    os.makedirs(out_dir or ".", exist_ok=True)
    codebook_path = os.path.join(out_dir, codebook_name)
    compressed_path = os.path.join(out_dir, compressed_name)
    try:
        utils.write_codebook(codebook_path, codebook, mode, block_h, block_w)
        utils.write_compressed(compressed_path, indices, bits, mode, block_h, block_w, k,width, height, padded_w, padded_h)
    except OSError as exc:
        raise VQError(f"Could not write output files: {exc}")

    # ---------------- statistics (all sizes in bits unless noted) ----------------
    bits_per_pixel = 8 * channels
    original_bits = width * height * bits_per_pixel
    codebook_bits = k * dim * 8
    index_bits = n_blocks * bits
    metadata_bits = (utils.CODEBOOK_HEADER.size + utils.COMPRESSED_HEADER.size) * 8
    total_bits = codebook_bits + index_bits + metadata_bits

    codebook_bytes = os.path.getsize(codebook_path)
    compressed_bytes = os.path.getsize(compressed_path)
    original_bytes = original_bits / 8

    recon = reconstruct_image(indices, codebook, {
        "mode": mode, "block_h": block_h, "block_w": block_w,
        "padded_h": padded_h, "padded_w": padded_w, "orig_h": height, "orig_w": width,
    })

    return {
        "width": width, "height": height, "mode": mode,
        "padded_width": padded_w, "padded_height": padded_h,
        "block_h": block_h, "block_w": block_w,
        "k": k, "bits_per_index": bits, "n_blocks": n_blocks,
        "original_bits": original_bits,
        "codebook_bits": codebook_bits,
        "index_bits": index_bits,
        "metadata_bits": metadata_bits,
        "total_bits": total_bits,
        "compression_ratio": original_bits / total_bits,
        "space_saving": (1 - total_bits / original_bits) * 100,
        "codebook_file_bytes": codebook_bytes,
        "compressed_file_bytes": compressed_bytes,
        "file_compression_ratio": original_bytes / (codebook_bytes + compressed_bytes),
        "input_file_bytes": os.path.getsize(image_path),
        "encoder_mse": utils.mean_squared_error(image, recon),
        "codebook_path": codebook_path,
        "compressed_path": compressed_path,
    }


def print_statistics(s):
    """Pretty-print the statistics returned by compress_image."""
    def size(bits):
        return f"{bits:,} bits ({bits / 8:,.1f} bytes)"

    print("\n---------------- Compression Statistics ----------------")
    print(f"Block size / codebook size : {s['block_h']}x{s['block_w']} / {s['k']} codewords "
        f"({s['bits_per_index']} bits per index, {s['n_blocks']:,} blocks)")
    print(f"Original image size        : {size(s['original_bits'])}")
    print(f"Codebook size              : {size(s['codebook_bits'])}")
    print(f"Compressed binary stream   : {size(s['index_bits'])}")
    print(f"Metadata (file headers)    : {size(s['metadata_bits'])}")
    print(f"Total compressed size      : {size(s['total_bits'])}")
    print(f"Compression Ratio          : {s['compression_ratio']:.2f} : 1")
    print(f"Space Saving               : {s['space_saving']:.2f} %")
    print("--- Actual file sizes ---")
    print(f"codebook.bin               : {s['codebook_file_bytes']:,} bytes")
    print(f"compressed.bin             : {s['compressed_file_bytes']:,} bytes")
    print(f"Practical Compression Ratio: {s['file_compression_ratio']:.2f} : 1 "
        f"(raw pixels / both files)")
    print(f"Input file on disk         : {s['input_file_bytes']:,} bytes")
    print(f"Encoder-side MSE           : {s['encoder_mse']:.4f}")
    print("--------------------------------------------------------")
    print(f"Saved: {s['codebook_path']}, {s['compressed_path']}")
