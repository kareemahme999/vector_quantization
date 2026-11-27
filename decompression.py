"""
decompression.py - Image decoding / reconstruction.

Works with ONLY codebook.bin and compressed.bin (the original image is never
needed; it can optionally be supplied afterwards just to compute the MSE).
"""

import numpy as np

import utils
from utils import VQError


def reconstruct_image(indices, codebook, info):
    """Rebuild the ORIGINAL-size image from indices + codebook + metadata."""
    channels = utils.MODE_CHANNELS[info["mode"]]
    blocks = codebook[indices]  # replace each index by its codeword
    padded = utils.blocks_to_image(
        blocks, info["padded_h"], info["padded_w"],
        info["block_h"], info["block_w"], channels,
    )
    return np.ascontiguousarray(padded[: info["orig_h"], : info["orig_w"]])  # remove padding


def decompress_image(codebook_path, compressed_path, output_path="reconstructed.png",original_path=None):
    """Decode the two binary files and save the reconstructed image.

    Returns a dict with the reconstructed array, dimensions and (optionally) MSE.
    """
    codebook, cb_info = utils.read_codebook(codebook_path)
    info, payload = utils.read_compressed(compressed_path)

    # The two files must belong together.
    for key in ("mode", "block_h", "block_w", "k"):
        if cb_info[key] != info[key]:
            raise VQError(
                f"Codebook and compressed file do not match ('{key}': "
                f"{cb_info[key]} vs {info[key]})."
            )

    n_blocks = (info["padded_h"] // info["block_h"]) * (info["padded_w"] // info["block_w"])
    indices = utils.unpack_indices(payload, n_blocks, info["bits"])
    if indices.size and indices.max() >= info["k"]:
        raise VQError("Compressed stream contains an index outside the codebook.")

    recon = reconstruct_image(indices, codebook, info)
    try:
        utils.save_image(recon, output_path)
    except OSError as exc:
        raise VQError(f"Could not save '{output_path}': {exc}")

    result = {
        "reconstructed": recon,
        "output_path": output_path,
        "original_size": (info["orig_w"], info["orig_h"]),
        "reconstructed_size": (recon.shape[1], recon.shape[0]),
        "mode": info["mode"],
        "block": (info["block_h"], info["block_w"]),
        "k": info["k"],
        "mse": None,
        "original_array": None,
    }

    if original_path:
        original, orig_mode = utils.load_image(original_path)
        if orig_mode != info["mode"]:  # compare in the compressed image's mode
            from PIL import Image
            conv = "L" if info["mode"] == utils.MODE_GRAY else "RGB"
            original = np.asarray(Image.fromarray(original).convert(conv), dtype=np.uint8)
        result["original_array"] = original
        result["mse"] = utils.mean_squared_error(original, recon)
    return result
