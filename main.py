"""
main.py - Menu-driven entry point for the Vector Quantization project.

Run:  python main.py
"""

import os

import numpy as np

import utils
from compression import compress_image, print_statistics
from decompression import decompress_image
from utils import VQError

MENU = """
========== VECTOR QUANTIZATION ==========

1. Compress Image
2. Decompress Image
3. Exit

========================================="""


def ask(prompt):
    return input(prompt).strip().strip('"').strip("'")


def do_compress():
    path = ask("Image path: ")
    block_h, block_w = utils.parse_block_size(ask("Block size (e.g. 4x4, 2x2, 8x8): "))
    try:
        k = int(ask("Number of codewords in the codebook (e.g. 4, 8, 16, 32): "))
    except ValueError:
        raise VQError("Codebook size must be an integer.")
    stats = compress_image(path, block_h, block_w, k, out_dir=".")
    print_statistics(stats)


def do_decompress():
    codebook_path = ask("Codebook file path (e.g. codebook.bin): ")
    compressed_path = ask("Compressed file path (e.g. compressed.bin): ")
    original = ask("Original image path for MSE/comparison (optional, press Enter to skip): ")

    result = decompress_image(codebook_path, compressed_path, "reconstructed.png",original_path=original or None)
    ow, oh = result["original_size"]
    rw, rh = result["reconstructed_size"]
    print("\n---------------- Decompression Result ----------------")
    print(f"Mode                      : {utils.MODE_NAMES[result['mode']]}")
    print(f"Original image dimensions : {ow} x {oh}  (from compressed-file metadata)")
    print(f"Reconstructed dimensions  : {rw} x {rh}")
    print(f"Dimensions match          : {'YES' if (ow, oh) == (rw, rh) else 'NO'}")
    if result["mse"] is not None:
        print(f"Mean Squared Error (MSE)  : {result['mse']:.4f}")
    print(f"Saved                     : {result['output_path']}")
    print("-----------------------------------------------------")

    items = [("Reconstructed", result["reconstructed"])]
    if result["original_array"] is not None:
        orig = result["original_array"]
        items.insert(0, ("Original", orig))
        if orig.shape == result["reconstructed"].shape:
            utils.save_image(utils.side_by_side(orig, result["reconstructed"]), "comparison.png")
            print("Saved side-by-side comparison: comparison.png")
    utils.show_images(items)


def main():
    actions = {"1": do_compress, "2": do_decompress}
    while True:
        print(MENU)
        try:
            choice = input("Select an option (1-3): ").strip()
            if choice == "3":
                print("Goodbye!")
                return
            if choice not in actions:
                print("Invalid choice, please enter 1, 2 or 3.")
                continue
            actions[choice]()
        except VQError as exc:
            print(f"\nError: {exc}")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return
        except MemoryError:
            print("\nError: not enough memory for this image / codebook size.")


if __name__ == "__main__":
    main()
