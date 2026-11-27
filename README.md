<div align="center">

# Block Vector Quantization

**Compress and reconstruct grayscale or color images with block-based vector quantization.**

<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10 or later">
<img src="https://img.shields.io/badge/NumPy-required-013243?logo=numpy&logoColor=white" alt="NumPy required">
<img src="https://img.shields.io/badge/Pillow-required-8CAAE6" alt="Pillow required">

</div>

## Overview

This project compresses an image by splitting it into fixed-size pixel blocks,
training a codebook of representative blocks, and storing each block as a
packed codebook index. Decompression reads the codebook metadata and binary
stream to rebuild the image.

Run `main.py` for an interactive terminal menu, or pass arguments for
compression and decompression directly.

## Features

- Grayscale, RGB, and RGBA image support.
- Configurable block height, block width, and codebook size.
- Automatic edge padding for images whose dimensions do not match the block size.
- Text codebook (`.txt`) containing JSON metadata.
- Packed binary indices (`.bin`).
- Compression ratio reported against the combined codebook and binary output.
- Deterministic codebook training.

## Quick start

### 1. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 2. Start the terminal interface

```powershell
python main.py
```

Choose **1** to compress or **2** to decompress. Follow the prompts to provide
file names and settings. For the codebook and compressed stream, enter a name
without an extension; the program adds `.txt` and `.bin` respectively. Press
Enter to use the suggested names.

Example menu:

```text
=== Block Vector Quantization ===
1. Compress an image
2. Decompress an image
Choose an option (1 or 2):
```

## Command-line usage

### Compress

```powershell
python main.py compress input.png codebook.txt compressed.bin `
  --block-height 2 --block-width 2 --codebook-size 16
```

Arguments:

| Argument | Description | Default |
| --- | --- | --- |
| `image` | Input image path | — |
| `codebook` | Output text file containing JSON metadata | — |
| `stream` | Output packed binary file | — |
| `--block-height` | Block height in pixels | `2` |
| `--block-width` | Block width in pixels | `2` |
| `--codebook-size` | Number of codebook vectors | `16` |

### Decompress

```powershell
python main.py decompress codebook.txt compressed.bin restored.png
```

Both files produced during compression are required for decompression.

### Help

```powershell
python main.py --help
python main.py compress --help
python main.py decompress --help
```

## Outputs and compression ratio

- **Codebook (`.txt`):** JSON containing the codebook, original image
  dimensions, color mode, and block/padding information.
- **Compressed stream (`.bin`):** packed binary codebook indices.
- **Reconstructed image:** saved to the output path selected during
  decompression.

The reported ratio is:

```text
input image file size / (codebook file size + compressed stream size)
```

A ratio above `1:1` means the two compressed outputs are smaller than the input.
A ratio below `1:1` means they are larger; this can happen when the input is
already stored in a compressed format such as JPEG.

## Architecture

The implementation is function-based, so this Mermaid class diagram represents
the Python modules as `<<module>>` components rather than implying the project
defines Python classes.

```mermaid
classDiagram
    direction LR

    class Main {
        <<module>>
        +main(argv)
        -_run_menu()
        -_parser()
    }

    class Compressor {
        <<module>>
        +compress(image_path, codebook_path, stream_path, block_height, block_width, codebook_size)
    }

    class Decompressor {
        <<module>>
        +decompress(codebook_path, stream_path, output_path)
    }

    class VQCommon {
        <<module>>
        +image_array(path)
        +make_vectors(pixels, block_height, block_width)
        +train_codebook(vectors, size)
        +nearest_indices(vectors, codebook)
        +pack_indices(indices, bits)
        +unpack_indices(data, count, bits, size)
        +read_codebook(path)
    }

    Main --> Compressor : selects compression
    Main --> Decompressor : selects decompression
    Compressor ..> VQCommon : image, vectors, codebook, packing
    Decompressor ..> VQCommon : metadata and index unpacking
```

## Project files

| File | Purpose |
| --- | --- |
| [`main.py`](./main.py) | Interactive terminal menu and command-line entry point |
| [`compress.py`](./compress.py) | Image vectorization, codebook training, and compression |
| [`decompress.py`](./decompress.py) | Bitstream decoding and image reconstruction |
| [`vq_common.py`](./vq_common.py) | Shared image, codebook, and bit-packing helpers |
| [`requirements.txt`](./requirements.txt) | Python dependencies |
