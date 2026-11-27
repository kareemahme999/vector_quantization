# Vector Quantization (VQ) Image Compression

Lossy image compression with **Vector Quantization** and the **Linde-Buzo-Gray (LBG)
algorithm using the splitting method**, written from scratch in Python (no KMeans, no
JPEG/PNG as the compression method).

## Installation

Requires Python 3.8+.

```bash
pip install -r requirements.txt
```

`numpy` and `Pillow` are required. `matplotlib` is optional (only used to pop up the
original/reconstructed images on screen; without it the side-by-side `comparison.png`
is still saved).

## Running

```bash
python main.py
```

```
========== VECTOR QUANTIZATION ==========

1. Compress Image
2. Decompress Image
3. Exit

=========================================
```

**1. Compress Image** – asks for the image path, the block size (`4x4`, `2x2`, `8x8`,
`4x8`, or just `4`) and the number of codewords (any integer, e.g. 4, 8, 16, 32). It writes
two separate files into the current folder:

| File             | Contents |
|------------------|----------|
| `codebook.bin`   | small header (mode, block size, K, CRC32) + K codewords as raw bytes |
| `compressed.bin` | header with all metadata (original W×H, padded W×H, block H×W, K, bits per index, image mode, CRC32) + the bit-packed block indices |

It then prints: original size, codebook size, compressed stream size, metadata size, total
compressed size, **Compression Ratio**, **Space Saving %**, actual file sizes in bytes and
the practical ratio computed from them.

**2. Decompress Image** – asks for the codebook file and compressed file (only these two
are needed) and an *optional* original image path. It saves `reconstructed.png` and prints
the original/reconstructed dimensions. If the original image path was given it also prints
the **MSE**, saves `comparison.png` (original | reconstructed) and shows both images.

## How it works

1. Load image (grayscale → 1 channel, anything else → RGB).
2. Pad (edge replication) so width/height are multiples of the block size.
3. Split into non-overlapping blocks; flatten each block into a vector
   (RGB blocks are `h·w·3` values).
4. **LBG with splitting** (`lbg.py`): start from the global mean, split every codeword
   `x → x−ε, x+ε`, assign blocks to the nearest codeword using **Manhattan distance**
   `d(x,y)=Σ|xᵢ−yᵢ|`, recompute centroids (means), repeat until the codebook has K
   codewords. Following the lecture example, intermediate levels do one assign/average pass
   and the final level iterates until the assignment stops changing (max 50 iterations).
   If K is not a power of two, the last split only splits the highest-distortion codewords.
   Empty clusters are re-seeded with the worst-fitting block.
5. Replace every block by its codeword index and pack indices using
   `bits_per_index = ceil(log2(K))` bits each (minimum 1 bit).
6. Decoding reverses this, then crops away the padding to restore the exact original size.

**Compression ratio** = original size / (codebook + indices + metadata), with
original size = pixels × bits per pixel (8 grayscale, 24 RGB). The codebook overhead is
always included, as in the lecture. If K is larger than the number of blocks it is reduced
to the number of blocks.

## Project layout

```
main.py           menu / entry point
compression.py   encoding + statistics
decompression.py  decoding + reconstruction (+ optional MSE)
lbg.py            LBG algorithm with splitting
utils.py          image I/O, padding, blocks, Manhattan distance, bit packing, file formats
test_vq.py        automated tests
requirements.txt
```

## Tests

```bash
python test_vq.py
```

Covers many image sizes (including ones that need padding), block sizes, codebook sizes,
grayscale and RGB, exact output dimensions, bit packing, the 6×6 example from the lecture
(reproduces its codebook, MSE 0.833 and ratio 288/146 = 1.97), invalid inputs, corrupted /
truncated / mismatched files, and decompression using only the two `.bin` files.

## Error handling

Missing or non-image files, invalid block/codebook sizes, wrong signatures, truncated or
bit-flipped files (CRC32 checks), and codebook/compressed files that do not belong together
all produce a clear error message instead of a crash.
