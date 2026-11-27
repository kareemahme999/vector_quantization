"""
test_vq.py - Automated tests for the VQ compression system.

Run:  python test_vq.py        (or: python -m unittest -v test_vq)
"""

import os
import shutil
import tempfile
import unittest

os.environ["VQ_NO_DISPLAY"] = "1"

import numpy as np
from PIL import Image

import utils
from compression import compress_image
from decompression import decompress_image
from utils import VQError


def synthetic_image(width, height, rgb=False, seed=0):
    """Smooth gradients + shapes + a little noise (a stand-in for a photo)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = 80 + 60 * np.sin(x / 9.0) + 50 * np.cos(y / 13.0)
    base += 70 * (((x - width / 2) ** 2 + (y - height / 2) ** 2) < (min(width, height) / 3) ** 2)
    if rgb:
        chans = [base + 20 * c + rng.normal(0, 3, base.shape) for c in range(3)]
        arr = np.stack(chans, axis=-1)
    else:
        arr = base + rng.normal(0, 3, base.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


class VQTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.tmp, name)

    def make(self, w, h, rgb=False, name="in.png"):
        arr = synthetic_image(w, h, rgb)
        Image.fromarray(arr).save(self.path(name))
        return self.path(name), arr

    def roundtrip(self, w, h, bh, bw, k, rgb=False):
        img_path, arr = self.make(w, h, rgb)
        stats = compress_image(img_path, bh, bw, k, out_dir=self.tmp, verbose=False)
        res = decompress_image(self.path("codebook.bin"), self.path("compressed.bin"),
                            self.path("reconstructed.png"), original_path=img_path)
        out = np.asarray(Image.open(self.path("reconstructed.png")))
        self.assertEqual(out.shape, arr.shape)                      # exact dimensions
        self.assertEqual(res["original_size"], (w, h))
        self.assertEqual(res["reconstructed_size"], (w, h))
        self.assertTrue(np.array_equal(out, res["reconstructed"]))
        self.assertAlmostEqual(res["mse"], stats["encoder_mse"], places=6)
        return stats, res

    # ---------- many sizes / blocks / codebook sizes (incl. padding) ----------
    def test_matrix_gray(self):
        for (w, h) in [(64, 64), (100, 75), (37, 53), (8, 8), (5, 3)]:
            for (bh, bw) in [(2, 2), (4, 4), (8, 8), (3, 5)]:
                for k in [1, 2, 4, 7, 16, 32]:
                    with self.subTest(w=w, h=h, block=(bh, bw), k=k):
                        self.roundtrip(w, h, bh, bw, k)

    def test_rgb(self):
        for (w, h, bh, bw, k) in [(50, 41, 4, 4, 16), (33, 30, 2, 2, 8), (64, 64, 8, 8, 32)]:
            with self.subTest(w=w, h=h, block=(bh, bw), k=k):
                stats, _ = self.roundtrip(w, h, bh, bw, k, rgb=True)
                self.assertEqual(stats["mode"], utils.MODE_RGB)

    def test_padding_is_applied_and_removed(self):
        stats, res = self.roundtrip(37, 53, 8, 8, 16)
        self.assertEqual((stats["padded_width"], stats["padded_height"]), (40, 56))
        self.assertEqual(res["reconstructed"].shape, (53, 37))

    def test_more_codewords_means_less_error(self):
        mse = {}
        for k in (4, 32, 128):
            stats, res = self.roundtrip(96, 96, 4, 4, k)
            mse[k] = res["mse"]
        self.assertGreater(mse[4], mse[32])
        self.assertGreater(mse[32], mse[128])

    def test_bits_per_index_and_ratio(self):
        self.assertEqual([utils.bits_per_index(k) for k in (1, 2, 3, 4, 5, 8, 9, 32, 33)],
                        [1, 1, 2, 2, 3, 3, 4, 5, 6])
        stats, _ = self.roundtrip(64, 64, 4, 4, 16)
        self.assertEqual(stats["bits_per_index"], 4)
        self.assertEqual(stats["index_bits"], 256 * 4)
        self.assertEqual(stats["codebook_bits"], 16 * 16 * 8)
        self.assertEqual(stats["original_bits"], 64 * 64 * 8)
        self.assertAlmostEqual(stats["compression_ratio"],
                            stats["original_bits"] / stats["total_bits"])

    def test_bit_packing_roundtrip(self):
        rng = np.random.default_rng(1)
        for bits in range(1, 13):
            idx = rng.integers(0, 2 ** bits, size=1001)
            packed = utils.pack_indices(idx, bits)
            self.assertEqual(len(packed), (1001 * bits + 7) // 8)
            self.assertTrue(np.array_equal(utils.unpack_indices(packed, 1001, bits), idx))

    def test_exact_reconstruction_when_few_distinct_blocks(self):
        arr = np.zeros((16, 16), dtype=np.uint8)
        arr[:8, :8], arr[:8, 8:], arr[8:, :8], arr[8:, 8:] = 10, 90, 170, 250
        Image.fromarray(arr).save(self.path("tiles.png"))
        compress_image(self.path("tiles.png"), 4, 4, 4, out_dir=self.tmp, verbose=False)
        res = decompress_image(self.path("codebook.bin"), self.path("compressed.bin"),
                            self.path("r.png"), original_path=self.path("tiles.png"))
        self.assertEqual(res["mse"], 0.0)

    def test_codebook_larger_than_block_count_is_capped(self):
        stats, _ = self.roundtrip(8, 8, 4, 4, 64)  # only 4 blocks
        self.assertEqual(stats["k"], 4)

    def test_lecture_example(self):
        """6x6 image from the lecture: 2x2 blocks, 4 codewords."""
        arr = np.array([[1, 2, 7, 9, 4, 11],
                        [3, 4, 6, 6, 12, 12],
                        [4, 9, 15, 14, 9, 9],
                        [10, 10, 20, 18, 8, 8],
                        [4, 3, 17, 16, 1, 4],
                        [4, 5, 18, 18, 5, 6]], dtype=np.uint8)
        Image.fromarray(arr).save(self.path("lec.png"))
        stats = compress_image(self.path("lec.png"), 2, 2, 4, out_dir=self.tmp, verbose=False)
        self.assertEqual(stats["original_bits"], 288)
        self.assertEqual(stats["codebook_bits"] + stats["index_bits"], 146)  # 128 + 18
        self.assertAlmostEqual(288 / 146, 1.97, places=2)
        self.assertAlmostEqual(stats["encoder_mse"], 30 / 36, places=6)  # lecture: 0.833
        cb, _ = utils.read_codebook(self.path("codebook.bin"))
        lecture_cb = {(2, 3, 4, 5), (8, 9, 7, 7), (4, 10, 11, 11), (16, 15, 19, 18)}
        self.assertEqual({tuple(r) for r in cb.tolist()}, lecture_cb)

    # ---------- invalid input / corrupted files ----------
    def test_invalid_inputs(self):
        with self.assertRaises(VQError):
            compress_image(self.path("missing.png"), 4, 4, 8, out_dir=self.tmp, verbose=False)
        with open(self.path("bad.png"), "wb") as f:
            f.write(b"this is not an image")
        with self.assertRaises(VQError):
            compress_image(self.path("bad.png"), 4, 4, 8, out_dir=self.tmp, verbose=False)
        img_path, _ = self.make(16, 16)
        with self.assertRaises(VQError):
            compress_image(img_path, 0, 4, 8, out_dir=self.tmp, verbose=False)
        with self.assertRaises(VQError):
            compress_image(img_path, 4, 4, 0, out_dir=self.tmp, verbose=False)
        for bad in ("abc", "0x4", "4x4x4", ""):
            with self.assertRaises(VQError):
                utils.parse_block_size(bad)
        self.assertEqual(utils.parse_block_size("4x8"), (4, 8))
        self.assertEqual(utils.parse_block_size("4"), (4, 4))

    def test_corrupted_files(self):
        img_path, _ = self.make(40, 30)
        compress_image(img_path, 4, 4, 8, out_dir=self.tmp, verbose=False)
        cb, cp = self.path("codebook.bin"), self.path("compressed.bin")
        with open(cb, "rb") as f1, open(cp, "rb") as f2:
            cb_data, cp_data = f1.read(), f2.read()

        def write(name, data):
            with open(self.path(name), "wb") as f:
                f.write(data)
            return self.path(name)

        def flip(data, pos):
            b = bytearray(data)
            b[pos] ^= 0xFF
            return bytes(b)

        cases = {
            "truncated compressed": (cb, write("a.bin", cp_data[:-3])),
            "truncated header": (cb, write("b.bin", cp_data[:10])),
            "empty compressed": (cb, write("c.bin", b"")),
            "bad magic compressed": (cb, write("d.bin", flip(cp_data, 0))),
            "flipped payload byte": (cb, write("e.bin", flip(cp_data, len(cp_data) - 1))),
            "flipped header byte": (cb, write("f.bin", flip(cp_data, 12))),
            "truncated codebook": (write("g.bin", cb_data[:-1]), cp),
            "bad magic codebook": (write("h.bin", flip(cb_data, 1)), cp),
            "flipped codebook byte": (write("i.bin", flip(cb_data, len(cb_data) - 1)), cp),
            "missing codebook": (self.path("nope.bin"), cp),
            "swapped files": (cp, cb),
        }
        for name, (c, p) in cases.items():
            with self.subTest(name):
                with self.assertRaises(VQError):
                    decompress_image(c, p, self.path("out.png"))

    def test_mismatched_codebook(self):
        img_path, _ = self.make(40, 30)
        compress_image(img_path, 4, 4, 8, out_dir=self.tmp, verbose=False)
        other = os.path.join(self.tmp, "other")
        compress_image(img_path, 2, 2, 8, out_dir=other, verbose=False)
        with self.assertRaises(VQError):
            decompress_image(os.path.join(other, "codebook.bin"), self.path("compressed.bin"),
                            self.path("out.png"))

    def test_decompress_needs_only_the_two_files(self):
        img_path, arr = self.make(45, 33)
        compress_image(img_path, 4, 4, 16, out_dir=self.tmp, verbose=False)
        isolated = os.path.join(self.tmp, "iso")
        os.makedirs(isolated)
        for n in ("codebook.bin", "compressed.bin"):
            shutil.copy(self.path(n), isolated)
        os.remove(img_path)  # original no longer exists
        res = decompress_image(os.path.join(isolated, "codebook.bin"),
                            os.path.join(isolated, "compressed.bin"),
                            os.path.join(isolated, "reconstructed.png"))
        self.assertEqual(res["reconstructed"].shape, arr.shape)


if __name__ == "__main__":
    unittest.main(verbosity=1)
