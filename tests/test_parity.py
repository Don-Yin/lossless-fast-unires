import contextlib
import io
import struct
import gzip
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from lossless_fast_unires import verify_nifti_parity
from lossless_fast_unires.cli import main


class TestParity(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.a = Path(self.work.name) / "ref.nii"
        self.b = Path(self.work.name) / "other.nii.gz"
        nib.save(nib.Nifti1Image(np.ones((2, 3, 4), dtype="<f4"), np.eye(4)), self.a)
        self.raw = bytearray(self.a.read_bytes())

    def tearDown(self):
        self.work.__exit__(None, None, None)

    def compare(self):
        self.b.write_bytes(gzip.compress(self.raw[:352]) + gzip.compress(self.raw[352:]))
        return verify_nifti_parity(self.a, self.b)

    def test_same_bytes_different_container(self):
        self.assertEqual(self.compare()["differing_bits"], 0)
        self.assertEqual(main(["verify", str(self.a), str(self.b)]), 0)

    def test_one_ulp(self):
        self.raw[352] ^= 1
        result = self.compare()
        self.assertEqual(result["differing_bits"], 1)
        self.assertEqual(result["max_ulp_diff"], 1)
        self.assertFalse(result["voxels_equal"])
        self.assertTrue(result["header_equal"])
        self.assertEqual(main(["verify", str(self.a), str(self.b)]), 1)

    def test_trailing_bytes(self):
        self.raw.extend(b"ab")
        report = self.compare()
        self.assertEqual(report["differing_bits"], 16)
        self.assertTrue(report["voxels_equal"])
        self.assertEqual(report["max_ulp_diff"], 0)
        self.assertEqual(main(["verify", str(self.a), str(self.b)]), 1)

    def test_invalid_dimensions(self):
        for dims in ((16384,) * 5, (-1, 2, 3), (0, 2, 3)):
            struct.pack_into("<8h", self.raw, 40, len(dims), *dims, *([1] * (7 - len(dims))))
            with self.assertRaises(ValueError):
                self.compare()

    def test_offset(self):
        for offset in (351, 352.5, float("inf"), float("nan")):
            struct.pack_into("<f", self.raw, 108, offset)
            with self.assertRaises(ValueError):
                self.compare()

    def test_magic(self):
        self.raw[344:348] = b"ni1\0"
        with self.assertRaises(ValueError):
            self.compare()

    def test_invalid_file_cli(self):
        invalid_dtype = self.raw.copy()
        struct.pack_into("<h", invalid_dtype, 70, 999)
        for raw in (
            invalid_dtype,
            b"bad",
            gzip.compress(self.raw)[:-1],
            b"\x1f\x8b\x08" + bytes(7) + b"\xff" * 10,
        ):
            self.b.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "other.nii.gz"):
                verify_nifti_parity(self.a, self.b)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as err:
                main(["verify", str(self.a), str(self.b)])
            self.assertEqual(err.exception.code, 2)
            self.assertNotIn("Traceback", stderr.getvalue())

    def test_signed_zero_and_nan_payload(self):
        for left, right in ((0, 0x80000000), (0x7FC00000, 0x7FC00001)):
            struct.pack_into("<I", self.raw, 352, left)
            self.a.write_bytes(self.raw)
            struct.pack_into("<I", self.raw, 352, right)
            result = self.compare()
            self.assertEqual(result["differing_bits"], 1)
            self.assertEqual(result["max_ulp_diff"], 1)

    def test_integer_extrema(self):
        for dtype in ("int16", "int32", "int64", "uint64"):
            info = np.iinfo(dtype)
            img = nib.Nifti1Image(np.full((2, 2, 2), info.min, dtype), np.eye(4), dtype=dtype)
            nib.save(img, self.a)
            self.raw = bytearray(self.a.read_bytes())
            self.raw[352 : 352 + info.bits // 8] = np.array(info.max, dtype).tobytes()
            self.assertEqual(self.compare()["max_ulp_diff"], info.max - info.min)

    def test_header_only(self):
        self.raw[148] ^= 3
        result = self.compare()
        self.assertEqual(result["differing_bits"], 2)
        self.assertEqual(result["max_ulp_diff"], 0)
        self.assertFalse(result["header_equal"])
        self.assertTrue(result["voxels_equal"])
