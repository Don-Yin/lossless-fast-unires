import gzip
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch


@unittest.skipUnless(find_spec("isal"), "optional ISA-L codec")
class TestFastIO(unittest.TestCase):
    def setUp(self):
        from lossless_fast_unires import fast_io, cpu_engine

        self.codec = fast_io.codec
        self.io = fast_io.bindings(cpu_engine.core, 2)
        work = self.enterContext(tempfile.TemporaryDirectory())
        self.src = Path(work) / "scan.nii.gz"
        self.dst = self.src.with_name("out.nii.gz")
        self.data = np.arange(120, dtype=np.int16).reshape(4, 5, 6)
        nib.save(nib.Nifti1Image(self.data, np.eye(4)), self.src)
        self.dat, _, self.mat, *_, self.file, _ = self.io._read_image(str(self.src))

    def write(self):
        self.io._write_image(self.dat, str(self.dst), mat=self.mat, file=self.file)

    def test_round_trip(self):
        self.write()
        member = self.codec.IgzipDecompressor(flag=self.codec.DECOMP_GZIP)
        self.assertEqual(len(member.decompress(self.dst.read_bytes())), 352)
        self.assertTrue(member.unused_data)
        data = self.io._read_image(str(self.dst))[0]
        self.assertEqual(data.dtype, torch.float32)
        self.assertEqual(data.device.type, "cpu")
        np.testing.assert_array_equal(data.numpy(), self.data)

    def test_bad_members(self):
        raw = self.src.read_bytes()
        corrupt = bytearray(gzip.compress(b"bad"))
        corrupt[-8] ^= 1
        for tail in (b"garbage", corrupt, raw[:-1]):
            self.dst.write_bytes(raw + tail)
            with self.assertRaisesRegex(ValueError, "out.nii.gz"):
                self.io._read_image(str(self.dst))

    def test_atomic_failure(self):
        self.dst.write_bytes(b"prior")
        with patch.object(self.codec, "compress", side_effect=[b"header", OSError("stripe"), b"other"]):
            with self.assertRaisesRegex(OSError, "stripe"):
                self.write()
        self.assertEqual(self.dst.read_bytes(), b"prior")
        self.assertEqual(set(self.dst.parent.iterdir()), {self.src, self.dst})
