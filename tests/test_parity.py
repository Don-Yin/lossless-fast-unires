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
        self.a = Path(self.work.name) / 'ref.nii'
        self.b = Path(self.work.name) / 'other.nii.gz'
        nib.save(nib.Nifti1Image(np.ones((2, 3, 4), dtype='<f4'), np.eye(4)), self.a)
        self.raw = bytearray(self.a.read_bytes())

    def tearDown(self):
        self.work.__exit__(None, None, None)

    def compare(self):
        self.b.write_bytes(gzip.compress(self.raw[:352]) + gzip.compress(self.raw[352:]))
        return verify_nifti_parity(self.a, self.b)

    def test_same_bytes_different_container(self):
        self.assertEqual(self.compare()['differing_bits'], 0)
        self.assertEqual(main(['verify', str(self.a), str(self.b)]), 0)

    def test_one_ulp(self):
        self.raw[352] ^= 1
        result = self.compare()
        self.assertEqual(result['differing_bits'], 1)
        self.assertEqual(result['max_ulp_diff'], 1)
        self.assertFalse(result['voxels_equal'])
        self.assertTrue(result['header_equal'])
        self.assertEqual(main(['verify', str(self.a), str(self.b)]), 1)

    def test_header_only(self):
        self.raw[148] ^= 3
        result = self.compare()
        self.assertEqual(result['differing_bits'], 2)
        self.assertEqual(result['max_ulp_diff'], 0)
        self.assertFalse(result['header_equal'])
        self.assertTrue(result['voxels_equal'])
