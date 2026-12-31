"""Compare decompressed NIfTI-1 streams, not the gzip container metadata."""

import gzip
from math import prod
from pathlib import Path
from ._files import file_errors


def _read(path):
    import nibabel as nib

    with file_errors(path):
        raw = Path(path).read_bytes()
        if raw.startswith(b"\x1f\x8b"):
            raw = gzip.decompress(raw)
        h = nib.Nifti1Header(raw[:348], check=False)
        if raw[344:348] != b"n+1\0" or h["sizeof_hdr"] != 348:
            raise ValueError("expected single-file NIfTI-1 magic")
        rank = int(h["dim"][0])
        dims = tuple(map(int, h["dim"][1 : rank + 1]))
        offset = float(h["vox_offset"])
        if not 1 <= rank <= 7 or min(dims) <= 0 or not offset.is_integer() or offset < 352:
            raise ValueError("invalid dimensions or voxel offset")
        h.check_fix()
        offset = int(offset)
        end = offset + prod(dims) * h.get_data_dtype().itemsize
        if len(raw) < end:
            raise ValueError("truncated NIfTI image")
        return raw, h, offset, memoryview(raw)[offset:end]


def verify_nifti_parity(reference, candidate):
    """Count XOR bits in both header and payload; measure raw voxel ULPs."""
    import numpy as np

    a, h, first, xvox = _read(reference)
    b, k, second, yvox = _read(candidate)
    counts = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    n = min(len(a), len(b))
    bits = 8 * abs(len(a) - len(b))
    bits += int(counts[np.frombuffer(a, "u1", n) ^ np.frombuffer(b, "u1", n)].sum())
    dtype = h.get_data_dtype()
    ulp = None
    if dtype == k.get_data_dtype() and h.get_data_shape() == k.get_data_shape() and dtype.kind in "iuf":
        # Map signed and IEEE encodings to monotone unsigned integer keys.
        def keys(raw):
            words = np.frombuffer(raw, dtype)
            u = words.view(dtype.str.replace(dtype.kind, "u"))
            sign = 1 << (8 * dtype.itemsize - 1)
            if dtype.kind == "f":
                return np.where(u >= sign, ~u, u ^ sign)
            return u ^ sign if dtype.kind == "i" else u

        x, y = keys(xvox), keys(yvox)
        ulp = int((np.maximum(x, y) - np.minimum(x, y)).max(initial=0))
    return {
        "differing_bits": bits,
        "max_ulp_diff": ulp,
        "header_equal": a[:first] == b[:second],
        "header_bytes": first,
        "voxels_equal": xvox == yvox,
    }
