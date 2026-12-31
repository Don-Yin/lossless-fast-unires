"""Compare decompressed NIfTI-1 streams, not the gzip container metadata."""
import gzip
from pathlib import Path


def _read(path):
    with Path(path).open('rb') as f:
        raw = f.read()
    return gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw


def verify_nifti_parity(reference, candidate):
    """Count XOR bits in both header and payload; measure raw voxel ULPs."""
    import nibabel as nib
    import numpy as np
    a, b = map(_read, (reference, candidate))
    headers = [nib.Nifti1Header(raw[:348]) for raw in (a, b)]
    offsets = [int(h['vox_offset']) for h in headers]
    for h, raw, offset in zip(headers, (a, b), offsets):
        required = offset + int(np.prod(h.get_data_shape())) * h.get_data_dtype().itemsize
        if offset < 352 or len(raw) < required:
            raise ValueError('Expected complete single-file NIfTI-1 images')
    counts = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    n = min(len(a), len(b))
    bits = 8 * abs(len(a) - len(b))
    bits += int(counts[np.frombuffer(a, 'u1', n) ^ np.frombuffer(b, 'u1', n)].sum())
    h, k = headers
    dtype = h.get_data_dtype()
    ulp = None
    if dtype == k.get_data_dtype() and h.get_data_shape() == k.get_data_shape() and dtype.kind in 'iuf':
        # Map signed and IEEE encodings to monotone unsigned integer keys.
        def keys(raw, offset):
            words = np.frombuffer(raw, dtype, int(np.prod(h.get_data_shape())), offset)
            u = words.view(dtype.str.replace(dtype.kind, 'u'))
            sign = 1 << (8*dtype.itemsize - 1)
            if dtype.kind == 'f':
                return np.where(u >= sign, ~u, u ^ sign)
            return u ^ sign if dtype.kind == 'i' else u
        x, y = keys(a, offsets[0]), keys(b, offsets[1])
        ulp = int((np.maximum(x, y) - np.minimum(x, y)).max(initial=0))
    return {'differing_bits': bits, 'max_ulp_diff': ulp,
            'header_equal': a[:offsets[0]] == b[:offsets[1]],
            'header_bytes': offsets[0], 'voxels_equal': a[offsets[0]:] == b[offsets[1]:]}
