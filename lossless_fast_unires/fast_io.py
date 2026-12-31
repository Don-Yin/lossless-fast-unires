"""ISA-L stripes for little-endian, unextended int16 NIfTI-1 images."""

import io
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from math import prod
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
from isal import igzip_lib as codec

from ._files import atomic_write, file_errors
from ._loader import check, load


def eligible(hdr, proxy):
    if len(hdr) != 352 or hdr[344:348] != b"n+1\0":
        return False
    h = nib.Nifti1Header(hdr[:348], check=False)
    return (
        h.endianness == "<"
        and h["sizeof_hdr"] == 348
        and h["dim"][0] == 3
        and min(h["dim"][1:4]) > 1
        and h.get_data_dtype() == proxy.dtype == np.dtype("<i2")
        and proxy.offset == len(hdr)
        and len(proxy.shape) == 3
        and min(proxy.shape) > 1
        and 0 < proxy.slope < 100
        and proxy.inter == 0
        and h["vox_offset"] == len(hdr)
        and 0 < h["scl_slope"] < 100
        and h["scl_inter"] == 0
    )


def decompress(data):
    chunks = []
    while data:
        member = codec.IgzipDecompressor(flag=codec.DECOMP_GZIP)
        chunks.append(member.decompress(data))
        if not member.eof:
            raise ValueError("incomplete gzip member")
        data = member.unused_data
    if not chunks:
        raise ValueError("empty gzip stream")
    return b"".join(chunks)


def bindings(core, threads):
    expand = load("admm_cg").expand16
    babel = import_module("nitorch.io.volumes.babel.array")
    upstream = core._read_image

    def read(data, device="cpu", is_ct=False):
        if not isinstance(data, str) or not data.endswith(".nii.gz") or str(device) != "cpu":
            return upstream(data, device, is_ct)
        path = Path(data).absolute()
        with file_errors(path):
            raw = decompress(path.read_bytes())
            file = upstream.__globals__["map"](data)
            proxy = file._image.dataobj
            if not eligible(raw[:352], proxy):
                return upstream(data, device, is_ct)
            if len(raw) != prod(proxy.shape) * 2 + 352:
                raise ValueError("incorrect NIfTI payload length")
            buf = torch.empty(tuple(reversed(proxy.shape)), device="cpu", dtype=torch.float32)
            expand(raw, check(buf), buf.numel(), float(file.slope), threads)
            dat = buf.permute(2, 1, 0)
            return (
                dat,
                tuple(dat.shape),
                file.affine.double(),
                str(path),
                str(path.parent),
                path.name,
                file,
                bool(is_ct),
            )

    def write(dat, fname, bids=False, mat=None, file=None, dtype="float32", do_print=False):
        def original():
            return core._write_image(dat, fname, bids, mat, file, dtype, do_print)

        if bids or file is None or not fname.endswith(".nii.gz") or mat is None:
            return original()
        proxy = file._image.dataobj
        header = file._image.header.copy()
        metadata = file.metadata()
        metadata["affine"] = mat
        header.set_data_shape(tuple(dat.shape))
        header = babel.metadata_to_header(header, metadata, shape=tuple(dat.shape))
        header.set_data_dtype(np.int16)
        slope, inter = header.get_slope_inter()
        header.set_slope_inter(slope or 1.0, inter or 0.0)
        hdr = io.BytesIO()
        header.write_to(hdr)
        if not eligible(hdr.getvalue(), proxy):
            return original()
        stripes = min(threads, dat.shape[2])

        def member(k):
            lo, hi = k * dat.shape[2] // stripes, (k + 1) * dat.shape[2] // stripes
            values = dat[:, :, lo:hi].numpy()
            if slope not in (1, None):
                values = values / slope
            stripe = values.astype("<i2", order="F")
            return codec.compress(stripe.T, level=0, flag=codec.COMP_GZIP)

        with atomic_write(fname) as fh, ThreadPoolExecutor(stripes) as pool:
            fh.write(codec.compress(hdr.getvalue(), level=0, flag=codec.COMP_GZIP))
            for chunk in pool.map(member, range(stripes)):
                fh.write(chunk)
        if do_print:
            print(f"Output saved to: {fname}")

    return SimpleNamespace(_read_image=read, _write_image=write)
