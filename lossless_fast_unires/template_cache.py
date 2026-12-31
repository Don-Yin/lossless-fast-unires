"""Validate the two fixed sampling levels before uploading any cache arrays."""

import numpy as np
import torch
from ._files import file_errors

LEVELS = {3: (66, 105, 109), 1.5: (99, 157, 163)}


def validate(arrays):
    schema = {
        "shape": (np.int64, (3,)),
        "mat": (np.float64, (4, 4)),
        "final": (np.uint8, tuple(torch.get_rng_state().shape)),
        "version": (np.dtype(f"U{len(torch.__version__)}"), ()),
    }
    for level, dims in LEVELS.items():
        schema[f"grid{level}"] = (np.float32, (*dims, 3))
        schema[f"code{level}"] = (np.int32, dims)
    if set(arrays) != {*schema, "table"}:
        raise ValueError("unexpected template cache fields")
    for key, (dtype, dims) in schema.items():
        a = arrays[key]
        if a.dtype != dtype or a.shape != dims or not a.flags.c_contiguous:
            raise ValueError(f"invalid cache array: {key}")
    if str(arrays["version"]) != torch.__version__ or tuple(arrays["shape"]) != (197, 314, 325):
        raise ValueError("recompile template for this Torch version and atlas")
    if not np.isfinite(arrays["mat"]).all():
        raise ValueError("invalid atlas affine")
    for level in LEVELS:
        code = arrays[f"code{level}"]
        grid = arrays[f"grid{level}"]
        if code.size > 2**24 or code.min() < 0 or code.max() >= 1024 or not np.isfinite(grid).all():
            raise ValueError("invalid template codes or grid")
    table = arrays["table"]
    if table.ndim != 2 or table.shape[1] != 2 or table.dtype != np.int32 or not table.flags.c_contiguous:
        raise ValueError("invalid lookup table layout")
    n = len(table)
    if not 1 <= n <= 2**32 or n & (n - 1) or not (table[:, 0] == 0).any():
        raise ValueError("expected non-full power-of-two lookup table")


def read(path):
    with file_errors(path), path.open("rb") as stream:
        archive = np.load(stream, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("expected a template NPZ archive")
        with archive:
            arrays = dict(archive)
        validate(arrays)
        return arrays
