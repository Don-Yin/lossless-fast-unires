"""Bind each library once. CUDA and CPU share ABI types, not library handles."""

import ctypes as ct
from functools import cache
from math import prod
from pathlib import Path
from collections import namedtuple

P, I, F = ct.c_void_p, ct.c_int, ct.c_float


class Shape(ct.Structure):
    _fields_ = [(d, I) for d in "xyz"]


class Voxel(ct.Structure):
    _fields_ = [(d, F) for d in "xyz"]


def shape(s):
    dims = tuple(map(int, s))
    if len(dims) != 3 or min(dims) < 1 or prod(dims) >= 2**29 or max(dims) >= 2**24:
        raise ValueError(dims)
    return Shape(*dims)


def check(x, device="cpu"):
    import torch

    if (
        x.dtype != torch.float32
        or x.device.type != device
        or x.requires_grad
        or not x.is_contiguous()
        or x.is_neg()
        or x.layout != torch.strided
        or (device == "cuda" and x.device.index != torch.cuda.current_device())
    ):
        raise ValueError(f"requires contiguous {device} float32, no autograd or lazy negation")
    return x.data_ptr()


_SIGNATURES = {
    "admm_cg": {
        "expand16": (None, [ct.c_char_p, P, ct.c_size_t, F, I]),
        "persistent": (I, [P] * 5 + [F] * 3 + [I] * 2 + [P]),
        "objective": (ct.c_double, [P] * 3 + [I] * 2),
        "stream": (None, [Shape] + [P] * 4 + [I] * 2),
    },
    "admm_base": {
        "rhs": (None, [P] * 5 + [F] * 2),
        "conv": (None, [P] * 3),
        "tiled": (None, [P] * 6 + [F] * 3 + [P]),
    },
    "grid_ops": {
        "gridop": (None, [I, Shape, P, P, I]),
        "make_plan": (P, [Shape, Shape, P, I]),
        "drop_plan": (None, [P]),
        "plan_bytes": (ct.c_size_t, [P]),
        "apply_plan": (None, [P] * 3 + [I]),
    },
    "atlas_r2": {
        "volume": (None, [P] * 3 + [I] * 6),
        "fused_v2": (I, [P] * 3 + [I] * 5 + [P] * 3),
    },
    "atlas_v4": {
        "pack4": (I, [P] + [I] * 3 + [P] * 2),
        "scan4": (I, [P] * 5 + [I] * 5 + [P] * 3),
        "entropy3": (None, [P] * 4 + [I]),
        "taylor4": (I, [P] * 2),
        "mask4": (None, [P, I, F, F, I]),
        "smooth4": (None, [P] * 4 + [I] * 2),
    },
    "gpu_unires": {
        "atlas": (I, [P, Shape, P, P, I] + [P] * 6 + [I]),
        "grid": (I, [P, Shape, Shape, P, P, I]),
        "plan": (I, [Shape, Shape, P, P, P]),
        "push": (I, [I] + [P] * 5),
        "conv": (I, [I, P, P, P, I]),
        "dtd": (I, [Shape, Voxel, P, P, F, F]),
        "reduce": (I, [P, I, I, I, P, P]),
        "volume": (I, [P, P, I, I, I, P, I]),
        "nmi": (I, [P] * 5 + [ct.c_uint, I]),
        "affine": (I, [P, P, I, P, P, P]),
    },
}


def _cuda_status(status, function, args):
    if status:
        raise RuntimeError(f"CUDA error {status} in {function.__name__}")
    return status


@cache
def load(name):
    path = Path(__file__).resolve().parent / "_native" / (name + ".so")
    try:
        library = ct.CDLL(str(path))
    except OSError as exc:
        command = "make CUDA=1" if name == "gpu_unires" else "make"
        raise RuntimeError(
            f"Cannot load {path.name}; run `{command}` in the source directory. {exc}"
        ) from exc
    functions = {}
    for symbol, (result, args) in _SIGNATURES[name].items():
        fn = ct.CFUNCTYPE(result, *args)((symbol, library))
        if name == "gpu_unires" and symbol != "affine":
            fn.__name__ = symbol
            fn.errcheck = _cuda_status
        functions[symbol] = fn
    return namedtuple(name, functions)(**functions)
