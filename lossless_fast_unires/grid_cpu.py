from ._loader import load
"""CPU float32 inference operators, unbatched scalar images, TS zero/linear/no extrapolation."""
import ctypes as C
import math
import weakref
from pathlib import Path

import torch


class Shape(C.Structure):
    _fields_ = [(d, C.c_int) for d in 'xyz']


class Voxel(C.Structure):
    _fields_ = [(d, C.c_float) for d in 'xyz']


class Image(C.Structure):
    _fields_ = [('u', C.c_void_p), ('mat', C.c_void_p), ('s', Shape),
                ('lo', C.c_float), ('hi', C.c_float)]


def shape(s):
    dims = tuple(map(int, s))
    if len(dims) != 3 or min(dims) < 1 or math.prod(dims) >= 2**29 or max(dims) >= 2**24:
        raise ValueError(dims)
    return Shape(*dims)


def check(x):
    if (x.dtype != torch.float32 or x.device.type != 'cpu' or x.requires_grad
            or not x.is_contiguous() or x.is_neg() or x.layout != torch.strided):
        raise ValueError('requires contiguous CPU float32, no autograd or lazy negation')
    return x.data_ptr()


class Ops:
    def __init__(self, threads, fused=False):
        self.lib = load('grid_ops')
        self.lib.gridop.argtypes = [C.c_int, Shape, C.POINTER(Image), C.c_int, C.c_void_p, C.c_int, C.c_int]
        self.lib.push.argtypes = [Shape, C.POINTER(Image), C.c_void_p, C.c_int, C.c_int]
        self.lib.stencil.argtypes = [Shape, C.c_void_p, C.c_void_p, Voxel, C.c_int]
        self.lib.derivatives.argtypes = [*self.lib.stencil.argtypes, C.c_int]
        self.lib.derivatives.restype = None
        self.lib.gridop.restype = self.lib.push.restype = self.lib.stencil.restype = None
        if not 1 <= threads <= 256:
            raise ValueError(threads)
        self.nt, self.fused = threads, fused

    def apply(self, op, dims, observations):
        """observations: nonempty sequence of (data, 3x4 or 4x4 matrix, domain dimensions)."""
        items = list(observations)
        if not items or op not in range(5) or (op in (0, 1, 4) and len(items) != 1):
            raise ValueError('invalid operation or observation count')
        out = shape(dims)
        buffers = []
        for data, mat, domain in items:
            if tuple(mat.shape) not in ((3, 4), (4, 4)):
                raise ValueError(mat.shape)
            if op != 0 and tuple(data.shape) != tuple(dims if op == 2 else domain):
                raise ValueError(data.shape)
            lo, hi = (data.min().item(), data.max().item()) if op == 3 else (0., 0.)
            buffers.append(Image(None if op == 0 else check(data), check(mat), shape(domain), lo, hi))
        images = (Image * len(items))(*buffers)
        y = torch.empty(tuple(dims) + ((3,) if op == 0 else ()), dtype=torch.float32, device='cpu')
        if op == 4:
            self.lib.push(out, images, check(y), self.nt, self.fused)
        else:
            self.lib.gridop(op, out, images, len(items), check(y), self.nt, self.fused)
        return y

    def grid(self, mat, dims):
        return self.apply(0, dims, [(None, mat, dims)])

    def pull(self, x, mat, dims):
        return self.apply(1, dims, [(x, mat, x.shape)])

    def mask(self, y, fields):
        return self.apply(2, y.shape, [(y, mat, domain) for mat, domain in fields])

    def init(self, observations, dims):
        return self.apply(3, dims, [(x, mat, x.shape) for x, mat in observations])

    def push(self, x, mat, dims):
        return self.apply(4, dims, [(x, mat, x.shape)])

    def push_plan(self, src_shape, mat, out_shape):
        return PushPlan(self, src_shape, mat, out_shape)

    def gradient(self, x, vx):
        if len(vx) != 3:
            raise ValueError(vx)
        s = shape(x.shape)
        y = x.new_empty((3, *x.shape))
        self.lib.derivatives(s, check(x), check(y), Voxel(*vx), self.nt, 1)
        return y

    def divergence(self, g, vx):
        if len(vx) != 3 or g.ndim != 4 or g.shape[0] != 3:
            raise ValueError((vx, g.shape))
        y = g.new_empty(g.shape[1:])
        self.lib.derivatives(shape(y.shape), check(g), check(y), Voxel(*vx), self.nt, 0)
        return y

    def dtd(self, x, vx):
        if len(vx) != 3:
            raise ValueError(vx)
        y = torch.empty_like(x)
        self.lib.stencil(shape(x.shape), check(x), check(y), Voxel(*vx), self.nt)
        return y


class PushPlan:
    """Immutable geometry snapshot. Rebuild when the affine or either domain changes."""

    def __init__(self, ops, src_shape, mat, out_shape):
        if tuple(mat.shape) not in ((3, 4), (4, 4)) or not mat.isfinite().all():
            raise ValueError('expected finite affine')
        self._input, self._output = tuple(src_shape), tuple(out_shape)
        lib = ops.lib
        lib.make_plan.argtypes = [Shape, Shape, C.c_void_p, C.c_int, C.c_int]
        lib.make_plan.restype = C.c_void_p
        lib.drop_plan.argtypes = [C.c_void_p]
        lib.drop_plan.restype = None
        lib.plan_bytes.argtypes = [C.c_void_p]
        lib.plan_bytes.restype = C.c_size_t
        lib.apply_plan.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int]
        lib.apply_plan.restype = None
        self._nt, self._apply = ops.nt, lib.apply_plan
        self._handle = lib.make_plan(shape(self._input), shape(self._output), check(mat), ops.nt, ops.fused)
        if not self._handle:
            raise MemoryError('unsupported plane or insufficient memory')
        weakref.finalize(self, lib.drop_plan, self._handle)
        self.nbytes = lib.plan_bytes(self._handle)

    def push(self, x):
        if tuple(x.shape) != self._input:
            raise ValueError('incorrect source shape')
        y = x.new_empty(self._output)
        self._apply(self._handle, check(x), check(y), self._nt)
        return y
