from ._loader import load
"""Pinned NiTorch TS/CPU. No module globals in upstream are mutated."""

import ctypes as ct
from importlib import import_module
from pathlib import Path
from types import FunctionType

import torch

costs = import_module('nitorch.tools.affine_reg._costs')
core = import_module('nitorch.tools.affine_reg._core')
align = import_module('nitorch.tools.affine_reg._align')
preproc = import_module('nitorch.tools.preproc')


def specialize(fn, **bindings):
    return FunctionType(fn.__code__, {**fn.__globals__, **bindings}, fn.__name__, fn.__defaults__, fn.__closure__)


class Histogram:
    def __init__(self, threads, gridless=False, kernel=None):
        self.kernel = kernel
        self.gridless = gridless and torch.__version__ == '2.1.2+cu121'
        self.saved_grid = None
        self.scratch = torch.empty((threads, 1024, 1024), dtype=torch.int32, device='cpu')
        self.hist = torch.empty((1024, 1024), dtype=torch.float32, device='cpu')
        self.level = None
        self.smo = None

    def counts(self, image, grid, fixed, raw=None, transform=None):
        if not (image.ndim == fixed.ndim == 3 and 0 < image.numel() < 2**31 and
                grid.shape == (*fixed.shape, 3) and 0 < fixed.numel() <= 2**24 and
                all(t.device.type == 'cpu' and t.dtype == torch.float32 for t in (image, grid, fixed))):
            return None
        if self.level is not fixed:
            self.fixed = fixed.contiguous().floor().int()
            self.level = fixed
        image = image.contiguous()
        if transform is not None:
            if transform.shape != (4, 4) or transform.device.type != 'cpu' or transform.dtype != torch.float32:
                return None
            transform = transform.contiguous()
            if self.saved_grid is not grid:
                self.planes = grid.movedim(-1, 0).contiguous()
                self.saved_grid = grid
            grid = self.planes
        else:
            grid = grid.contiguous()
        if raw is not None and (raw.shape != fixed.shape or raw.device.type != 'cpu' or
                                raw.dtype != torch.float32 or not raw.is_contiguous()):
            raise ValueError('raw must be contiguous float32 CPU with the fixed shape')
        bad = self.kernel(image.data_ptr(), grid.data_ptr(), self.fixed.data_ptr(),
                          *image.shape, fixed.numel(), len(self.scratch), self.scratch.data_ptr(),
                          self.hist.data_ptr(), None if raw is None else raw.data_ptr(),
                          None if transform is None else transform.data_ptr())
        return None if bad else self.hist
