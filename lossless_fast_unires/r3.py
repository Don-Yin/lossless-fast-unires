from ._loader import load
"""Periodic halo and exact VML bindings for the pinned Cascade Lake environment."""

import ctypes as ct
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter as clock

import numpy as np
import torch

from . import r2
from .fast import align, core, costs, preproc

native = load('atlas_v4')
native.scan3.argtypes = [ct.c_void_p]*5+[ct.c_int]*5+[ct.c_void_p]*3+[ct.c_int]
native.scan3.restype = ct.c_int
native.entropy3.argtypes = [ct.c_void_p]*4+[ct.c_int]
native.entropy3.restype = None
cpu = ct.CDLL(str(Path(torch.__file__).parent/'lib/libtorch_cpu.so'))
vml = getattr(cpu, 'vmsLog2', None)
if vml is not None:
    vml.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_longlong]
    vml.restype = None

configs = {'halo': 0, 'pair': 1, 'brick': 2, 'wide': 3, 'band': 2}


def prepare(image, brick):
    x, y, z = image.shape
    p = costs.F.pad(image[None, None], (0, 1, 0, 1, 0, 1), mode='circular')[0, 0]
    if brick:
        p = costs.F.pad(p, (0, -(z+1) % 4, 0, -(y+1) % 2, 0, -(x+1) % 2))
        a, b, c = p.shape
        p = p.reshape(a//2, 2, b//2, 2, c//4, 4).permute(0, 2, 4, 1, 3, 5)
    if p.numel() >= 2**30 or p.dtype != torch.float32 or p.device.type != 'cpu':
        raise ValueError('unsupported moving image')
    return p.contiguous()


class Halo(r2.Timed):
    def __init__(self, t, name):
        super().__init__(t, 'packed')
        self.name = name
        self.config = configs[name]
        if self.config != 3:
            self.scratch = torch.empty(self.scratch.shape, dtype=torch.int16)
        self.phases = (ct.c_double*4)()
        self.terms = torch.empty_like(self.hist)
        self.use_vml = vml is not None
        self.check_vml = True

    def reorder(self, fixed, grid0):
        if self.source is not fixed:
            f, g = super().reorder(fixed, grid0)
            if self.name == 'band':
                key = f.flatten().int() >> 8
                ix = torch.cat([torch.where(key == i)[0] for i in range(4)])
                f = f.flatten()[ix].view_as(f)
                g = g.reshape(-1, 3)[ix].view_as(g)
                self.tiles = f, g
            valid = f.floor().int()
            if valid.min() < 0 or valid.max() > 1023 or not g.isfinite().all():
                raise ValueError('invalid bins or grid')
            self.code = ((valid & 255) + ((valid >> 8) << 18)).contiguous()
            blocks = costs.F.pad(g.reshape(-1, 3), (0, 0, 0, -f.numel() % 512)).view(-1, 512, 3)
            self.box = torch.cat((blocks.amin(1), blocks.amax(1)), dim=1).contiguous()
            self.check_vml = True
        return self.tiles

    def counts(self, image, grid, fixed, raw=None, transform=None):
        if self.pool is None:
            self.pool = prepare(image, self.config >= 2)
        return super().counts(image, grid, fixed, raw, transform)

    def native(self, *args):
        if self.pool is None or not args[11] or args[10]:
            raise ValueError('only affine histogram mode supported')
        ret = native.scan3(self.pool.data_ptr(), args[1], self.code.data_ptr(), args[11],
                           self.box.data_ptr(), *args[3:10], self.phases, self.config)
        if not self.checked:
            expected = self.hist.clone()
            # Reference requires 32-bit scratch regardless of narrow native counters.
            tmp = torch.empty(self.scratch.shape, dtype=torch.int32)
            if r2.lib.fused_v2(*args[:8], tmp.data_ptr(), *args[9:], (ct.c_double*3)()) or not torch.equal(
                    expected, self.hist):
                raise ValueError(f'{self.name} histogram mismatch')
        for key, dt in zip(('zero', 'pull', 'merge', 'interior'), self.phases, strict=True):
            self.t[key] += dt
        self.t['blocks'] += len(self.box)
        return ret
