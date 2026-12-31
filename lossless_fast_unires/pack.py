from ._loader import load
"""Pinned 3-D smoothing and direct construction of the sampled jittered grids."""

import ctypes as ct
from pathlib import Path

import torch

from .fast import core, specialize

lib = load('atlas_r2')
lib.volume.argtypes = [ct.c_void_p]*3 + [ct.c_int]*6
lib.volume.restype = None


def grids(verify=False):
    random = None
    final = torch.get_rng_state()

    def sampled(dat, vx, samp, jitter=True, device='cpu'):
        nonlocal random, final
        if dat.device.type != 'cpu' or dat.ndim != 3 or not jitter:
            return core._get_dat_grid(dat, vx, samp, jitter, device)
        delta = torch.clamp(torch.tensor((samp,)*3).float() / vx, 1)
        strides = delta.round().int().tolist()
        sl = tuple(slice(None, None, s) for s in strides)
        # Both calls use seed 0, same shape and generator. Replay the final state too.
        torch.manual_seed(0)
        if random is None or random.shape != (*dat.shape, 3):
            random = torch.rand((*dat.shape, 3), dtype=torch.float32, device='cpu')
            final = torch.get_rng_state()
        else:
            torch.set_rng_state(final)
        axes = [torch.arange(0, n, s, dtype=torch.float32) for n, s in zip(dat.shape, strides, strict=True)]
        grid = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1)
        grid += random[sl]*delta
        if verify:
            _, ref = core._get_dat_grid(dat, vx, samp, jitter, device)
            if not torch.equal(ref.view(torch.int32), grid.view(torch.int32)) or not torch.equal(
                    final, torch.get_rng_state()):
                raise ValueError('sampled grid or RNG mismatch')
            print('PASS grid', samp, grid.shape)
        return dat[sl], grid
    return sampled


def smooth3(verify=False):
    class Native:
        @staticmethod
        def conv3d(src, kernel):
            if kernel.numel() == 1:
                return core.F.conv3d(src, kernel)
            if not (src.shape[:2] == kernel.shape[:2] == (1, 1) and src.ndim == kernel.ndim == 5 and
                    src.numel() < 2**31 and max(kernel.shape) == kernel.numel() and
                    all(t.device.type == 'cpu' and t.dtype == torch.float32 for t in (src, kernel))):
                raise ValueError('unsupported 3-D shape or dtype')
            axis = list(kernel.shape[2:]).index(kernel.numel())
            src, kernel = src.contiguous(), kernel.contiguous()
            shape = list(src.shape)
            shape[2+axis] -= kernel.numel()-1
            y = src.new_empty(shape)
            lib.volume(src.data_ptr(), kernel.data_ptr(), y.data_ptr(), *src.shape[2:],
                       axis, kernel.numel(), torch.get_num_threads())
            if verify:
                ref = core.F.conv3d(src, kernel)
                bad = (ref.view(torch.int32) != y.view(torch.int32)).sum().item()
                print('volume', shape, axis, kernel.numel(), 'mismatches', bad)
                if bad:
                    raise ValueError('volume convolution mismatch')
            return y
    return specialize(core._smooth_for_reg, F=Native)
