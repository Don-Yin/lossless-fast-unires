from ._loader import load
"""CPU fast path for one fixed observation; construct a fresh Solver for each fit."""
import ctypes as ct
import os
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path
from time import perf_counter
from types import FunctionType, SimpleNamespace

import torch

up = import_module('unires._update')
project = import_module('unires._project')
get_gain = import_module('nitorch.core.optim').get_gain


class Volume(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in 'xyz'] + [('v'+k, ct.c_float) for k in 'xyz']


def native():
    lib = load('admm_base')
    ptr, real = ct.c_void_p, ct.c_float
    lib.rhs.argtypes = [ptr]*5 + [real]*2
    lib.conv.argtypes = [ptr]*4 + [ct.c_int]*2
    lib.tiled.argtypes = [ptr]*6 + [real]*3 + [ptr]
    lib.lhs.argtypes = [ptr]*3 + [real, real, ptr]
    lib.prox.argtypes = [ptr]*6 + [real]*3
    lib.finish.argtypes = [ct.c_int, ptr, ptr, ptr, real]
    lib.step.argtypes = [ct.c_int] + [ptr]*4 + [real]
    lib.direction.argtypes = [ct.c_int, ptr, ptr, real]
    for f in (lib.rhs, lib.conv, lib.tiled, lib.lhs, lib.prox, lib.finish, lib.step, lib.direction):
        f.restype = None
    return lib


class Timings:
    def __init__(self):
        self.enabled = bool(os.getenv('ADMM_PROFILE'))
        self.times = defaultdict(float)
        self.calls = Counter()

    def wrap(self, key, fn):
        if not self.enabled:
            return fn
        def timed(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            self.times[key] += perf_counter() - start
            self.calls[key] += 1
            return result
        return timed


class Solver:
    def __init__(self):
        self.timer = Timings()
        wrap = self.timer.wrap
        self.lib = native()
        self.vml = None
        self.round2 = True
        if self.round2 and torch.__version__ == '2.1.2+cu121' and torch.backends.mkl.is_available():
            cpu = ct.CDLL(str(Path(torch.__file__).parent / 'lib/libtorch_cpu.so'))
            self.vml = getattr(cpu,'vmsSqrt',None)
        for key in ['lhs','prox','finish','step','direction','rhs','tiled']:
            setattr(self.lib,key,wrap(key,getattr(self.lib,key)))
        self.sqrt = wrap('sqrt', torch.Tensor.sqrt_)
        self.grid = None
        self.rhs = None
        # Reuse both original projection branches, including scaling and conv.
        f = project._proj_apply
        ns = {**vars(project), 'affine_grid': self.cached_grid}
        ns['F'] = SimpleNamespace(conv3d=wrap('conv3d',project.F.conv3d),
                                  conv_transpose3d=wrap('conv_transpose3d',self.transpose))
        for k in ['grid_pull','grid_push']:
            ns[k] = wrap(k, ns[k])
        self.apply = FunctionType(f.__code__, ns, f.__name__, f.__defaults__)

    def transpose(self, data, weight, stride):
        # Pin dispatch to the measured oneDNN shape. Different layouts or
        # versions can select a different tap order, so keep reference UniRes elsewhere.
        if (self.vml is not None and torch.backends.mkldnn.enabled
                and torch.backends.cpu.get_cpu_capability() == 'AVX512'
                and data.shape == (1,1,48,48,48) and weight.shape == (1,1,9,9,5)
                and stride == (2,2,2) and data.dtype == weight.dtype == torch.float32
                and data.device.type == weight.device.type == 'cpu'):
            src = data.contiguous()
            w = weight.contiguous()
            result = data.new_empty((1,1,103,103,99))
            shape = (ct.c_int*9)(*src.shape[2:],*w.shape[2:],*stride)
            self.lib.conv(src.data_ptr(), w.data_ptr(), result.data_ptr(), shape, 1, 0)
            return result
        return project.F.conv_transpose3d(data,weight,stride=stride)
