"""Public interface. Use separate processes for independent thread/RNG state."""

import os
import random
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

from ._files import file_errors


def _validate_threads(threads):
    if threads is not None and (type(threads) is not int or threads not in (1, 8)):
        raise ValueError("Select one or eight reference threads")


def _runtime(cuda, threads):
    os.environ.setdefault("NI_COMPILED_BACKEND", "TS")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1" if cuda else str(threads)
    if cuda:
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    import numpy as np
    import torch

    if torch.__version__ != "2.1.2+cu121" or torch.backends.cpu.get_cpu_capability() != "AVX512":
        raise RuntimeError("Requires PyTorch 2.1.2+cu121 and an AVX-512 host; see docs/000-context.md")
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available")
    if torch.get_default_dtype() != torch.float32 or torch.empty(0).device.type != "cpu":
        raise RuntimeError("Requires float32 and CPU as PyTorch defaults")
    if cuda and torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("Requires the default CUDA stream")
    from nitorch._C import COMPILED_BACKEND

    if COMPILED_BACKEND != "TS":
        raise RuntimeError("Set NI_COMPILED_BACKEND=TS before importing NiTorch")
    torch.set_num_threads(threads)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    return torch


def prepare_gpu_cache(out, threads=None):
    _validate_threads(threads)
    _runtime(True, 1)
    from .gpu_engine import save_template

    save_template(out, (1, 8) if threads is None else (threads,))


class Engine:
    """Reusable configuration; each scan has a new solver and projection plan."""

    def __init__(self, backend="cpu", threads=None, fast_io=None, template_cache=None):
        if backend not in ("cpu", "cuda"):
            raise ValueError("Expected cpu or cuda")
        _validate_threads(threads)
        self.cuda = backend == "cuda"
        self.threads = threads
        self.fast_io = find_spec("isal") is not None if fast_io is None else fast_io
        self.template_cache = Path(template_cache).resolve() if template_cache else None
        self.seconds = None

    def preproc(self, scan, out, *, max_iter=0, vx=None, common_output=True):
        """Return the original UniRes result tuple and write the output image."""
        self.seconds = None
        _validate_threads(self.threads)
        if max_iter not in (0, 10, 512) or vx not in (None, 0, 1.0):
            raise ValueError("Expected 0, 10 or 512 iterations and 1 mm or native resolution")
        if max_iter == 512:
            if self.cuda or common_output or vx:
                raise ValueError("Denoising requires cpu, native resolution and common_output=False")
            vx = None
        elif vx == 0:
            raise ValueError("Use max_iter=512 for native-resolution denoising")
        else:
            vx = 1.0
        scan = Path(scan).absolute()
        if not scan.is_file():
            raise FileNotFoundError(scan)
        expected = 1 if self.cuda and max_iter == 0 else 8
        nt = expected if self.threads is None else self.threads
        if self.cuda and nt != expected:
            raise ValueError(f"This CUDA profile targets {expected} reference threads")
        torch = _runtime(self.cuda, nt)
        from . import cpu_engine

        settings = cpu_engine.run.settings()
        settings.device, settings.do_print, settings.dir_out = "cpu", 0, str(Path(out).resolve())
        settings.common_output, settings.vx, settings.max_iter = common_output, vx, max_iter
        Path(out).mkdir(exist_ok=True, parents=True)
        if self.cuda:
            from . import gpu_engine

            engine = gpu_engine.Engine(self.template_cache)
            torch.cuda.synchronize()
        else:
            engine = cpu_engine.Engine()
        if self.fast_io:
            from .fast_io import bindings

            engine.io = bindings(cpu_engine.core, 2 if self.cuda else nt)
        start = perf_counter()
        with file_errors(scan):
            result = engine.preproc([[str(scan)]], settings)
        if self.cuda:
            torch.cuda.synchronize()
        self.seconds = perf_counter() - start
        return result


def preproc(scan, out, *, max_iter=0, vx=None, common_output=True, **options):
    return Engine(**options).preproc(scan, out, max_iter=max_iter, vx=vx, common_output=common_output)
