"""Resolve native kernels independently of the caller's working directory."""
import ctypes
from pathlib import Path


def load(name):
    path = Path(__file__).resolve().parent / '_native' / (name + '.so')
    try:
        return ctypes.CDLL(str(path))
    except OSError as exc:
        command = 'make CUDA=1' if name == 'gpu_unires' else 'make'
        raise RuntimeError(f'Cannot load {path.name}; run `{command}` in the source directory. {exc}') from exc
