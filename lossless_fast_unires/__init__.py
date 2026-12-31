"""Single-observation UniRes acceleration for validated CPU and CUDA profiles."""

from .api import Engine, prepare_gpu_cache, preproc
from .parity import verify_nifti_parity

__version__ = "1.0.1"
__all__ = ["Engine", "prepare_gpu_cache", "preproc", "verify_nifti_parity", "__version__"]
