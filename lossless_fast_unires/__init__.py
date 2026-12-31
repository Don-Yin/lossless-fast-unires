"""Single-observation UniRes acceleration for validated CPU and CUDA profiles."""
from .api import Engine, preproc
from .parity import verify_nifti_parity

__version__ = '1.0.0'
__all__ = ['Engine', 'preproc', 'verify_nifti_parity', '__version__']
