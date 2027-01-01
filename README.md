<p align="center"><img src="docs/figures/logo/banner.png" alt="" width="100%"></p>

# lossless-fast-unires

On 16 multi-site IXI T1 brain scans, atlas registration averaged **6.83 s** on 8 CPU cores (**30.8×** faster than original CPU8, 210.2 s) and **1.60 s** on a Tesla V100 (**7.32×** faster than original V100, 11.69 s; **131.6×** vs CPU8), with single-scan super-resolution and denoising accelerated **47.3× to 55.4×** on 8 CPU cores. All 54 / 54 runs, 234 / 234 output fields, and 54 / 54 decompressed NIfTI-1 files match their designated original UniRes (TorchScript) CPU reference bit for bit (CPU8 for CPU runs and V100 reconstruction; CPU1 for V100 registration).

![Mean registration time per scan across 16 multi-site IXI T1 brain scans: 210.2 s for original CPU8 (TorchScript) versus 6.83 s on 8 CPU cores and 1.60 s on Tesla V100 (original V100: 11.69 s)](docs/assets/benchmark-time.png)

## Build and run

Specializes one T1-weighted NIfTI-1 scan per call on validated IXI profiles (single-scan registration; reconstruction verified on `(256, 256, 150)` 5-tap geometries; see [How it works](docs/000-context.md)). Requires Linux x86-64 with AVX-512, GCC with OpenMP, GNU Make, Git, CPython 3.11 and PyTorch 2.1.2 (`cu121` build); optional CUDA acceleration targets Tesla V100 (`sm_70`, tested with CUDA 12.9).

```bash
python -m pip install setuptools==79.0.1 wheel versioneer
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.0 scipy==1.10.1 nibabel==4.0.2 \
  torch-interpol==0.3.0 appdirs wget tifffile matplotlib
python -m pip install isal==1.7.2                                    # optional fast gzip I/O

export NI_COMPILED_BACKEND=TS
python -m pip install --no-deps --no-build-isolation \
  'git+https://github.com/balbasty/nitorch.git@8067d60542642a39ab6c6eb5e1157373a9d3dcc3' \
  'git+https://github.com/brudfors/UniRes.git@a3c1f8122006ca01a25c15844533dd23b53a23ce'

make -j4                                                             # CPU kernels (use CUDA=0 to skip nvcc)
python -m pip install --no-deps --no-build-isolation -e .
python -m unittest discover -s tests -v
```

Run registration (`--max-iter 0`) or registration plus 1 mm super-resolution (`--max-iter 10`), then verify exact NIfTI-1 stream parity against the matching original CPU reference (`--no-fast-io` uses original gzip I/O):

```bash
SCAN=IXI002-Guys-0828-T1.nii.gz

lossless-fast-unires run --backend cpu --in "$SCAN" --out cpu-reg \
  --max-iter 0 --common-output --fast-io --threads 8

lossless-fast-unires prepare-gpu-cache --out templates
lossless-fast-unires run --backend cuda --in "$SCAN" --out gpu-reg \
  --max-iter 0 --common-output --fast-io --template-cache templates

lossless-fast-unires verify "$REF_NIFTI" "cpu-reg/u_$(basename "$SCAN")"
```

## End-to-end bitwise parity

![Paired original UniRes, fast output and exact zero difference maps across seven axial planes on the UniRes 1 mm common atlas grid for IXI002-Guys-0828-T1.nii.gz (visible outline marks the head mask; all voxels have zero difference)](docs/assets/bit-exact-parity.png)

## Benchmark summary

| Workload (IXI T1, Xeon Cascade Lake & Tesla V100, TorchScript baseline) | Original CPU | Accelerated | Speedup | Parity |
|:---|---:|---:|---:|:---|
| Registration, `1×8` CPU (`N = 16`, mean ± SD) | 210.23 ± 36.01 s | 6.83 ± 0.78 s | **30.80×** | 0 / 16 NIfTIs differ (vs CPU8) |
| Registration, `8×1` equal-core batch (`N = 16`, total) | 1,232.94 s | 87.09 s | **14.16×** | 0 / 16 NIfTIs differ (vs CPU1) |
| Registration, Tesla V100 (`N = 16`, mean ± SD) | 210.23 ± 36.01 s | 1.60 ± 0.27 s | **131.56×** (7.32× vs V100) | 0 / 16 NIfTIs differ (vs CPU1) |
| Registration + 1 mm SR, 1c CPU (`IXI002`, 10 steps) | 1,793.81 s | 70.25 s | **25.53×** | 0 bits differ (vs CPU1) |
| Registration + 1 mm SR, 8c CPU (`IXI002`, 10 steps) | 645.78 s | 12.34 s | **52.33×** | 0 bits differ (vs CPU8) |
| Registration + 1 mm SR, Tesla V100 (`IXI002`, 10 steps) | 645.78 s | 5.08 s | **127.19×** (5.20× vs V100) | 0 bits differ (vs CPU8) |
| 1 mm SR only, 8c CPU (`IXI012`, 10 steps) | 462.67 s | 8.35 s | **55.40×** | 0 bits differ (vs CPU8) |
| 1 mm SR only, Tesla V100 (`IXI012`, 10 steps) | 462.67 s | 4.53 s | **102.20×** (2.65× vs V100) | 0 bits differ (vs CPU8) |
| Native-resolution denoising, 8c CPU (`IXI002`, 27 steps) | 126.70 s | 2.68 s | **47.33×** | 0 bits differ (vs CPU8) |

| Read more | |
|---|---|
| [How it works](docs/000-context.md) | Geometry guards, Python API, offline GPU cache and kernel design |
| [Validation](docs/001-validation.md) | Full 54-run parity record (234 fields) and isolated `v1.0.1` CLI checks |
| [Licences](THIRD_PARTY_LICENSES.md) | MIT software, derived IXI figure (CC BY-SA 3.0) and original UniRes papers |
| [Citation](CITATION.cff) | How to cite this software (DOI [`10.5281/zenodo.25822075`](https://doi.org/10.5281/zenodo.25822075)) |

## Citation

```bibtex
@software{yin2026losslessfastunires,
  author    = {Yin, Don and Tsvetanov, Kamen A.},
  title     = {{lossless-fast-unires}: Bit-exact CPU and GPU acceleration for UniRes MRI preprocessing},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.1},
  doi       = {10.5281/zenodo.25822075},
  url       = {https://github.com/Don-Yin/lossless-fast-unires}
}
```

Software released under the [MIT License](LICENSE); derived IXI parity figure under [CC BY-SA 3.0](THIRD_PARTY_LICENSES.md). Original UniRes by Brudfors et al. ([arXiv:1909.01140](https://arxiv.org/abs/1909.01140)).
