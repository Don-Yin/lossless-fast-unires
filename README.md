<p align="center"><img src="docs/figures/logo/banner.png" alt="" width="100%"></p>

# lossless-fast-unires

**30.8× to 55.4× CPU and up to 131.6× GPU lossless speedup on UniRes MRI preprocessing** (210.2 s to 6.83 s on 8 CPU cores and 1.60 s on a Tesla V100 across 16 multi-site IXI T1 scans; 54 / 54 runs, 234 / 234 output fields and all 54 decompressed NIfTI-1 files bitwise identical to original UniRes).

![Mean time per scan across 16 multi-site IXI T1-weighted brain scans: 210.2 s for original UniRes versus 6.83 s on 8 CPU cores and 1.60 s on Tesla V100](docs/assets/benchmark-time.png)

## Build and run

Requires Linux x86-64 with AVX-512, GCC with OpenMP, GNU Make, CPython 3.11 and PyTorch 2.1.2 (`cu121` build); optional CUDA acceleration targets `sm_70+` (tested with CUDA 12.9 on Tesla V100). Install the pinned upstream dependencies with `--no-deps`, compile the native kernels, and install the CLI:

```bash
export NI_COMPILED_BACKEND=TS
python -m pip install --no-deps --no-build-isolation \
  'git+https://github.com/balbasty/nitorch.git@8067d60542642a39ab6c6eb5e1157373a9d3dcc3' \
  'git+https://github.com/brudfors/UniRes.git@a3c1f8122006ca01a25c15844533dd23b53a23ce'

make -j4                                        # CPU kernels (auto-builds CUDA if nvcc is on PATH)
python -m pip install --no-deps --no-build-isolation -e .
python -m unittest discover -s tests -v
```

Run atlas registration (`--max-iter 0`) or combined registration plus super-resolution (`--max-iter 10`), then verify exact NIfTI-1 parity:

```bash
lossless-fast-unires run --backend cpu --in "$SCAN" --out out_cpu \
  --max-iter 0 --common-output --fast-io --threads 8

lossless-fast-unires prepare-gpu-cache --out templates
lossless-fast-unires run --backend cuda --in "$SCAN" --out out_gpu \
  --max-iter 0 --common-output --fast-io --template-cache templates

lossless-fast-unires verify "$REF_NIFTI" "out_cpu/u_$(basename "$SCAN")"
```

## End-to-end bitwise parity

![Paired original UniRes, fast output and exact zero difference maps across seven canonical axial planes in MNI152 common space](docs/assets/bit-exact-parity.png)

## Benchmark summary

| Workload (IXI T1, Xeon Cascade Lake & Tesla V100) | Original CPU | Accelerated | Speedup | Parity |
|:---|---:|---:|---:|:---|
| Atlas registration, `1×8` CPU (`N = 16`, mean ± SD) | 210.23 ± 36.01 s | 6.83 ± 0.78 s | **30.80×** | 0 / 16 NIfTIs differ (vs CPU8) |
| Atlas registration, `8×1` equal-core batch (`N = 16`, total) | 1,232.94 s | 87.09 s | **14.16×** | 0 / 16 NIfTIs differ (vs CPU1) |
| Atlas registration, Tesla V100 (`N = 16`, mean ± SD) | 210.23 ± 36.01 s | 1.60 ± 0.27 s | **131.56×** (7.32× vs V100) | 0 / 16 NIfTIs differ (vs CPU1) |
| Registration + 1 mm super-resolution, 8c CPU (`IXI002`, 10 steps) | 645.78 s | 12.34 s | **52.33×** | 0 bits differ (vs CPU8) |
| Registration + 1 mm super-resolution, Tesla V100 (`IXI002`, 10 steps) | 645.78 s | 5.08 s | **127.19×** (5.20× vs V100) | 0 bits differ (vs CPU8) |
| 1 mm super-resolution only, 8c CPU (`IXI012`, 10 steps) | 462.67 s | 8.35 s | **55.40×** | 0 bits differ (vs CPU8) |
| 1 mm super-resolution only, Tesla V100 (`IXI012`, 10 steps) | 462.67 s | 4.53 s | **102.20×** (2.65× vs V100) | 0 bits differ (vs CPU8) |
| Native-resolution denoising, 8c CPU (`IXI002`, 27 steps) | 126.70 s | 2.68 s | **47.33×** | 0 bits differ (vs CPU8) |

| Read more | |
|---|---|
| [How it works](docs/000-context.md) | Full install sequence, CLI & Python API, and kernel design |
| [Validation](docs/001-validation.md) | 54-run parity record (234 fields) and isolated source-build CLI checks |
| [Licences](THIRD_PARTY_LICENSES.md) | MIT accelerator plus upstream UniRes, NiTorch, python-isal and IXI terms |
| [Citation](CITATION.cff) | How to cite this software (DOI [`10.5281/zenodo.25821254`](https://doi.org/10.5281/zenodo.25821254)) |

Released under the [MIT License](LICENSE).
