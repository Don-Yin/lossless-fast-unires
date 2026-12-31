# Numerical validation

On 16 IXI T1-weighted scans, all **54 runs** matched their original UniRes CPU targets. Across 234 fields, the XOR bit count and maximum distance in units of last place (ULP) were both zero. In all 54 outputs the decompressed NIfTI-1 header (352 bytes including the extension flag) and voxel payload matched byte for byte. Gzip containers can differ.

## What the comparison covers

The benchmark used Intel Xeon Cascade Lake CPUs, an NVIDIA Tesla V100-SXM2 (32 GB), PyTorch 2.1.2+cu121 and the NiTorch TorchScript (TS) backend. These timings compare against the original TorchScript path, not a compiled NiTorch backend. Each run used seed 0 for Python, NumPy and PyTorch. CPU1 and CPU8 mean one and eight PyTorch threads, respectively. These two reference outputs can differ because floating-point reductions depend on partition order.

- **Registration**: registration to a common 1 mm grid with zero reconstruction updates. We compared the image, both affine matrices and the normalized 160 × 224 × 160 crop. The 16 scans ran on CPU8, in a batch of eight CPU1 workers, and on the V100 (48 runs).
- **Registration + super-resolution (SR)**: registration plus ten reconstruction updates for IXI002 on CPU1, CPU8 and V100. The comparison also included the image before field-of-view masking, auxiliary variables `z` and `w`, and the objective history.
- **SR only**: ten super-resolution updates for IXI012 on CPU8 and V100, without registration.
- **Denoising**: native-resolution denoising of IXI002 ran on CPU8 and converged after 27 of at most 512 updates. Both SR only and denoising omit the atlas and crop fields.

Each V100 run had two allocated CPU cores. It targeted CPU1 for registration and CPU8 for both SR cases. The original GPU timings below are speed comparisons only.

## Timings in seconds

| Profile | Original CPU | Accelerated CPU | Speedup |
| --- | ---: | ---: | ---: |
| Registration, CPU8, mean of 16 | 210.229 | 6.826 | 30.80× |
| Registration + SR, CPU1 | 1793.811 | 70.250 | 25.53× |
| Registration + SR, CPU8 | 645.783 | 12.341 | 52.33× |
| Denoising, CPU8 | 126.703 | 2.677 | 47.33× |
| SR only, CPU8 | 462.673 | 8.351 | 55.40× |

| Profile | Original V100 | Accelerated V100 | Speedup vs original V100 | CPU target |
| --- | ---: | ---: | ---: | --- |
| Registration, mean of 16 | 11.693 | 1.598 | 7.32× | CPU1 |
| Registration + SR | 26.423 | 5.077 | 5.20× | CPU8 |
| SR only | 11.976 | 4.527 | 2.65× | CPU8 |

Eight independent CPU1 workers finished the 16 scans in 87.094 seconds versus 1232.945 seconds for original UniRes (14.16×). This batch window includes cropping. Per-scan timings cover preprocessing and file I/O, excluding imports, verification, diagnostic CPU state copies and CUDA context creation. GPU measurements include synchronization and the first template load for each profile. Each case ran once; cohort ratios compare summed times.

## Version 1.0.1 CLI checks

Separately from the 54-run benchmark, we built version 1.0.1 from source in isolated directories and ran `IXI002-Guys-0828-T1.nii.gz` through the installed CLI. GCC 11.5.0 built five CPU libraries without warnings. CUDA 12.9 built the V100 library. All 23 tests passed. We also read back a multi-member output through ISA-L and compared all `(192, 256, 192)` values with NiBabel.

All five comparisons yielded zero differing bits, zero maximum ULP and identical 352-byte headers and voxel bytes. Each row represents a single run. CLI wall time includes process startup and imports. Preparing both GPU profiles took 12.359 seconds outside the run times below. Both cached CUDA runs used fresh empty `XDG_CACHE_HOME` directories and had no CPU atlas libraries available. Neither downloaded an atlas.

| Backend | Mode | Target | I/O | Preprocessing (s) | CLI wall (s) |
| --- | --- | --- | --- | ---: | ---: |
| Cascade Lake | Registration | CPU8 | ISA-L | 6.649 | 11.066 |
| Cascade Lake | Registration + SR | CPU8 | ISA-L | 12.544 | 16.966 |
| Cascade Lake | Registration | CPU8 | Original | 6.989 | 11.374 |
| V100 | Registration | CPU1 | ISA-L | 2.304 | 7.897 |
| V100 | Registration + SR | CPU8 | ISA-L | 5.653 | 11.630 |

## Rechecking an output

Use `lossless-fast-unires verify REF.nii.gz CAND.nii.gz`. This checks the output file only. It cannot inspect intermediate tensors or recover pre-quantization differences from integer voxels. The CLI counts all differing decompressed bits, including header bits. Its ULP value compares raw voxel encodings (integer steps for integer images). It returns success only for identical streams. These observations apply to the listed profiles, not arbitrary scans or software versions.
