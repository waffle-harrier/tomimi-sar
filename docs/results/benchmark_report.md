# M9 Benchmark & Comparative Performance Report

## 1. Measurement & Estimation Provenance

- **Host CPU (Measured)**: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel (`Python 3.12.10`, `NumPy 2.5.5`)
- **HLS Target**: `xcku5p-ffvb676-2-e` (`Vitis HLS 2026.2`, `300 MHz` target / `200 MHz` fallback)
- **Reporting Rule**: CPU timings are **measured** on the local host; all FPGA latency, Fmax, resource, and DDR transfer times are **estimated** (from Vitis HLS `csynth`, `xsim` C/RTL `cosim`, and `tools/traffic.py`). No board power or energy figures are claimed.

## 2. CPU Baseline vs FPGA HLS Estimates

| Platform / Pipeline | Size | Kernel / Mode | Latency / Block | Data Type / Precision | Source |
| :--- | :--- | :--- | ---: | :--- | :--- |
| CPU (NumPy float64) | S (256x256) | RDA (`sinc8`) | 41.91 ms | float64 (complex128) | Measured (local host) |
| CPU (NumPy float64) | S (256x256) | CSA (stretch) | 19.68 ms | float64 (complex128) | Measured (local host) |
| CPU (NumPy float64) | M (2048x4096) | RDA (`sinc8`) | 7240.81 ms | float64 (complex128) | Measured (local host) |
| FPGA HLS K1 | M (2048x4096) | Range compress + tile write | 0.149 sec..0.149 sec (est @ 379.8 MHz) | `int16` in, `BFP-24` FFT, `BFP-16` tile | Estimated (`csynth`, `k1_M`) |
| FPGA HLS K2 | M (2048x4096) | Az FFT + RCMC + Az MF + IFFT | 0.192 sec..0.308 sec (est @ 308.7 MHz) | `BFP-16` tile, `BFP-24` FFT, `sinc8` | Estimated (`csynth`, `k2_M`) |
| DDR4-2400 Bound (Fused 4x) | M (2048x4096) | 120.54 MiB @ 65% eff (12.48 GB/s) | 10.13 ms (est) | 4 B/sample `BFP-16` | Estimated (`traffic.py`) |
| DDR4-2400 Bound (Naive 10x) | M (2048x4096) | 312.54 MiB @ 65% eff (12.48 GB/s) | 26.26 ms (est) | 4 B/sample `BFP-16` | Estimated (`traffic.py`) |

## 3. Corner-Turn & Precision Takeaways

- **DDR Traffic Reduction**: Fusing K1 (`range compress + tiled write`) and K2 (`tiled read + az FFT + RCMC + az MF + az IFFT`) reduces per-block DDR traffic at `N_fft=4096, N_range=2048` from `312.54 MiB` (naive 10 transfers) to `120.54 MiB` (4 transfers) — a **2.59x reduction** (`3750.5 MiB` vs `1446.5 MiB` across an `8192 x 8192` scene).
- **On-Chip Tiling**: Storing intermediate blocks as `16 range x 64 azimuth` tiles (`4 KiB` contiguous tile) allows K2 to maintain an 80-column rolling buffer (5 slots x 16 cols with `bulk_rcm_bins` offset and 2 samples/word URAM packing) in `56/64` URAMs of `xcku5p` while reading every intermediate tile from DDR strictly once.
- **Precision**: `BFP-24` FFTs + `BFP-16` tiled intermediate + `8-tap / 32-phase / 16-bit` RCMC LUT + `512-entry` on-the-fly sin/cos LUT achieves `-41.48 dB` NMSE on `M_S-C` (`4096 x 2048`) in Vitis HLS C simulation, beating the `-40 dB` D2 threshold, and `-38.40 dB` vs full 2-D-SRC float64 golden on real RADARSAT-1 Vancouver (`M_RAD1`, where Option-1 centroid SRC in `K1` vs 2-D SRC contributes `-42.58 dB` alone).

## 4. Stretch Items Implemented (M9)

- **On-the-fly Azimuth Reference Generation**: `k2_azimuth_focus` generates `W_az * exp(j*phase_hyp)` on the fly from 1-D `f_dc[R]`, `Ka[R]`, `r0[R]` streamed via `k3_param_loader` (`axis`), using a cancellation-free hyperbolic phase formula with multi-PRF Doppler unwrapping.
- **Chirp Scaling Algorithm (CSA) Variant**: Implemented in `golden/rda/csa.py` and verified against RDA (`SSIM > 0.99`).
- **BAQ Decoder Kernel (`k0_baq_decode`)**: Implemented in `hls/kernels/k0_baq_decode.cpp` (`m_axi` 4-bit sign-magnitude blocks -> `hls::stream` `axis` output).

## 5. Limitations & Open Deviations

1. **Target Part Deviation (Decision D5)**: Local `Vitis/Vivado 2026.2` (`BASIC` license) lacks `zynquplus` device packages; HLS synthesis and co-simulation target `xcku5p-ffvb676-2-e` instead of `xczu7ev-ffvc1156-2-e`. PS-PL DDR bandwidth numbers remain analytical estimates.
2. **Real Stripmap Validation (RADARSAT-1 & Sentinel-1)**: Validated end-to-end (blind ambiguity estimation, generalized `run_rda()`, and `K1->K3->K2` Size M C-sim on `M_RAD1`) on public Cumming & Wong RADARSAT-1 Vancouver (`CDdata1.mat`). Sentinel-1 loader (`golden/rda/sentinel1.py`) and download helper (`data/fetch_sentinel1.py`) are unit-tested against mocked metadata pending user Copernicus download.
3. **K2 RCMC/MF Pipeline Interval (`II=4`) & Option-1 SRC**: `k2_azimuth_focus` meets the `300 MHz` clock target (`308.7 MHz` estimated), with `RCMC_MF_DOPPLER` pipelined at `II=4` due to multi-slot dynamic bank indexing and floating-point arithmetic. Option-1 centroid SRC is folded into `K1` range matched filter `H_r`, whereas full azimuth-varying 2-D SRC (`apply_src_2d`) is modeled in Python.
4. **GPU (`cuFFT`) Baseline**: Not run (local environment has CUDA Toolkit 13.3 + RTX 3050 Laptop GPU, no Python `cupy`/`torch` installed in `.venv`).
5. **Hardware Measurements**: None (no FPGA board available; no power/energy or placed-and-routed bitstream measurements).
