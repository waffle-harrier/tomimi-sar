# TOMIMI — Memory-Aware Generalized Block Range-Doppler SAR Focusing Engine (Vitis HLS / UltraScale+)

**Author:** Kalasani Dhanush Reddy (`123ec0010@iiitk.ac.in`), Department of Electronics and Communication Engineering, IIITDM Kurnool

**TOMIMI** is a block-based, memory-aware Range-Doppler Algorithm (RDA) Synthetic Aperture Radar (SAR) stripmap focusing pipeline spanning a deterministic `float64` Python golden reference and Vitis HLS 2026.2 streaming hardware kernels (`K0`–`K3`). The central engineering thesis is that **fusing stages on chip, transposing intermediates into burst-aligned `16 × 64` complex tiles, and tailoring block-floating-point (BFP) / fixed-point precision per stage** minimizes off-chip DDR4 traffic while maintaining strict focusing fidelity across both simulated scenarios (`S-A`..`S-D`) and real spaceborne RADARSAT-1 Vancouver stripmap data (`CDdata1.mat`).

> **Estimate Disclaimer:** No physical FPGA board is available. All hardware clock frequency (`Fmax`), latency, LUT/FF/DSP/BRAM/URAM utilization, and DDR4 transfer figures reported here are **estimates** from Vitis HLS `csynth`, Vivado `xsim` C/RTL co-simulation, or analytical traffic modeling (`tools/traffic.py`), never measured FPGA hardware performance. Only Python CPU timings and algorithm/C-simulation image metrics are measured on the host.

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Generalized Stripmap RDA Capabilities](#2-generalized-stripmap-rda-capabilities)
3. [Design Decisions & Target Device Budget](#3-design-decisions--target-device-budget)
4. [Corner-Turn DDR4 Traffic Modeling](#4-corner-turn-ddr4-traffic-modeling)
5. [Fixed-Point & BFP Precision Study](#5-fixed-point--bfp-precision-study)
6. [HLS Synthesis, Co-Simulation, Benchmarks & Bottleneck Analysis](#6-hls-synthesis-co-simulation-benchmarks--bottleneck-analysis)
7. [Visual & Quantitative Verification Results (Simulated & RADARSAT-1)](#7-visual--quantitative-verification-results-simulated--radarsat-1)
8. [Limitations & Open Deviations](#8-limitations--open-deviations)
9. [Repository Layout & Reproducibility](#9-repository-layout--reproducibility)

---

## 1. System Architecture

TOMIMI replaces a naive 5-kernel, 10-transfer DDR row-major pipeline with a **2-compute-kernel fused architecture (`K1` → `K3`/`K2`)** performing **4 block-sized DDR transfers**:

```text
DDR4 Raw Block (int16 I/Q, 128-bit AXI)
  │  [Transfer 1: Burst Read]
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ K1: Range Compression + Corner-Turn Tile Packer (k1_range_compress)       │
│  [hls::fft 24b Fwd] ─► [x Hr(f_tau) w/ Opt-1 SRC] ─► [hls::fft 24b Inv]    │
│  ─► [Per-Line BFP-16 Normalize] ─► [strip_buf: 32 URAMs, 16x64 Transpose]  │
└────────────────────────────────────────────────────────────────────────────┘
  │  [Transfer 2: 16x64 Tile Write (4 KiB/tile) + row_exp]
  ▼
DDR4 Tiled Intermediate Cube (BFP-16: int16 I/Q + row_exp)
  │  [Transfer 3: Rolling Tile Read]
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ K2: Corner-Turn Azimuth Focusing Engine (k2_azimuth_focus)                │
│  [5-Slot Rolling rd_buf (80 cols, 40 URAMs, packed_2iq16, bulk_tile_off)] │
│  ─► [hls::fft 24b Az Fwd] ─► [DATAFLOW: 8-Tap Sinc RCMC ─► Hyperbolic MF]  │
│  ─► [hls::fft 24b Az Inv] ─► [tile_out_cols (8 URAMs) + col_exp]           │
└▲───────────────────────────────────────────────────────────────────────────┘
 │   axis: (f_dc[R], Ka[R], r0[R])
┌┴───────────────────────────────────────────────────────────────────────────┐
│ K3: Parameter Table Loader (k3_param_loader)  ◄── DDR4 Parameter Tables    │
└────────────────────────────────────────────────────────────────────────────┘
  │  [Transfer 4: Focused Image Write]
  ▼
DDR4 Output Complex Image (BFP-16 + col_exp)
```

Stretch kernel **`K0` (`k0_baq_decode`)** decodes 4-bit sign-magnitude BAQ compressed words (`m_axi` input → `hls::stream` `axis` output).

---

## 2. Generalized Stripmap RDA Capabilities

Both the `float64` Python golden pipeline (`golden/rda/processor.py`) and the C++ HLS kernels share one unified, non-forked algorithmic formulation capable of blindly processing arbitrary stripmap geometries:

1. **Signed Chirp Polarity (`chirp_sign ∈ {+1, -1}`):** Parameterizes both up-chirps and down-chirps across simulated test scenarios and real sensors (`chirp_sign = -1` on RADARSAT-1).
2. **Blind Multi-PRF Doppler Ambiguity Resolution (`golden/rda/estimation.py`):** Estimates baseband centroid $f_{dc,bb}$ via Average Cross-Correlation Coefficient (ACCC) and resolves integer PRF ambiguity $M_{\text{amb}}$ when $|f_{dc}| > \text{PRF}/2$ by maximizing focused sub-swath contrast ($\sigma/\mu$). On RADARSAT-1 `CDdata1.mat` ($\text{PRF} = 1256.98\text{ Hz}$), blind estimation recovers $M_{\text{amb}} = -6$ ($f_{dc} \approx -7.1\text{ kHz}$).
3. **Hyperbolic RCMC & Rolling Bulk-RCM Offset:** Computes exact hyperbolic range cell migration $\Delta r(f, R_0) = \frac{R_0}{\Delta r_s}(1/D(f) - 1)$ with $D(f) = \sqrt{1 - \beta^2}$, shifting `K2` tile reads by `bulk_tile_off = floor(bulk_rcm_bins / 16)` so large scene range walk (`71.4–102.9` bins on RADARSAT-1) remains inside the compact `80`-column (`5 × 16`) URAM rolling buffer (`+7.4..+38.9` differential bins).
4. **Cancellation-Free Hyperbolic Azimuth Matched Filter:** Evaluates the exact hyperbolic phase algebraically factored around $f_{\text{rel}} = f_{\text{dop}} - f_{dc}$, eliminating catastrophic `float32` subtraction of large $4\pi R_0 / \lambda$ constants while incorporating the $D(f_{dc})^3$ squint factor in $K_a$.
5. **Secondary Range Compression (SRC):** Golden mode applies full 2-D frequency-domain SRC (`apply_src_2d`); hardware vector generation folds Option-1 centroid SRC ($K_{\text{src}}(f_{dc}, R_{0,\text{center}})$) directly into `K1`'s range matched filter `H_r` with zero extra FPGA logic.

---

## 3. Design Decisions & Target Device Budget

Full rationale and running assumptions are tracked in [`DECISIONS.md`](DECISIONS.md) and [`docs/device_budget.md`](docs/device_budget.md).

| ID | Decision | Chosen Option | Summary |
| :--- | :--- | :--- | :--- |
| **D1** | Contribution framing | Complete block engine + corner-turn emphasis | End-to-end `K1 + K2 + K3 + K0` + Python golden suite with fused vs. naive DDR analysis. |
| **D2** | Accuracy thresholds | Provisional thresholds (Sec. 7.3) | `NMSE <= -40 dB`, `PSLR deg <= 1.0 dB`, `3-dB res change <= 2.0%`, `pos err <= 0.1 px`. |
| **D3** | RCMC method | 8-tap sinc (`sinc8`), 32 phases, Q1.14 LUT | Parameterizable `sinc4`/`linear`/`nearest` in golden; CSA (`csa.py`) implemented as M9 cross-check. |
| **D4** | FFT source | Vendor `hls_fft.h` (`hls::fft`) | `pipelined_streaming_io`, `block_floating_point`, valid mantissa widths `{8,16,24,32,40}`. |
| **D5** | Target part (**Spec Deviation**) | **`xcku5p-ffvb676-2-e`** primary; **`xcku3p-ffva676-2-e`** secondary | `zynquplus` packages (`xczu7ev`) are absent in the local Vivado 2026.2 BASIC license install; `xcku5p` provides equivalent 16nm UltraScale+ fabric (`64` URAMs, `960` BRAM_18K, `1,824` DSP48E2, `216,960` LUTs, `433,920` FFs). |

---

## 4. Corner-Turn DDR4 Traffic Modeling

Analytical estimates from `tools/traffic.py` ([`docs/results/traffic_report.md`](docs/results/traffic_report.md)) assuming 64-bit DDR4-2400 (`19.2 GB/s` datasheet peak), `N_range = 2048`, `N_ap = 955`, and `4 B/sample` `BFP-16`:

### Block-Size Sweep (`N_fft` in `{2048, 4096, 8192}`)

| `N_fft` | `N_valid` | Block Eff | Fused / Block | Naive / Block | Reduction | K2 Buf (`G=32,H=16,4B`) | Est Time / Block @ 65% eff | 8k × 8k Scene (Fused vs Naive) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2048 | 1093 | 53.4% | 56.54 MiB | 152.54 MiB | 2.70× | 384 KiB | 4.75 ms | 1809.2 vs 4881.2 MiB |
| **4096** | **3141** | **76.7%** | **120.54 MiB** | **312.54 MiB** | **2.59×** | **768 KiB** | **10.13 ms** | **1446.5 vs 3750.5 MiB** |
| 8192 | 7237 | 88.3% | 248.54 MiB | 632.54 MiB | 2.55× | 1536 KiB | 20.88 ms | 1988.3 vs 5060.3 MiB |

- **`N_fft = 4096` is optimal** for full-scene DDR traffic (`1446.5 MiB` vs `3750.5 MiB`, a **2.59× reduction**).
- **DDR4-2400 Burst Efficiency Sweep (`N_fft = 4096`):** From `35%` (`6.72 GB/s`) to `85%` (`16.32 GB/s`), estimated fused transfer time per block spans **`18.81 ms` down to `7.74 ms`** (`10.13 ms` fused vs `26.26 ms` naive at `65%` burst efficiency). Tiled `16 × 64` blocks (`4 KiB` contiguous chunks) avoid the `<15%` row/page-miss collapse of untiled `8 KiB`-strided reads.

---

## 5. Fixed-Point & BFP Precision Study

One-stage-at-a-time quantization sweeps ([`docs/results/precision_report.md`](docs/results/precision_report.md), scenarios `S-A`..`S-D`, Size S) establish minimal word widths meeting Decision D2 (`<= -40 dB` NMSE):

- **Failing Configurations:** `int8` input I/Q (`-34.98 dB`), `int12` output image (`-35.27 dB`), `4-tap` exact RCMC (`-37.93 dB`), and `8-tap / 16-phase` RCMC LUT (`-35.91 dB`).
- **Selected `v1` Type Configuration:** `int16` input (`-83.22 dB` isolated), `BFP-24` Range/Azimuth FFTs (`-127.35` / `-121.97 dB`), `BFP-16` DDR tiled intermediate (`-79.45 dB`), **`8-tap / 32-phase / 16-bit` (`Q1.14`) RCMC LUT (`-41.93 dB`, dominant error contributor)**, `32-bit` phase + `512`-entry linear-interpolated sin/cos LUT (`-97.03 dB`), and `16-bit` complex output (`-58.22 dB`).

### Combined `v1` Precision Verification (`tools/precision_sweep.py`)

| Dataset | Worst NMSE (dB) | Max PSLR Deg (dB) | Max Res Change (%) | Max Pos Err (px) | Min SSIM | Meets D2? |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Size S (`S-A`..`S-D`) | **-41.87** | 0.112 | 0.007% | 0.0000 | 0.99999 | **PASS** |
| Size M (`S-A`, `S-C`) | **-40.89** | 0.005 | 0.006% | 0.0000 | 1.00000 | **PASS** |

---

## 6. HLS Synthesis, Co-Simulation, Benchmarks & Bottleneck Analysis

### Vitis HLS 2026.2 Synthesis & Vivado `xsim` Co-Simulation (`xcku5p-ffvb676-2-e`, Target `300 MHz`)

Full synthesis reports are archived in [`hls/reports/`](hls/reports) and summarized in [`docs/results/verification_summary.md`](docs/results/verification_summary.md):

| Kernel | Size | Est Clock / Fmax | Est Latency | LUTs (/216,960) | FFs (/433,920) | DSP (/1,824) | BRAM_18K (/960) | URAM (/64) | Cosim (`xsim`) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`K0`** (`k0_baq_decode`) | S (4 blk) | 2.433 ns (**411.0 MHz**) | 1.410 us..0.110 ms | 3,113 (1%) | 2,871 | 2 | 5 | 0 | **Pass** (829 cyc) |
| **`K1`** (`k1_range_compress`) | S (`256^2`) | 2.633 ns (**379.8 MHz**) | 1.273 ms (382,004 cyc) | 24,436 (11%) | 27,689 | 68 | 33 | 4 (6%) | **Pass** (549,934 cyc) |
| **`K1`** (`k1_range_compress`) | M (`4k×2k`) | 2.633 ns (**379.8 MHz**) | **0.149 s** (44,759,572 cyc) | 32,056 (14%) | 36,637 | 104 | 63 | 32 (50%) | `NOT_RUN` |
| **`K2`** (`k2_azimuth_focus`) | S (`256^2`) | 3.239 ns (**308.7 MHz**) | 1.849..3.014 ms | 56,570 (26%) | 51,953 | 113 | 66 | 11 (17%) | **Pass** (1,031,398 cyc) |
| **`K2`** (`k2_azimuth_focus`) | M (`4k×2k`) | 3.239 ns (**308.7 MHz**) | **0.192..0.308 s** (57.6M..92.3M cyc) | 66,968 (30%) | 63,995 | 149 | 144 | **56 (87%)** | `NOT_RUN` |
| **`K3`** (`k3_param_loader`) | S (256 bin) | 2.433 ns (**411.0 MHz**) | 2.600 us (780 cyc) | 1,478 (<1%) | 1,238 | 0 | 2 | 0 | **Pass** (1,038 cyc) |

### Host CPU Baseline vs FPGA HLS Estimates ([`docs/results/benchmark_report.md`](docs/results/benchmark_report.md))

| Platform / Stage | Size | Latency / Block | Provenance |
| :--- | :--- | ---: | :--- |
| Host CPU (NumPy `float64`, RDA `sinc8`) | S (`256×256`) | 41.91 ms | **Measured** (local host) |
| Host CPU (NumPy `float64`, CSA) | S (`256×256`) | 19.68 ms | **Measured** (local host) |
| Host CPU (NumPy `float64`, RDA `sinc8`) | M (`4096×2048`) | **7,240.81 ms** | **Measured** (local host) |
| FPGA HLS `K1` (@ 379.8 MHz) | M (`4096×2048`) | 149.2 ms | Estimated (`csynth`) |
| FPGA HLS `K2` (@ 308.7 MHz) | M (`4096×2048`) | **192–308 ms** | Estimated (`csynth`) |
| DDR4-2400 Bound (Fused 4×, 120.54 MiB) | M (`4096×2048`) | **10.13 ms** | Estimated (`65%` eff, `traffic.py`) |
| DDR4-2400 Bound (Naive 10×, 312.54 MiB) | M (`4096×2048`) | 26.26 ms | Estimated (`65%` eff, `traffic.py`) |

### Current Throughput Bottleneck Analysis

While `K2` achieves a **23.5×–37.7× estimated speedup** over host CPU `float64` (`0.192–0.308 s` vs `7.241 s`), it runs ~19×–30× slower than the `10.13 ms` DDR4-2400 bound on `xcku5p`:
1. **Sequential Tile Schedule (`PROCESS_R_TILES`):** `load_and_fft_tile_col` (`65,637..330,334` cycles) and `FOCUS_16_COLS` (`366,544` cycles across 16 columns) execute sequentially per tile (`448,582..713,279` cycles/tile over 128 tiles in [`k2_M_csynth.rpt`](hls/reports/k2_M_csynth.rpt)) rather than ping-pong overlapping DDR tile fetches with azimuth focusing.
2. **RCMC/MF Pipeline Interval (`II=4`):** Dynamic 8-tap URAM reads across packed banks pipeline `RCMC_MF_DOPPLER` at `II=4` rather than `II=1`.
3. **URAM Ceiling on `xcku5p` (`56/64` URAMs = `87.5%`):** Even though DSPs (`8.2%`) and LUTs (`30.9%`) remain abundant, high URAM occupancy prevents trivial multi-lane duplication of `rd_buf` on `xcku5p`. Scaling to larger UltraScale+ parts or partitioning `rd_buf` across parallel lanes pushes execution back toward the DDR transfer bound.

---

## 7. Visual & Quantitative Verification Results (Simulated & RADARSAT-1)

All SAR images are rendered by `tools/render_images.py` using identical `(lo_db, hi_db)` calibrated log-magnitude bounds between Golden and HLS pairs so brightness and contrast are directly comparable.

### 7.1 Simulated Point Targets (`S-A`..`S-D`, Golden & HLS `K1->K3->K2`)

- **Golden IRF Quality ([`docs/results/m1_golden_report.md`](docs/results/m1_golden_report.md)):** Across all `21` targets in `S-A`..`S-D` (`S` and `M`), Taylor (`nbar=4, -35 dB`) achieves **0.0000 px position error**, **< 1.91% (Size S) / <= 0.55% (Size M)** 3-dB resolution error, and **-33.55..-34.62 dB** PSLR at Size M (theoretical Taylor PSLR `-35.17 dB`).
- **End-to-End `S_S-C` (`256×256`, `f_dc = 400 Hz`) Stage-by-Stage HLS C-Sim NMSE:**

| Pipeline Stage | `S_S-C` HLS vs Golden NMSE | Image Artifact |
| :--- | ---: | :--- |
| Stage 1: Range Compression (`K1`) | **-74.78 dB** | [`s_sc_hls_stage1_rc.png`](docs/results/images/s_sc_hls_stage1_rc.png) |
| Stage 2: Azimuth FFT (`K2`) | **-74.65 dB** | [`s_sc_hls_stage2_az_fft.png`](docs/results/images/s_sc_hls_stage2_az_fft.png) |
| Stage 3: 8-Tap Hyperbolic RCMC (`K2`) | **-42.76 dB** | [`s_sc_hls_stage3_rcmc.png`](docs/results/images/s_sc_hls_stage3_rcmc.png) |
| Stage 4: Azimuth Matched Filter (`K2`) | **-41.59 dB** | [`s_sc_hls_stage4_az_comp.png`](docs/results/images/s_sc_hls_stage4_az_comp.png) |
| Stage 5: Focused Complex Image (`K2`) | **-41.59 dB** | [`s_sc_hls_stage5_image.png`](docs/results/images/s_sc_hls_stage5_image.png) |

| `S_S-C` All 5 Stages: Golden (Left) vs HLS (Right) | `S_S-C` Focused: Golden vs HLS (`-41.59 dB`) | `M_S-C` (`4k×2k`) Focused Preview |
| :---: | :---: | :---: |
| ![S_S-C All 5 Stages Golden vs HLS](docs/results/images/s_sc_all5_golden_vs_hls.png) | ![S_S-C Golden vs HLS](docs/results/images/s_sc_golden_vs_hls.png) | ![M_S-C Stage 5 Focused](docs/results/images/m_sc_stage5_focused.png) |

In [`M_S-C`](docs/results/benchmark_report.md) (`4096 × 2048`), Vitis HLS C-simulation achieves **-41.48 dB NMSE** vs the `float64` golden image.

---

### 7.2 Real Spaceborne Validation: RADARSAT-1 Vancouver (`M_RAD1`, `CDdata1.mat`)

First, running the single unified `run_rda()` golden engine blindly across ambiguity and SRC configurations verifies generalized real-data focusing ([`docs/results/radarsat1_stress_test.md`](docs/results/radarsat1_stress_test.md)):

| Golden `run_rda()` Mode | `f_dc` (Hz) | Brightest `(az, rng)` | Peak / Median | Contrast | Range Res (m) | Range PSLR (dB) | Az Res (m) | Az PSLR (dB) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseband only (`M_amb=0`, `SRC=off`) | 0.0 | (928, 1054) | 85.7 | 1.064 | 33.58 | -11.50 | 15.65 | -2.55 |
| Blind `run_rda()` (`M_amb=-6`, `SRC=off`) | -7117.5 | (913, 733) | 609.3 | 1.490 | 6.65 | -11.40 | 9.82 | -18.67 |
| Blind `run_rda()` (`M_amb=-6`, `SRC=on`) | -7117.5 | (913, 733) | **604.6** | **1.491** | **6.61** | **-11.32** | **9.82** | **-18.93** |

Second, extracting all 5 intermediate and final C-simulation stages directly from **`K1 -> K3 -> K2`** on `M_RAD1` (`4096 × 2048`, measured across the active `1536 × 1536` Vancouver swath):

| Pipeline Stage (`M_RAD1` Active `1536×1536`) | HLS vs Golden (2-D SRC) NMSE | Notes |
| :--- | ---: | :--- |
| Stage 1: Range Compression (`K1`) | -15.51 dB | Expected delta: `K1` folds Option-1 centroid SRC into `H_r`; Golden applies SRC later via 2-D `apply_src_2d`. |
| Stage 2: Azimuth FFT (`K2`, cols `64..1535`) | **-39.12 dB** | Left 64 cols skipped via `bulk_tile_off = floor(71 / 16) = 4` tiles before RCMC pulls echoes back to col 0. |
| Stage 3: 8-Tap Hyperbolic RCMC (`K2`) | **-36.83 dB** | Full `71.4..102.9`-bin walk straightened inside the 80-column rolling URAM buffer. |
| Stage 4: Azimuth Matched Filter (`K2`) | **-37.87 dB** | Cancellation-free hyperbolic phase computed on the fly in `float32` / `512`-entry LUT. |
| Stage 5: Focused Complex Image (`K2`) | **-39.79 dB** | **`-42.58 dB`** is the Option-1 vs. 2-D SRC model difference (`-38.40 dB` over full padded `4k×2k`). |

#### RADARSAT-1 Raw & Golden Stages vs. Complete 5-Stage HLS Reconstruction

| Raw Echo `\|s(\tau, \eta)\|` | Golden Stage 1 (No SRC Yet) | Golden Stage 5 Focused (2-D SRC) | HLS Stage 5 Focused (`K1->K3->K2`) |
| :---: | :---: | :---: | :---: |
| ![RAD1 Raw](docs/results/images/rad1_raw.png) | ![RAD1 Golden S1](docs/results/images/rad1_stage1_rc.png) | ![RAD1 Golden S5](docs/results/images/rad1_stage5_focused.png) | ![RAD1 HLS S5](docs/results/images/rad1_hls_stage5_image.png) |

| HLS Stage 1 (`K1` + Opt-1 SRC) | HLS Stage 2 (`K2` Az FFT, 64-col skip) | HLS Stage 3 (`K2` Hyperbolic RCMC) | HLS Stage 4 (`K2` Az MF) |
| :---: | :---: | :---: | :---: |
| ![RAD1 HLS S1](docs/results/images/rad1_hls_stage1_rc.png) | ![RAD1 HLS S2](docs/results/images/rad1_hls_stage2_az_fft.png) | ![RAD1 HLS S3](docs/results/images/rad1_hls_stage3_rcmc.png) | ![RAD1 HLS S4](docs/results/images/rad1_hls_stage4_az_comp.png) |

| Side-by-Side Swath: Golden (Left) vs HLS (Right) | All 5 Stages Stack: Golden (Left) vs HLS (Right) |
| :---: | :---: |
| ![RAD1 S5 Comparison](docs/results/images/rad1_stage5_golden_vs_hls.png) | ![RAD1 All 5 Stages](docs/results/images/rad1_all5_golden_vs_hls.png) |

#### Burrard Inlet Vessel Target Zoom (`192 × 192` ROI around `(893, 733)`, 2× Upscaled)

| Golden `float64` Vessel ROI | HLS `K1->K3->K2` Vessel ROI | `+20 dB` Amplified Residual (`\|HLS - Golden\| × 10`) |
| :---: | :---: | :---: |
| ![RAD1 Vessel Golden](docs/results/images/rad1_vessel_golden.png) | ![RAD1 Vessel HLS](docs/results/images/rad1_vessel_hls.png) | ![RAD1 Vessel +20dB Residual](docs/results/images/rad1_vessel_err20db.png) |

The `+20 dB` amplified difference map confirms hardware residuals sit ~40+ dB below bright vessel hull returns, while near-range dispersion differences stem primarily from Option-1 centroid SRC (`K1`) versus azimuth-varying 2-D SRC (`apply_src_2d` in Golden).

---

## 8. Limitations & Open Deviations

1. **Target Part Deviation (`D5`):** Local `Vitis/Vivado 2026.2` (`BASIC` license) lacks `zynquplus` packages; synthesis and co-simulation target Kintex UltraScale+ `xcku5p-ffvb676-2-e` instead of Zynq UltraScale+ `xczu7ev-ffvc1156-2-e`.
2. **Size M RTL Co-Simulation (`NOT_RUN`):** Size S (`256×256`) passes full `xsim` C/RTL co-simulation for all 4 kernels (`K0`–`K3`). Size M (`4096×2048`) runs full `csynth` and C-simulation (`K1`, `K2`, `M_S-C`, `M_RAD1`); Size M RTL co-simulation is omitted due to `xsim` runtime constraints.
3. **Sentinel-1 Stripmap Data:** [`golden/rda/sentinel1.py`](golden/rda/sentinel1.py) and [`data/fetch_sentinel1.py`](data/fetch_sentinel1.py) are unit-tested against mocked metadata pending user Copernicus download (`sentinel1decoder` does not process IW/EW TOPS bursts).
4. **GPU (`cuFFT`) Baseline:** Not measured (`cupy`/`torch` not installed in `.venv`).
5. **No Physical Hardware Measurements:** No board bring-up, bitstream timing closure, or power/energy measurements exist.

---

## 9. Repository Layout & Reproducibility

### Directory Structure

```text
tomimi-sar/
  README.md  DECISIONS.md  requirements.txt  Makefile  .gitignore
  data/      fetch_sentinel1.py & dataset instructions (raw data gitignored)
  docs/      device_budget.md, results/ (Markdown reports + PNG images/)
  golden/    Python golden RDA/CSA package, estimator, quantizer, metrics, tests/
  hls/       include/, kernels/ (K0..K3 + trivial_check), tb/, scripts/, reports/
  tools/     traffic.py, precision_sweep.py, gen_vectors.py, benchmark.py,
             render_images.py, radarsat1_stress_test.py, verify.py
  vectors/   generated test vectors & HLS dumps (gitignored)
```

### Tool Versions (Verified Local Environment)

- **Vitis / Vivado:** `vitis-run v2026.2 (64-bit)` / `Vivado v2026.2 (64-bit)`, SW Build `6713330`
- **Python:** `3.12.10` (`numpy==2.5.5`, `scipy==1.18.1`, `pytest==9.2.0`, `sentinel1decoder==2.1.0`, `pandas==3.1.2`)

### Quick Start Commands

```powershell
# 1. Create virtualenv and install pinned Python dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run all 17 Python unit & integration tests (Golden RDA, CSA, Sentinel-1, RADARSAT-1)
.\.venv\Scripts\python.exe -m pytest golden/tests -v

# 3. Generate Size S and Size M binary test vectors (plus M_RAD1 if data/radarsat1/CDdata1.mat exists)
.\.venv\Scripts\python.exe -m tools.gen_vectors --size all

# 4. Run traffic modeling & precision sweep reports
.\.venv\Scripts\python.exe -m tools.traffic --out docs/results/traffic_report.md
.\.venv\Scripts\python.exe -m tools.precision_sweep --out docs/results/precision_report.md

# 5. Run Vitis HLS C-sim / C-synth / C-RTL Co-sim (requires Vitis 2026.2 in PATH or VITIS_RUN)
vitis-run --mode hls --tcl hls/scripts/run_k1.tcl
vitis-run --mode hls --tcl hls/scripts/run_k3.tcl
vitis-run --mode hls --tcl hls/scripts/run_k2.tcl

# 6. Render calibrated SAR PNG comparisons under docs/results/images/
.\.venv\Scripts\python.exe -m tools.render_images
```

See [`data/README.md`](data/README.md) for instructions on placing public RADARSAT-1 (`CDdata1.mat`) or Copernicus Sentinel-1 Level-0 stripmap archives under `data/`.
