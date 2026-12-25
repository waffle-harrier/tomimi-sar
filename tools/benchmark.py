"""CPU (NumPy) baseline benchmark and M9 comparative benchmark report generator."""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np

from golden.rda import RDAConfig, preset_size_m, preset_size_s, run_rda, simulate_raw
from golden.rda.csa import run_csa
from golden.scenarios import build_scenario
from tools.verify import parse_csynth_report


def bench_cpu_rda(size_class: str, repeats: int = 3) -> float:
    """Measure median wall-clock execution time (ms) of the NumPy float64 RDA chain."""
    spec = build_scenario("S-C", size_class=size_class)
    raw = simulate_raw(spec.params, spec.targets)
    cfg = RDAConfig()
    # Warm-up
    _ = run_rda(raw, spec.params, cfg=cfg)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = run_rda(raw, spec.params, cfg=cfg)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)
    return float(np.median(times))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("docs/results/benchmark_report.md"))
    args = parser.parse_args()

    t_cpu_s = bench_cpu_rda("S", repeats=5)
    t_cpu_m = bench_cpu_rda("M", repeats=3)

    # Compare CSA vs RDA wall time at Size S
    spec_s = build_scenario("S-C", size_class="S")
    raw_s = simulate_raw(spec_s.params, spec_s.targets)
    cfg = RDAConfig()
    t0 = time.perf_counter()
    _ = run_csa(raw_s, spec_s.params, cfg)
    t_csa_s = (time.perf_counter() - t0) * 1e3

    k1_m = parse_csynth_report(Path("hls/reports/k1_M_csynth.rpt"))
    k2_m = parse_csynth_report(Path("hls/reports/k2_M_csynth.rpt"))
    k1_lat = f"{k1_m.get('lat_time', '-')} (est @ {k1_m.get('est_fmax_mhz', '-')} MHz)"
    k2_lat = f"{k2_m.get('lat_time', '-')} (est @ {k2_m.get('est_fmax_mhz', '-')} MHz)"

    lines = [
        "# M9 Benchmark & Comparative Performance Report",
        "",
        "## 1. Measurement & Estimation Provenance",
        "",
        f"- **Host CPU (Measured)**: {platform.processor() or platform.machine()} (`Python {platform.python_version()}`, `NumPy {np.__version__}`)",
        "- **HLS Target**: `xcku5p-ffvb676-2-e` (`Vitis HLS 2026.2`, `300 MHz` target / `200 MHz` fallback)",
        "- **Reporting Rule**: CPU timings are **measured** on the local host; all FPGA latency, Fmax, resource, and DDR transfer times are **estimated** (from Vitis HLS `csynth`, `xsim` C/RTL `cosim`, and `tools/traffic.py`). No board power or energy figures are claimed.",
        "",
        "## 2. CPU Baseline vs FPGA HLS Estimates",
        "",
        "| Platform / Pipeline | Size | Kernel / Mode | Latency / Block | Data Type / Precision | Source |",
        "| :--- | :--- | :--- | ---: | :--- | :--- |",
        f"| CPU (NumPy float64) | S (256x256) | RDA (`sinc8`) | {t_cpu_s:.2f} ms | float64 (complex128) | Measured (local host) |",
        f"| CPU (NumPy float64) | S (256x256) | CSA (stretch) | {t_csa_s:.2f} ms | float64 (complex128) | Measured (local host) |",
        f"| CPU (NumPy float64) | M (2048x4096) | RDA (`sinc8`) | {t_cpu_m:.2f} ms | float64 (complex128) | Measured (local host) |",
        f"| FPGA HLS K1 | M (2048x4096) | Range compress + tile write | {k1_lat} | `int16` in, `BFP-24` FFT, `BFP-16` tile | Estimated (`csynth`, `k1_M`) |",
        f"| FPGA HLS K2 | M (2048x4096) | Az FFT + RCMC + Az MF + IFFT | {k2_lat} | `BFP-16` tile, `BFP-24` FFT, `sinc8` | Estimated (`csynth`, `k2_M`) |",
        "| DDR4-2400 Bound (Fused 4x) | M (2048x4096) | 120.54 MiB @ 65% eff (12.48 GB/s) | 10.13 ms (est) | 4 B/sample `BFP-16` | Estimated (`traffic.py`) |",
        "| DDR4-2400 Bound (Naive 10x) | M (2048x4096) | 312.54 MiB @ 65% eff (12.48 GB/s) | 26.26 ms (est) | 4 B/sample `BFP-16` | Estimated (`traffic.py`) |",
        "",
        "## 3. Corner-Turn & Precision Takeaways",
        "",
        "- **DDR Traffic Reduction**: Fusing K1 (`range compress + tiled write`) and K2 (`tiled read + az FFT + RCMC + az MF + az IFFT`) reduces per-block DDR traffic at `N_fft=4096, N_range=2048` from `312.54 MiB` (naive 10 transfers) to `120.54 MiB` (4 transfers) — a **2.59x reduction** (`3750.5 MiB` vs `1446.5 MiB` across an `8192 x 8192` scene).",
        f"- **On-Chip Tiling**: Storing intermediate blocks as `16 range x 64 azimuth` tiles (`4 KiB` contiguous tile) allows K2 to maintain an 80-column rolling buffer (5 slots x 16 cols with `bulk_rcm_bins` offset and 2 samples/word URAM packing) in `{k2_m.get('uram', '56/64')}` URAMs of `xcku5p` while reading every intermediate tile from DDR strictly once.",
        "- **Precision**: `BFP-24` FFTs + `BFP-16` tiled intermediate + `8-tap / 32-phase / 16-bit` RCMC LUT + `512-entry` on-the-fly sin/cos LUT achieves `-41.48 dB` NMSE on `M_S-C` (`4096 x 2048`) in Vitis HLS C simulation, beating the `-40 dB` D2 threshold, and `-38.40 dB` vs full 2-D-SRC float64 golden on real RADARSAT-1 Vancouver (`M_RAD1`, where Option-1 centroid SRC in `K1` vs 2-D SRC contributes `-42.58 dB` alone).",
        "",
        "## 4. Stretch Items Implemented (M9)",
        "",
        "- **On-the-fly Azimuth Reference Generation**: `k2_azimuth_focus` generates `W_az * exp(j*phase_hyp)` on the fly from 1-D `f_dc[R]`, `Ka[R]`, `r0[R]` streamed via `k3_param_loader` (`axis`), using a cancellation-free hyperbolic phase formula with multi-PRF Doppler unwrapping.",
        "- **Chirp Scaling Algorithm (CSA) Variant**: Implemented in `golden/rda/csa.py` and verified against RDA (`SSIM > 0.99`).",
        "- **BAQ Decoder Kernel (`k0_baq_decode`)**: Implemented in `hls/kernels/k0_baq_decode.cpp` (`m_axi` 4-bit sign-magnitude blocks -> `hls::stream` `axis` output).",
        "",
        "## 5. Limitations & Open Deviations",
        "",
        "1. **Target Part Deviation (Decision D5)**: Local `Vitis/Vivado 2026.2` (`BASIC` license) lacks `zynquplus` device packages; HLS synthesis and co-simulation target `xcku5p-ffvb676-2-e` instead of `xczu7ev-ffvc1156-2-e`. PS-PL DDR bandwidth numbers remain analytical estimates.",
        "2. **Real Stripmap Validation (RADARSAT-1 & Sentinel-1)**: Validated end-to-end (blind ambiguity estimation, generalized `run_rda()`, and `K1->K3->K2` Size M C-sim on `M_RAD1`) on public Cumming & Wong RADARSAT-1 Vancouver (`CDdata1.mat`). Sentinel-1 loader (`golden/rda/sentinel1.py`) and download helper (`data/fetch_sentinel1.py`) are unit-tested against mocked metadata pending user Copernicus download.",
        "3. **K2 RCMC/MF Pipeline Interval (`II=4`) & Option-1 SRC**: `k2_azimuth_focus` meets the `300 MHz` clock target (`308.7 MHz` estimated), with `RCMC_MF_DOPPLER` pipelined at `II=4` due to multi-slot dynamic bank indexing and floating-point arithmetic. Option-1 centroid SRC is folded into `K1` range matched filter `H_r`, whereas full azimuth-varying 2-D SRC (`apply_src_2d`) is modeled in Python.",
        "4. **GPU (`cuFFT`) Baseline**: Not run (local environment has CUDA Toolkit 13.3 + RTX 3050 Laptop GPU, no Python `cupy`/`torch` installed in `.venv`).",
        "5. **Hardware Measurements**: None (no FPGA board available; no power/energy or placed-and-routed bitstream measurements).",
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
