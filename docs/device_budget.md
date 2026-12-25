# Target Device Resource Budget

> **Deviation Note (Decision D5):** The specification lists `xczu7ev-ffvc1156-2-e` (primary) and `xczu9eg-ffvb1156-2-e` (secondary). Verification against the installed `Vivado v2026.2` / `vitis-run v2026.2` (BASIC license) showed `zynquplus` device packages are not installed (`ERROR: [HLS 200-1023]`). Per user approval, HLS synthesis and C/RTL co-simulation target **`xcku5p-ffvb676-2-e`** (Kintex UltraScale+), the closest installed 16nm UltraScale+ architecture.

## 1. Installed Tool-Verified Resource Totals (`Vivado v2026.2`)

Queried directly from `Vivado v2026.2 (64-bit)` (`SW Build 6713330`) via `get_property` on part objects:

| Part | Family | LUTs | FFs | DSP48E2 | BRAM (36Kb) | BRAM (18Kb equiv) | URAM (288Kb) | On-Chip SRAM Total |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`xcku5p-ffvb676-2-e`** (Primary) | `kintexuplus` | 216,960 | 433,920 | 1,824 | 480 | 960 | 64 | 17.28 Mb BRAM + 18.43 Mb URAM = **35.71 Mb (~4.26 MiB)** |
| **`xcku3p-ffva676-2-e`** (Secondary) | `kintexuplus` | 162,720 | 325,440 | 1,368 | 360 | 720 | 48 | 12.96 Mb BRAM + 13.82 Mb URAM = **26.78 Mb (~3.19 MiB)** |

*Note on Zynq UltraScale+ spec reference (not installed locally):* `xczu7ev` is in the same 16nm UltraScale+ generation (with 96 URAMs / 312 BRAM36Ks / 1,728 DSP48E2s / 230,400 LUTs per AMD DS891); `xcku5p` has slightly more BRAMs (480 vs 312) and DSPs (1,824 vs 1,728) and fewer URAMs (64 vs 96), making URAM budgeting slightly tighter (64 x 288 Kb = 2.25 MiB URAM). Keeping K1 + K2 on-chip URAM/BRAM well within 64 URAMs / 480 BRAMs ensures comfortable fit on both `xcku5p` and `xczu7ev`-class fabric.

## 2. Clock Target

- **Primary target**: `300 MHz` (`period = 3.333 ns`)
- **Fallback target**: `200 MHz` (`period = 5.000 ns`)

## 3. Preliminary On-Chip Memory & Resource Sizing Guardrails

- **K1 (Range Compression)**:
  - Processes one range line (`N_r <= 2048` at size M, or `4096+`) at a time through `hls::fft` (forward) -> complex matched-filter multiply -> `hls::fft` (inverse) -> tiled write buffer.
  - Double-buffered tile writer (`16 range x 64 azimuth` or `32 x 64` complex samples = 1024 to 2048 samples per tile x 4 B = 4–8 KiB per tile buffer, plus `N_r` range-line buffers ~16–32 KiB) easily fits in < 10% of BRAM.
- **K2 (Azimuth FFT + RCMC + Azimuth MF + Azimuth IFFT)**:
  - Column-group processing: `G` range bins + `H` halo bins over `N_fft` azimuth lines.
  - Example (`N_fft = 4096`, `G = 32`, `H = 16`, `B_s = 4 B` for 16-bit complex BFP): `4096 * 48 * 4 B = 786,432 B` (~0.75 MiB), which fits in **22–24 URAMs** (out of 64 on `xcku5p`, i.e., ~37.5% URAM) or BRAM+URAM split.
  - Even with 24-bit complex (`6 B` or `8 B` aligned, ~1.5 MiB), it fits in ~43 URAMs (67% of `xcku5p` URAMs) if `G=32`, or ~22 URAMs if `G=16`.
