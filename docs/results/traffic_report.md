# M3 DDR Traffic & Block-Size Exploration Report

> **Estimate Disclaimer:** All bandwidth and latency figures below are analytical DDR traffic lower-bound **estimates** assuming a 64-bit DDR4-2400 interface (`19.2 GB/s` datasheet peak) and stated burst efficiencies; no board hardware measurements were performed.

## 1. Block-Size Trade-Off (`N_fft` in `{2048, 4096, 8192}`, `N_range = 2048`, `N_ap = 955`)

| `N_fft` | `N_valid` | Block Eff | Fused / Block (MiB) | Naive / Block (MiB) | Traffic Reduction | K2 On-Chip Buf (`G=32,H=16,4B`) | Est Time / Block @ 65% eff (ms) | Scene 8k x 8k Fused (MiB) | Scene 8k x 8k Naive (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1093 | 53.4% | 56.54 | 152.54 | 2.70x | 384 KiB | 4.75 | 1809.2 | 4881.2 |
| 4096 | 3141 | 76.7% | 120.54 | 312.54 | 2.59x | 768 KiB | 10.13 | 1446.5 | 3750.5 |
| 8192 | 7237 | 88.3% | 248.54 | 632.54 | 2.55x | 1536 KiB | 20.88 | 1988.3 | 5060.3 |

## 2. Intermediate Precision Comparison (`N_fft = 4096`, `N_range = 2048`, `65%` burst efficiency)

| Intermediate Format | `B_interm` | Fused / Block (MiB) | K2 On-Chip Buf (`G=32,H=16`) | Fits 64 URAMs (2.25 MiB) on `xcku5p`? | Est Time / Block (ms) |
| :--- | ---: | ---: | ---: | :---: | ---: |
| 16-bit complex BFP (4 B/sample) | 4 B | 120.54 | 0.75 MiB | Yes | 10.13 |
| 24-bit complex BFP (6 B/sample) | 6 B | 152.54 | 1.12 MiB | Yes | 12.82 |
| FP32 complex (8 B/sample) | 8 B | 184.54 | 1.50 MiB | Yes | 15.51 |

## 3. Burst-Efficiency Sweep (`N_fft = 4096`, `N_range = 2048`, `B_s = 4 B`, Peak = `19.2 GB/s`)

| Burst Efficiency | Effective BW (GB/s) | Fused Block Time (ms, est) | Naive Block Time @ same eff (ms, est) | Fused 8k x 8k Scene Time (ms, est) |
| ---: | ---: | ---: | ---: | ---: |
| 35% | 6.72 | 18.81 | 48.77 | 225.70 |
| 50% | 9.60 | 13.17 | 34.14 | 157.99 |
| 65% | 12.48 | 10.13 | 26.26 | 121.53 |
| 75% | 14.40 | 8.78 | 22.76 | 105.33 |
| 85% | 16.32 | 7.74 | 20.08 | 92.94 |

## 4. Corner-Turn Tiling Impact

- **Untiled row-major azimuth read**: stride `2048 * 4 B = 8 KiB` per sample causes continuous DDR4 row/page misses if bursts are length 1 (`< 15%` effective BW).
- **Tiled `16 range x 64 azimuth` layout** (`4 KiB` contiguous tile): matches 4 KiB AXI4 burst boundary and DDR4 open-page locality, sustaining `65–80%` burst efficiency (`12.5–15.4 GB/s` effective on 64-bit DDR4-2400, or `3.1–3.8 GB/s` on a single 128-bit AXI port @ 300 MHz).
