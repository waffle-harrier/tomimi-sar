# M4 Precision Study & Type Configuration v1

Acceptance thresholds (Decision D2 / Section 7.3): NMSE <= `-40 dB`, PSLR degradation <= `1.0 dB`, resolution change <= `2.0%`, position error <= `0.1 px`.

## 1. One-Stage-at-a-Time Sweep (Size S, worst case over S-A..S-D)

| Stage | Setting | Worst NMSE (dB) | Max PSLR Deg (dB) | Max Res Change (%) | Max Pos Err (px) | Min SSIM | Meets D2? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Input I/Q | int8 | -34.98 | 0.065 | 0.010% | 0.0000 | 0.99996 | FAIL |
| Input I/Q | int10 | -47.06 | 0.021 | 0.003% | 0.0000 | 1.00000 | PASS |
| Input I/Q | int12 | -59.16 | 0.003 | 0.001% | 0.0000 | 1.00000 | PASS |
| Input I/Q | int14 | -71.16 | 0.001 | 0.000% | 0.0000 | 1.00000 | PASS |
| Input I/Q | int16 | -83.22 | 0.001 | 0.000% | 0.0000 | 1.00000 | PASS |
| Range FFT/IFFT BFP | BFP-14b | -67.14 | 0.002 | 0.003% | 0.0000 | 1.00000 | PASS |
| Range FFT/IFFT BFP | BFP-16b | -79.16 | 0.001 | 0.000% | 0.0000 | 1.00000 | PASS |
| Range FFT/IFFT BFP | BFP-18b | -91.24 | 0.000 | 0.000% | 0.0000 | 1.00000 | PASS |
| Range FFT/IFFT BFP | BFP-20b | -103.23 | 0.000 | 0.000% | 0.0000 | 1.00000 | PASS |
| Range FFT/IFFT BFP | BFP-24b | -127.35 | 0.000 | 0.000% | 0.0000 | 1.00000 | PASS |
| Intermediate DDR | BFP-12b | -55.34 | 0.009 | 0.009% | 0.0000 | 1.00000 | PASS |
| Intermediate DDR | BFP-14b | -67.35 | 0.002 | 0.002% | 0.0000 | 1.00000 | PASS |
| Intermediate DDR | BFP-16b | -79.45 | 0.001 | 0.000% | 0.0000 | 1.00000 | PASS |
| Intermediate DDR | FP32 | -150.00 | 0.000 | 0.000% | 0.0000 | 1.00000 | PASS |
| Azimuth FFT/IFFT BFP | BFP-16b | -73.81 | 0.004 | 0.004% | 0.0000 | 1.00000 | PASS |
| Azimuth FFT/IFFT BFP | BFP-18b | -85.89 | 0.002 | 0.001% | 0.0000 | 1.00000 | PASS |
| Azimuth FFT/IFFT BFP | BFP-20b | -97.88 | 0.000 | 0.000% | 0.0000 | 1.00000 | PASS |
| Azimuth FFT/IFFT BFP | BFP-24b | -121.97 | 0.000 | 0.000% | 0.0000 | 1.00000 | PASS |
| RCMC taps | 4-tap exact | -37.93 | 0.139 | 0.233% | 0.0000 | 1.00000 | FAIL |
| RCMC taps | 8-tap exact | -150.00 | 0.000 | 0.000% | 0.0000 | 1.00000 | PASS |
| RCMC taps | 16-tap exact | -53.10 | 0.018 | 0.040% | 0.0000 | 1.00000 | PASS |
| RCMC LUT phases | 8-tap, 16 phases, 16b | -35.91 | 0.049 | 0.011% | 0.0000 | 0.99998 | FAIL |
| RCMC LUT phases | 8-tap, 32 phases, 16b | -41.93 | 0.110 | 0.005% | 0.0000 | 0.99999 | PASS |
| RCMC LUT phases | 8-tap, 64 phases, 16b | -47.98 | 0.013 | 0.001% | 0.0000 | 1.00000 | PASS |
| RCMC LUT phases | 8-tap, 128 phases, 16b | -53.92 | 0.025 | 0.001% | 0.0000 | 1.00000 | PASS |
| RCMC coeff bits | 8-tap, 32 phases, 10b | -41.45 | 0.110 | 0.041% | 0.0000 | 0.99999 | PASS |
| RCMC coeff bits | 8-tap, 32 phases, 12b | -41.90 | 0.110 | 0.010% | 0.0000 | 0.99999 | PASS |
| RCMC coeff bits | 8-tap, 32 phases, 14b | -41.92 | 0.110 | 0.004% | 0.0000 | 0.99999 | PASS |
| RCMC coeff bits | 8-tap, 32 phases, 16b | -41.93 | 0.110 | 0.005% | 0.0000 | 0.99999 | PASS |
| RCMC coeff bits | 8-tap, 32 phases, 18b | -41.93 | 0.110 | 0.005% | 0.0000 | 0.99999 | PASS |
| Ref phase LUT | 24b phase, 128-entry LUT | -72.75 | 0.001 | 0.001% | 0.0000 | 1.00000 | PASS |
| Ref phase LUT | 24b phase, 256-entry LUT | -84.76 | 0.001 | 0.000% | 0.0000 | 1.00000 | PASS |
| Ref phase LUT | 32b phase, 256-entry LUT | -84.76 | 0.001 | 0.000% | 0.0000 | 1.00000 | PASS |
| Ref phase LUT | 32b phase, 512-entry LUT | -97.03 | 0.000 | 0.000% | 0.0000 | 1.00000 | PASS |
| Ref phase LUT | 32b phase, 1024-entry LUT | -109.21 | 0.000 | 0.000% | 0.0000 | 1.00000 | PASS |
| Output image | int12 | -35.27 | 0.085 | 0.043% | 0.0000 | 0.99986 | FAIL |
| Output image | int14 | -47.30 | 0.024 | 0.012% | 0.0000 | 1.00000 | PASS |
| Output image | int16 | -58.22 | 0.005 | 0.003% | 0.0000 | 1.00000 | PASS |

## 2. Combined v1 Type Configuration Verification

Selected v1 configuration (satisfying D2 with margin and `hls_fft.h` `{16, 24}`-bit constraints):
- Input I/Q: `int16` (14b also passes; `int16` chosen for clean AXI alignment)
- Range FFT / IFFT: `BFP-24` (24-bit mantissa; `hls::fft` valid width)
- Intermediate DDR: `int16` I/Q + per-row exponent (`BFP-16`, 4 B/sample)
- Azimuth FFT / IFFT: `BFP-24` (24-bit mantissa)
- RCMC kernel: `8 taps`, `32 fractional phases`, `16-bit` coefficients (`Q1.14`)
- Azimuth reference phase: `32-bit` phase accumulator + `512`-entry sin/cos LUT with linear interpolation (v1 host table + M9 on-the-fly)
- Output image: `16-bit` complex

| Dataset | Worst NMSE (dB) | Max PSLR Deg (dB) | Max Res Change (%) | Max Pos Err (px) | Min SSIM | Meets D2? |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Size S (S-A..S-D) | -41.87 | 0.112 | 0.007% | 0.0000 | 0.99999 | PASS |
| Size M (S-A, S-C) | -40.89 | 0.005 | 0.006% | 0.0000 | 1.00000 | PASS |
