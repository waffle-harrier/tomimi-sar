# Generalized RDA Pipeline Verification on RADARSAT-1 Vancouver (`CDdata1.mat`)

All rows below run through the **single unified `run_rda()` golden engine** (no dataset-specific processor).

## Generalized Capabilities Exercised

1. **Signed chirp FM rate (`chirp_sign = -1` / `+1`)** in `RadarParams` handles both up-chirps and down-chirps.
2. **Blind multi-PRF Doppler ambiguity estimator (`estimate_doppler_ambiguity`)** automatically resolves `M_amb = -6` (`f_dc = -7117.7 Hz`) from `ACCC` (`+424.1 Hz`) without ephemeris hints.
3. **Exact hyperbolic RCMC & beam-center hyperbolic azimuth MF** in `processor.py` handle arbitrary squint without azimuth wraparound or `|f_dc| < PRF/2` artificial bounds.
4. **2-D Secondary Range Compression (`apply_src_2d`)** corrects range-azimuth coupling in the 2-D frequency domain.

## Results (`run_rda()` on `CDdata1.mat`)

| Run Mode | `f_dc` (Hz) | Brightest `(az, rng)` | Peak / Median | Contrast | Range Res (m) | Range PSLR (dB) | Az Res (m) | Az PSLR (dB) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseband only (`M_amb=0`, `SRC=off`) | 0.0 | (928, 1054) | 85.7 | 1.064 | 33.58 | -11.50 | 15.65 | -2.55 |
| Blind `run_rda()` (`M_amb=-6`, `SRC=off`) | -7117.5 | (913, 733) | 609.3 | 1.490 | 6.65 | -11.40 | 9.82 | -18.67 |
| Blind `run_rda()` (`M_amb=-6`, `SRC=on`) | -7117.5 | (913, 733) | 604.6 | 1.491 | 6.61 | -11.32 | 9.82 | -18.93 |
