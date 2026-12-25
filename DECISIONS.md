# Architectural Decisions and Running Assumptions

## Open Decisions (Section 2.2)

| ID | Decision | Chosen Option | Rationale / Verification | Date |
| :--- | :--- | :--- | :--- | :--- |
| **D1** | Contribution framing | Complete block-level engine, with corner turn as the featured analysis | Matches spec default; delivers end-to-end K1 + K2 + K3 + host golden model while quantifying fused tiled corner-turn savings vs naive pipeline. | 2026-12-23 |
| **D2** | Accuracy thresholds | Provisional thresholds from Section 7.3 | PSLR degradation <= 1 dB; 3 dB resolution change <= 2%; NMSE <= -40 dB vs float64 golden; position error <= 0.1 pixel. | 2026-12-23 |
| **D3** | RCMC method | 8-tap sinc interpolation (`sinc8` default); CSA as M9 stretch goal | Supports arbitrary `sinc4`/`linear`/`nearest` config flags in golden model and 8-tap 32-phase LUT complex MAC in HLS K2. | 2026-12-23 |
| **D4** | FFT source | Vendor `hls_fft.h` (`hls::fft` IP wrapper, `pipelined_streaming_io`, `block_floating_point`) | Verified `C:\AMDDesignTools\2026.2\Vitis\include\hls_fft.h` exists in Vitis 2026.2 and supports `block_floating_point`, `natural_order`, and widths in {8, 16, 24, 32, 40}. | 2026-12-23 |
| **D5** | Target part (**Spec Deviation**) | **`xcku5p-ffvb676-2-e`** (Kintex UltraScale+) primary; **`xcku3p-ffva676-2-e`** secondary | Verified against `Vivado v2026.2` and `vitis-run v2026.2`: `zynquplus` (`xczu7ev-ffvc1156-2-e`, `xczu9eg-ffvb1156-2-e`) is not installed in the local AMDDesignTools 2026.2 BASIC license install (`HLS 200-1023`). User approved targeting `xcku5p-ffvb676-2-e` (closest 16nm UltraScale+ PL fabric) while keeping PS-PL `m_axi` + `s_axilite` interfaces and PS DDR traffic modeling. | 2026-12-23 |

---

## Running Assumptions List

1. **Tooling & Environment**:
   - Synthesis, C simulation, and C/RTL co-simulation run via `vitis-run v2026.2 (64-bit)` (SW Build 6713330) and `Vivado/xsim v2026.2`.
   - No FPGA board is available; all hardware numbers are `csynth` / `cosim` / analytical estimates, never measured hardware figures.
2. **PS-PL / DDR Bandwidth Modeling**:
   - Because the spec's system architecture models a Zynq UltraScale+ PS-PL DDR interface (Section 6.1, 6.5), `tools/traffic.py` parameterizes peak DDR bandwidth and sweeps burst efficiency (e.g., 50%–85%), explicitly reporting the assumed peak and effective bandwidth rather than claiming a fixed board measurement.
3. **`hls_fft.h` Bit-Width Constraint**:
   - `hls::fft` in Vitis 2026.2 requires `_FFT_INPUT_WIDTH` in `{8, 16, 24, 32, 40}` and `_FFT_OUTPUT_WIDTH == _FFT_INPUT_WIDTH` for `scaled` and `block_floating_point` modes. Therefore, range/azimuth HLS FFT configurations use 16-bit or 24-bit fixed-point / block-floating-point widths (matching Section 7.1's 18–24 bit target at 24-bit).
4. **Blocking & Tiling Dimensions**:
   - Azimuth FFT length `N_fft` is evaluated over `{2048, 4096, 8192}` in `tools/traffic.py`.
   - For HLS C/RTL co-simulation (size `S = 256 x 256`) and C simulation (size `M = 2048 x 4096`), kernels are parameterized cleanly via compile-time / header constants so both sizes share identical datapath logic.
5. **Azimuth Reference & Coordinate Convention**:
   - Forward FFT in NumPy corresponds to `exp(-j*2*pi*k*n/N)` (`fwd_inv = true` / `1` in `hls::fft`, verified against `hls_fft.h` in M5).
   - Doppler frequency axis is unwrapped around `f_dc` to `[f_dc - PRF/2, f_dc + PRF/2)`, supporting arbitrary multi-PRF centroids (`|f_dc| > PRF/2`).
6. **Generalization Across Chirp Polarity, High Squint, and Large RCM**:
   - `RadarParams` parameterizes `chirp_sign` (`+1` up-chirp, `-1` down-chirp), near-range anchor `r0_near`, and processed azimuth bandwidth `az_proc_bw`.
   - `golden/rda/estimation.py` provides `compute_ka_ephemeris` with the `D(f_dc)^3` squint factor and `estimate_doppler_ambiguity` (blind integer-PRF ambiguity resolution via focused image contrast).
   - Both `golden/rda/processor.py` and `hls/kernels/k2_azimuth_focus.cpp` use exact hyperbolic RCMC (`1/D(f) - 1`), cancellation-free hyperbolic azimuth matched filter phase `phase_hyp` (zero catastrophic cancellation in float32), and a 5-slot (80-column) packed-URAM rolling buffer shifted by integer tile offset `bulk_rcm_bins / TILE_R`.
   - Option-1 Range-Doppler SRC (evaluated at Doppler centroid `f_dc`) is folded into `K1`'s exported range matched filter `hr_f32.bin` when `enable_src=True`, while full 2-D `apply_src_2d` is modeled in `golden/rda/processor.py`.
