"""Float64 Golden Range-Doppler Algorithm (RDA) processor with per-stage dumps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .config import C_LIGHT, RDAConfig, RadarParams, RCMCKernel
from .estimation import generate_host_tables
from .simulator import build_chirp_replica
from .windows import make_window


@dataclass
class RDAResult:
    """Outputs of all five RDA processing stages plus host parameter tables."""

    stage1_rc: np.ndarray        # After range compression (n_az, n_range)
    stage2_az_fft: np.ndarray    # After azimuth FFT (n_az, n_range)
    stage3_rcmc: np.ndarray      # After RCMC (n_az, n_range)
    stage4_az_comp: np.ndarray   # After azimuth compression (n_az, n_range)
    stage5_image: np.ndarray     # Focused complex image (n_az, n_range)
    f_dc_table: np.ndarray       # Host f_dc[R] (Hz)
    ka_table: np.ndarray         # Host Ka[R] (Hz/s)
    doppler_axis: np.ndarray     # Unwrapped Doppler frequencies (n_az, n_range) or (n_az,)


def doppler_axis_hz(n_az: int, prf: float, f_dc: np.ndarray | float) -> np.ndarray:
    """Return unwrapped Doppler axis in [f_dc - PRF/2, f_dc + PRF/2).

    If f_dc is scalar, returns shape (n_az,). If 1-D array (n_range,), returns (n_az, n_range).
    """
    f_base = np.fft.fftfreq(n_az, d=1.0 / prf)
    if np.ndim(f_dc) == 0:
        f_c = float(f_dc)
        delta = ((f_base - f_c + 0.5 * prf) % prf) - 0.5 * prf
        return f_c + delta
    f_c = np.asarray(f_dc, dtype=np.float64)[None, :]
    delta = ((f_base[:, None] - f_c + 0.5 * prf) % prf) - 0.5 * prf
    return f_c + delta


def build_range_matched_filter(params: RadarParams, cfg: RDAConfig) -> np.ndarray:
    """Build 1-D range-compression frequency-domain filter H_r(f_tau).

    Uses a window-weighted chirp replica centered at t=0 so range sidelobes match
    the configured window without finite-TBP Fresnel edge ripple amplification.
    """
    n_r = params.n_range
    replica = build_chirp_replica(params)
    n_p = len(replica)
    w_time = make_window(
        cfg.range_window,
        n_p,
        taylor_nbar=cfg.taylor_nbar,
        taylor_sll_db=cfg.taylor_sll_db,
    )
    rep_win = replica * w_time

    # Zero-pad replica centered at sample 0 so matched filter has zero group-delay shift
    ref_buf = np.zeros(n_r, dtype=np.complex128)
    half = n_p // 2
    ref_buf[: n_p - half] = rep_win[half:]
    if half > 0:
        ref_buf[n_r - half :] = rep_win[:half]

    h_conj = np.conj(np.fft.fft(ref_buf))
    scale = 1.0 / float(n_p)
    return (h_conj * scale).astype(np.complex128)


def range_compress(
    raw: np.ndarray,
    params: RadarParams,
    cfg: RDAConfig,
) -> np.ndarray:
    """Stage 1: IFFT_r( FFT_r(s) * H_r(f_tau) )."""
    h_r = build_range_matched_filter(params, cfg)
    s_f = np.fft.fft(raw, axis=1)
    rc = np.fft.ifft(s_f * h_r[None, :], axis=1)
    return rc.astype(np.complex128)


def azimuth_fft(rc: np.ndarray) -> np.ndarray:
    """Stage 2: Azimuth FFT along slow-time axis 0."""
    return np.fft.fft(rc, axis=0).astype(np.complex128)


def build_sinc_lut(
    num_taps: int = 8,
    num_phases: int = 32,
) -> np.ndarray:
    """Precompute normalized Lanczos-windowed sinc interpolation table (num_phases, num_taps).

    For fractional shift mu in [0, 1), offset index k in [-(num_taps//2 - 1) .. num_taps//2].
    """
    half = num_taps // 2
    taps_offsets = np.arange(-half + 1, half + 1, dtype=np.float64)  # e.g. [-3,-2,-1,0,1,2,3,4]
    lut = np.zeros((num_phases, num_taps), dtype=np.float64)
    for p in range(num_phases):
        mu = p / float(num_phases)
        x = mu - taps_offsets
        s = np.sinc(x)
        win = np.where(np.abs(x) <= half, np.sinc(x / float(half)), 0.0)
        coeff = s * win
        coeff /= np.sum(coeff)
        lut[p, :] = coeff
    return lut


def rcmc(
    rd: np.ndarray,
    params: RadarParams,
    f_dop: np.ndarray,
    kernel: RCMCKernel = "sinc8",
    num_phases: int = 0,
) -> np.ndarray:
    """Stage 3: Range Cell Migration Correction in the range-Doppler domain.

    Resamples each range-Doppler row at r_src = r + dR(f, R0) / dr.
    If num_phases > 0 (for sinc8/sinc4), uses quantized fractional LUT phases;
    if num_phases == 0 (golden float64), computes exact windowed sinc weights.
    """
    n_az, n_r = rd.shape
    r0_axis = np.asarray(params.r0_axis(), dtype=np.float64)[None, :]  # (1, n_r)
    if f_dop.ndim == 1:
        f_mat = f_dop[:, None]
    else:
        f_mat = f_dop

    # Exact hyperbolic range cell migration (reduces to R0*lambda^2*f^2/(8*Vr^2) at low squint)
    beta = (params.wavelength * f_mat) / (2.0 * params.vr)
    d_fac = np.sqrt(np.maximum(1.0 - beta * beta, 1e-12))
    dr_m = r0_axis * ((1.0 / d_fac) - 1.0)
    shift_bins = dr_m / params.dr  # (n_az, n_r)

    r_idx = np.arange(n_r, dtype=np.float64)[None, :]
    r_src = r_idx + shift_bins

    if kernel == "nearest":
        idx_nn = np.rint(r_src).astype(np.int64)
        valid = (idx_nn >= 0) & (idx_nn < n_r)
        idx_clamped = np.clip(idx_nn, 0, n_r - 1)
        rows = np.arange(n_az)[:, None]
        out = np.where(valid, rd[rows, idx_clamped], 0.0 + 0.0j)
        return out.astype(np.complex128)

    if kernel == "linear":
        i0 = np.floor(r_src).astype(np.int64)
        mu = r_src - i0
        i1 = i0 + 1
        rows = np.arange(n_az)[:, None]
        v0 = np.where((i0 >= 0) & (i0 < n_r), rd[rows, np.clip(i0, 0, n_r - 1)], 0.0 + 0.0j)
        v1 = np.where((i1 >= 0) & (i1 < n_r), rd[rows, np.clip(i1, 0, n_r - 1)], 0.0 + 0.0j)
        return ((1.0 - mu) * v0 + mu * v1).astype(np.complex128)

    num_taps = 8 if kernel == "sinc8" else 4
    half = num_taps // 2
    offsets = np.arange(-half + 1, half + 1, dtype=np.int64)  # length num_taps

    i_floor = np.floor(r_src).astype(np.int64)
    mu = r_src - i_floor

    if num_phases > 0:
        lut = build_sinc_lut(num_taps=num_taps, num_phases=num_phases)
        phase_idx = np.rint(mu * num_phases).astype(np.int64)
        carry = phase_idx >= num_phases
        phase_idx = np.where(carry, 0, phase_idx)
        i_floor = np.where(carry, i_floor + 1, i_floor)
        weights = lut[phase_idx]  # (n_az, n_r, num_taps)
    else:
        # Exact continuous Lanczos-windowed sinc weights
        x = mu[:, :, None] - offsets[None, None, :].astype(np.float64)
        s = np.sinc(x)
        win = np.where(np.abs(x) <= half, np.sinc(x / float(half)), 0.0)
        weights = s * win
        weights /= np.sum(weights, axis=2, keepdims=True)

    rows = np.arange(n_az)[:, None]
    out = np.zeros((n_az, n_r), dtype=np.complex128)
    for t_idx, k_off in enumerate(offsets):
        idx = i_floor + k_off
        valid = (idx >= 0) & (idx < n_r)
        vals = np.where(valid, rd[rows, np.clip(idx, 0, n_r - 1)], 0.0 + 0.0j)
        out += weights[:, :, t_idx] * vals
    return out


def build_az_matched_filter(
    params: RadarParams,
    cfg: RDAConfig,
    f_dop: np.ndarray,
    f_dc_table: np.ndarray,
    ka_table: np.ndarray,
) -> np.ndarray:
    """Build 2-D azimuth matched filter H_az(f, R0) = W_az(f - f_dc) * exp(-j*pi*(f - f_dc)^2 / Ka).

    Optional Secondary Range Compression (SRC) phase term is included when cfg.enable_src is True.
    """
    n_az = params.n_az
    n_r = params.n_range
    f_mat = f_dop[:, None] if f_dop.ndim == 1 else f_dop
    f_rel = f_mat - f_dc_table[None, :]  # (n_az, n_r)

    # Azimuth frequency-domain window across effective Doppler bandwidth [-B_d/2, +B_d/2]
    b_d = params.effective_az_bw
    w_mat = np.zeros((n_az, n_r), dtype=np.float64)

    # Evaluate window smoothly on normalized Doppler coordinate u = (f - f_dc)/B_d + 0.5 in [0, 1]
    n_lut = 1024
    w_lut = make_window(
        cfg.az_window,
        n_lut,
        taylor_nbar=cfg.taylor_nbar,
        taylor_sll_db=cfg.taylor_sll_db,
    )
    u_grid = np.linspace(0.0, 1.0, n_lut, dtype=np.float64)
    in_band = np.abs(f_rel) <= (0.5 * b_d + 1e-9)
    u_val = (f_rel / b_d) + 0.5
    w_interp = np.interp(np.clip(u_val, 0.0, 1.0), u_grid, w_lut)
    w_mat = np.where(in_band, w_interp, 0.0)

    # Exact hyperbolic beam-center matched filter (reduces to -pi*(f-f_dc)^2/Ka at low squint,
    # while eliminating 5000-line zero-Doppler azimuth wrap at high squint)
    r0_axis = np.asarray(params.r0_axis(), dtype=np.float64)[None, :]
    lam = params.wavelength
    beta_f = (lam * f_mat) / (2.0 * params.vr)
    d_f = np.sqrt(np.maximum(1.0 - beta_f * beta_f, 1e-12))
    beta_c = (lam * f_dc_table[None, :]) / (2.0 * params.vr)
    d_c = np.sqrt(np.maximum(1.0 - beta_c * beta_c, 1e-12))
    slope_fdc = -np.pi * r0_axis * lam * f_dc_table[None, :] / ((params.vr ** 2) * d_c)
    phase_hyp = (4.0 * np.pi * r0_axis / lam) * d_f - slope_fdc * f_rel
    # Center constant phase at f = f_dc so phase(f_dc) == 0
    phase_0 = (4.0 * np.pi * r0_axis / lam) * d_c
    phase = phase_hyp - phase_0
    scale = 1.0 / float(max(params.n_ap, 1))
    return (w_mat * np.exp(1j * phase) * scale).astype(np.complex128)


def apply_src_2d(
    rd: np.ndarray,
    params: RadarParams,
    f_dop: np.ndarray,
) -> np.ndarray:
    """Apply 2-D Secondary Range Compression (SRC) in the 2-D frequency domain."""
    n_az, n_r = rd.shape
    f_tau = np.fft.fftfreq(n_r, d=1.0 / params.fs_range)
    f_mat = f_dop[:, None] if f_dop.ndim == 1 else f_dop
    beta = (params.wavelength * f_mat) / (2.0 * params.vr)
    d_fac = np.sqrt(np.maximum(1.0 - beta ** 2, 1e-12))
    r_ref = params.r0_center
    k_src = (2.0 * (params.vr ** 2) * (params.fc ** 3) * (d_fac ** 3)) / (
        C_LIGHT * r_ref * np.maximum(f_mat ** 2, 1e-6)
    )
    s_2d = np.fft.fft(rd, axis=1)
    s_2d *= np.exp(-1j * np.pi * (f_tau[None, :] ** 2) / k_src)
    return np.fft.ifft(s_2d, axis=1).astype(np.complex128)


def azimuth_compress(
    rcmc_data: np.ndarray,
    params: RadarParams,
    cfg: RDAConfig,
    f_dop: np.ndarray,
    f_dc_table: np.ndarray,
    ka_table: np.ndarray,
) -> np.ndarray:
    """Stage 4: Multiply by azimuth matched filter in range-Doppler domain."""
    h_az = build_az_matched_filter(params, cfg, f_dop, f_dc_table, ka_table)
    return (rcmc_data * h_az).astype(np.complex128)


def azimuth_ifft(az_comp: np.ndarray) -> np.ndarray:
    """Stage 5: Azimuth IFFT along axis 0 to yield focused complex image."""
    return np.fft.ifft(az_comp, axis=0).astype(np.complex128)


def run_rda(
    raw: np.ndarray,
    params: RadarParams,
    cfg: RDAConfig | None = None,
    f_dc_table: np.ndarray | None = None,
    ka_table: np.ndarray | None = None,
) -> RDAResult:
    """Run the complete 5-stage float64 golden RDA chain and return all stage dumps."""
    params.assert_consistent()
    if cfg is None:
        cfg = RDAConfig()
    if raw.shape != (params.n_az, params.n_range):
        raise ValueError(f"Expected raw shape {(params.n_az, params.n_range)}, got {raw.shape}")

    def_fdc, def_ka, _ = generate_host_tables(params)
    if f_dc_table is None:
        f_dc_table = def_fdc
    if ka_table is None:
        ka_table = def_ka

    f_dop = doppler_axis_hz(params.n_az, params.prf, f_dc_table)

    s1 = range_compress(raw, params, cfg)
    s2 = azimuth_fft(s1)
    if cfg.enable_src:
        s2 = apply_src_2d(s2, params, f_dop)
    s3 = rcmc(s2, params, f_dop, kernel=cfg.rcmc_kernel)
    s4 = azimuth_compress(s3, params, cfg, f_dop, f_dc_table, ka_table)
    s5 = azimuth_ifft(s4)

    return RDAResult(
        stage1_rc=s1,
        stage2_az_fft=s2,
        stage3_rcmc=s3,
        stage4_az_comp=s4,
        stage5_image=s5,
        f_dc_table=f_dc_table,
        ka_table=ka_table,
        doppler_axis=f_dop,
    )


def stage_dict(res: RDAResult) -> Dict[str, np.ndarray]:
    """Return ordered stage dictionary for dumping or comparison."""
    return {
        "stage1_rc": res.stage1_rc,
        "stage2_az_fft": res.stage2_az_fft,
        "stage3_rcmc": res.stage3_rcmc,
        "stage4_az_comp": res.stage4_az_comp,
        "stage5_image": res.stage5_image,
    }
