"""Fixed-point and block-floating-point quantizer + stage-by-stage quantized RDA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RDAConfig, RadarParams
from .processor import (
    azimuth_compress,
    azimuth_fft,
    azimuth_ifft,
    build_az_matched_filter,
    build_range_matched_filter,
    build_sinc_lut,
    doppler_axis_hz,
    range_compress,
    rcmc,
)
from .estimation import generate_host_tables


def quantize_fixed_real(
    x: np.ndarray,
    total_bits: int,
    frac_bits: int,
) -> np.ndarray:
    """Signed fixed-point quantization: round-to-nearest (half-even), saturating."""
    if total_bits < 2:
        raise ValueError("total_bits must be >= 2 (sign + value)")
    scale = float(1 << frac_bits)
    q_min = -(1 << (total_bits - 1))
    q_max = (1 << (total_bits - 1)) - 1
    q = np.rint(x * scale)
    q = np.clip(q, q_min, q_max)
    return q / scale


def quantize_complex_fixed(
    z: np.ndarray,
    total_bits: int,
    frac_bits: int,
) -> np.ndarray:
    """Quantize real and imaginary components independently in signed fixed-point."""
    re = quantize_fixed_real(np.real(z), total_bits, frac_bits)
    im = quantize_fixed_real(np.imag(z), total_bits, frac_bits)
    return (re + 1j * im).astype(np.complex128)


def quantize_complex_fixed_autoscale(
    z: np.ndarray,
    total_bits: int,
) -> tuple[np.ndarray, float]:
    """Scale complex array so peak magnitude fits in signed total_bits, then quantize."""
    peak = float(max(np.max(np.abs(np.real(z))), np.max(np.abs(np.imag(z))), 1e-30))
    q_max = float((1 << (total_bits - 1)) - 1)
    scale = q_max / peak
    re_q = np.clip(np.rint(np.real(z) * scale), -(1 << (total_bits - 1)), q_max)
    im_q = np.clip(np.rint(np.imag(z) * scale), -(1 << (total_bits - 1)), q_max)
    return ((re_q + 1j * im_q) / scale).astype(np.complex128), scale


def quantize_complex_bfp(
    z: np.ndarray,
    mantissa_bits: int,
    axis: int = -1,
) -> np.ndarray:
    """Block-floating-point quantization along specified axis (one shared exponent per 1-D vector).

    Signed mantissa in [-(2^(M-1)), 2^(M-1)-1], round-to-nearest, saturating.
    """
    if mantissa_bits < 4:
        raise ValueError("mantissa_bits must be >= 4")
    re = np.real(z)
    im = np.imag(z)
    max_comp = np.maximum(np.max(np.abs(re), axis=axis, keepdims=True),
                          np.max(np.abs(im), axis=axis, keepdims=True))
    q_max = float((1 << (mantissa_bits - 1)) - 1)
    q_min = float(-(1 << (mantissa_bits - 1)))

    # Shared power-of-two exponent per block so max_comp / 2^exp <= 1 - 2^-(M-1)
    safe_max = np.maximum(max_comp, 1e-30)
    exp = np.ceil(np.log2(safe_max / q_max))
    step = np.exp2(exp)
    step = np.where(max_comp == 0.0, 1.0, step)

    re_q = np.clip(np.rint(re / step), q_min, q_max) * step
    im_q = np.clip(np.rint(im / step), q_min, q_max) * step
    return (re_q + 1j * im_q).astype(np.complex128)


@dataclass(frozen=True)
class PrecisionConfig:
    """Per-stage precision configuration for Section 7 sweep (None = float64 ideal)."""

    input_bits: int | None = None
    range_fft_bits: int | None = None
    interm_mode: str = "float64"       # "float64", "float32", "bfp"
    interm_bits: int | None = None
    az_fft_bits: int | None = None
    rcmc_taps: int = 8
    rcmc_phases: int = 0               # 0 = exact float64 weights
    rcmc_coeff_bits: int | None = None
    ref_phase_bits: int | None = None  # phase accumulator bits
    ref_lut_depth: int | None = None   # sin/cos LUT depth (with linear interp)
    output_bits: int | None = None


def _quantize_phase_trig(
    phase: np.ndarray,
    phase_bits: int | None,
    lut_depth: int | None,
) -> np.ndarray:
    """Evaluate exp(j * phase) with optional phase-accumulator quantization and LUT+interp."""
    if phase_bits is None and lut_depth is None:
        return np.exp(1j * phase)

    # Wrap phase into [0, 2*pi)
    two_pi = 2.0 * np.pi
    u = np.mod(phase, two_pi) / two_pi  # in [0, 1)
    if phase_bits is not None:
        levels = float(1 << phase_bits)
        u = np.mod(np.rint(u * levels), levels) / levels

    if lut_depth is None:
        return np.exp(1j * two_pi * u)

    # Sin/cos LUT with linear interpolation on [0, 1)
    idx_f = u * float(lut_depth)
    i0 = np.floor(idx_f).astype(np.int64) % lut_depth
    frac = idx_f - np.floor(idx_f)
    i1 = (i0 + 1) % lut_depth
    angles = two_pi * np.arange(lut_depth, dtype=np.float64) / float(lut_depth)
    cos_lut = np.cos(angles)
    sin_lut = np.sin(angles)
    c = (1.0 - frac) * cos_lut[i0] + frac * cos_lut[i1]
    s = (1.0 - frac) * sin_lut[i0] + frac * sin_lut[i1]
    return (c + 1j * s).astype(np.complex128)


def run_rda_quantized(
    raw: np.ndarray,
    params: RadarParams,
    cfg: RDAConfig,
    prec: PrecisionConfig,
    f_dc_table: np.ndarray | None = None,
    ka_table: np.ndarray | None = None,
) -> np.ndarray:
    """Run RDA with selective per-stage quantization per PrecisionConfig; returns focused image."""
    def_fdc, def_ka, _ = generate_host_tables(params)
    if f_dc_table is None:
        f_dc_table = def_fdc
    if ka_table is None:
        ka_table = def_ka
    f_dop = doppler_axis_hz(params.n_az, params.prf, f_dc_table)

    # 0. Input I/Q quantization
    x = raw.astype(np.complex128)
    if prec.input_bits is not None:
        x, _ = quantize_complex_fixed_autoscale(x, prec.input_bits)

    # 1. Range compression
    h_r = build_range_matched_filter(params, cfg)
    s_f = np.fft.fft(x, axis=1)
    if prec.range_fft_bits is not None:
        s_f = quantize_complex_bfp(s_f, prec.range_fft_bits, axis=1)
    s_rc = np.fft.ifft(s_f * h_r[None, :], axis=1)
    if prec.range_fft_bits is not None:
        s_rc = quantize_complex_bfp(s_rc, prec.range_fft_bits, axis=1)

    # Intermediate DDR storage
    if prec.interm_mode == "float32":
        s_rc = s_rc.astype(np.complex64).astype(np.complex128)
    elif prec.interm_mode == "bfp" and prec.interm_bits is not None:
        s_rc = quantize_complex_bfp(s_rc, prec.interm_bits, axis=1)

    # 2. Azimuth FFT
    s_rd = np.fft.fft(s_rc, axis=0)
    if prec.az_fft_bits is not None:
        s_rd = quantize_complex_bfp(s_rd, prec.az_fft_bits, axis=0)

    if cfg.enable_src:
        from .processor import apply_src_2d
        s_rd = apply_src_2d(s_rd, params, f_dop)

    # 3. RCMC
    if (
        prec.rcmc_phases == 0
        and prec.rcmc_coeff_bits is None
        and prec.rcmc_taps in (4, 8)
    ):
        kernel = "sinc8" if prec.rcmc_taps == 8 else "sinc4"
        s_rcmc = rcmc(s_rd, params, f_dop, kernel=kernel, num_phases=0)
    else:
        s_rcmc = _rcmc_quantized(s_rd, params, f_dop, prec)

    # 4. Azimuth compression (with optional quantized phase / LUT)
    h_az = build_az_matched_filter(params, cfg, f_dop, f_dc_table, ka_table)
    if prec.ref_phase_bits is not None or prec.ref_lut_depth is not None:
        phase = np.angle(h_az)
        amp = np.abs(h_az)
        h_az = amp * _quantize_phase_trig(phase, prec.ref_phase_bits, prec.ref_lut_depth)

    s_comp = s_rcmc * h_az

    # 5. Azimuth IFFT
    img = np.fft.ifft(s_comp, axis=0)
    if prec.az_fft_bits is not None:
        img = quantize_complex_bfp(img, prec.az_fft_bits, axis=0)

    # Output image quantization
    if prec.output_bits is not None:
        img, _ = quantize_complex_fixed_autoscale(img, prec.output_bits)

    return img.astype(np.complex128)


def _rcmc_quantized(
    rd: np.ndarray,
    params: RadarParams,
    f_dop: np.ndarray,
    prec: PrecisionConfig,
) -> np.ndarray:
    """RCMC supporting arbitrary tap count (4/8/16), phase count, and coefficient bits."""
    n_az, n_r = rd.shape
    r0_axis = np.asarray(params.r0_axis(), dtype=np.float64)[None, :]
    f_mat = f_dop[:, None] if f_dop.ndim == 1 else f_dop
    beta = (params.wavelength * f_mat) / (2.0 * params.vr)
    d_fac = np.sqrt(np.maximum(1.0 - beta * beta, 1e-12))
    shift_bins = (r0_axis * ((1.0 / d_fac) - 1.0)) / params.dr
    r_src = np.arange(n_r, dtype=np.float64)[None, :] + shift_bins

    num_taps = prec.rcmc_taps
    half = num_taps // 2
    offsets = np.arange(-half + 1, half + 1, dtype=np.int64)
    i_floor = np.floor(r_src).astype(np.int64)
    mu = r_src - i_floor

    if prec.rcmc_phases > 0:
        lut = build_sinc_lut(num_taps=num_taps, num_phases=prec.rcmc_phases)
        if prec.rcmc_coeff_bits is not None:
            # Signed Q1.(coeff_bits - 2) representation (values in [-1, 1.2])
            lut = quantize_fixed_real(lut, prec.rcmc_coeff_bits, prec.rcmc_coeff_bits - 2)
        p_idx = np.rint(mu * prec.rcmc_phases).astype(np.int64)
        carry = p_idx >= prec.rcmc_phases
        p_idx = np.where(carry, 0, p_idx)
        i_floor = np.where(carry, i_floor + 1, i_floor)
        weights = lut[p_idx]
    else:
        x = mu[:, :, None] - offsets[None, None, :].astype(np.float64)
        s = np.sinc(x)
        win = np.where(np.abs(x) <= half, np.sinc(x / float(half)), 0.0)
        weights = s * win
        weights /= np.sum(weights, axis=2, keepdims=True)
        if prec.rcmc_coeff_bits is not None:
            weights = quantize_fixed_real(weights, prec.rcmc_coeff_bits, prec.rcmc_coeff_bits - 2)

    rows = np.arange(n_az)[:, None]
    out = np.zeros((n_az, n_r), dtype=np.complex128)
    for t_idx, k_off in enumerate(offsets):
        idx = i_floor + k_off
        valid = (idx >= 0) & (idx < n_r)
        vals = np.where(valid, rd[rows, np.clip(idx, 0, n_r - 1)], 0.0 + 0.0j)
        out += weights[:, :, t_idx] * vals
    return out
