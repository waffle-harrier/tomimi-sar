"""Image quality metrics: upsampled point-target IRF metrics, NMSE, and SSIM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter

from .config import RadarParams, RDAConfig
from .windows import theoretical_irf_metrics


@dataclass(frozen=True)
class PointTargetMetrics:
    """Measured 2-D impulse response quality metrics for one point target."""

    expected_az: float
    expected_range: float
    measured_az: float
    measured_range: float
    pos_error_az_px: float
    pos_error_range_px: float
    pos_error_px: float
    res_az_m: float
    res_range_m: float
    res_az_theory_m: float
    res_range_theory_m: float
    res_az_rel_err: float
    res_range_rel_err: float
    pslr_az_db: float
    pslr_range_db: float
    islr_az_db: float
    islr_range_db: float
    peak_amp: float


def _upsample_1d(
    cut: np.ndarray,
    factor: int = 32,
    carrier_cycles_per_sample: float = 0.0,
) -> np.ndarray:
    """Sinc-interpolate a 1-D complex cut via FFT zero-padding around its spectral centroid."""
    n = len(cut)
    if carrier_cycles_per_sample != 0.0:
        idx = np.arange(n, dtype=np.float64)
        demod = np.exp(-1j * 2.0 * np.pi * carrier_cycles_per_sample * idx)
        cut_bb = cut * demod
    else:
        cut_bb = cut

    spec = np.fft.fft(cut_bb)
    pad = np.zeros(n * factor, dtype=np.complex128)
    half = n // 2
    pad[:half] = spec[:half]
    pad[-half:] = spec[-half:]
    if n % 2 == 0:
        # Split Nyquist bin symmetrically
        pad[half] = 0.5 * spec[half]
        pad[-half] = 0.5 * spec[half]
    up = np.fft.ifft(pad) * factor
    if carrier_cycles_per_sample != 0.0:
        idx_up = np.arange(n * factor, dtype=np.float64) / float(factor)
        up = up * np.exp(1j * 2.0 * np.pi * carrier_cycles_per_sample * idx_up)
    return up


def _measure_1d_irf(
    cut: np.ndarray,
    sample_spacing_m: float,
    upsample: int = 32,
    carrier_cycles_per_sample: float = 0.0,
) -> tuple[float, float, float, float]:
    """Measure (peak_offset_bins, res_3db_m, pslr_db, islr_db) on a 1-D complex cut."""
    up = _upsample_1d(cut, factor=upsample, carrier_cycles_per_sample=carrier_cycles_per_sample)
    mag = np.abs(up)
    peak_idx = int(np.argmax(mag))
    peak_val = float(mag[peak_idx])
    if peak_val <= 0:
        return 0.0, float("inf"), 0.0, 0.0

    mag_norm = mag / peak_val
    mag_db = 20.0 * np.log10(np.maximum(mag_norm, 1e-12))

    # 3 dB width
    half_pow = 10.0 ** (-3.0 / 20.0)
    left = peak_idx
    while left > 0 and mag_norm[left] > half_pow:
        left -= 1
    right = peak_idx
    while right < len(mag_norm) - 1 and mag_norm[right] > half_pow:
        right += 1

    l_frac = left + (half_pow - mag_norm[left]) / max(mag_norm[left + 1] - mag_norm[left], 1e-12)
    r_frac = right - (half_pow - mag_norm[right]) / max(mag_norm[right - 1] - mag_norm[right], 1e-12)
    res_bins = (r_frac - l_frac) / float(upsample)
    res_m = res_bins * sample_spacing_m

    # First nulls around mainlobe
    l_null = peak_idx
    while l_null > 1 and mag_norm[l_null - 1] <= mag_norm[l_null]:
        l_null -= 1
    r_null = peak_idx
    while r_null < len(mag_norm) - 2 and mag_norm[r_null + 1] <= mag_norm[r_null]:
        r_null += 1

    sidelobes_db = np.concatenate([mag_db[: l_null + 1], mag_db[r_null:]])
    pslr_db = float(np.max(sidelobes_db)) if len(sidelobes_db) > 0 else -100.0

    power = mag_norm ** 2
    mainlobe_energy = float(np.sum(power[l_null : r_null + 1]))
    sidelobe_energy = float(np.sum(power[:l_null]) + np.sum(power[r_null + 1 :]))
    islr_db = 10.0 * np.log10(max(sidelobe_energy, 1e-15) / max(mainlobe_energy, 1e-15))

    center_bin = peak_idx / float(upsample)
    return center_bin, res_m, pslr_db, islr_db


def measure_point_target(
    image: np.ndarray,
    expected_az: float,
    expected_range: float,
    params: RadarParams,
    cfg: RDAConfig,
    patch_half: int = 16,
    upsample: int = 32,
) -> PointTargetMetrics:
    """Measure upsampled 2-D point-target metrics in a patch around (expected_az, expected_range)."""
    n_az, n_r = image.shape
    az0 = int(round(expected_az))
    r0 = int(round(expected_range))

    az_lo = max(0, az0 - 4)
    az_hi = min(n_az, az0 + 5)
    r_lo = max(0, r0 - 4)
    r_hi = min(n_r, r0 + 5)

    local_mag = np.abs(image[az_lo:az_hi, r_lo:r_hi])
    rel_az, rel_r = np.unravel_index(int(np.argmax(local_mag)), local_mag.shape)
    pk_az = az_lo + int(rel_az)
    pk_r = r_lo + int(rel_r)

    # Extract 1-D cuts centered on integer peak
    a_start = max(0, pk_az - patch_half)
    a_end = min(n_az, pk_az + patch_half)
    r_start = max(0, pk_r - patch_half)
    r_end = min(n_r, pk_r + patch_half)

    az_cut = image[a_start:a_end, pk_r]
    rng_cut = image[pk_az, r_start:r_end]

    c_az, res_az_m, pslr_az_db, islr_az_db = _measure_1d_irf(
        az_cut,
        params.dx,
        upsample=upsample,
        carrier_cycles_per_sample=params.f_dc / params.prf,
    )
    c_r, res_r_m, pslr_r_db, islr_r_db = _measure_1d_irf(rng_cut, params.dr, upsample=upsample)

    meas_az = a_start + c_az
    meas_r = r_start + c_r
    err_az = meas_az - expected_az
    err_r = meas_r - expected_range
    err_px = float(np.hypot(err_az, err_r))

    b_r, _ = theoretical_irf_metrics(cfg.range_window, cfg.taylor_nbar, cfg.taylor_sll_db)
    b_az, _ = theoretical_irf_metrics(cfg.az_window, cfg.taylor_nbar, cfg.taylor_sll_db)
    res_r_theory = b_r * params.nominal_range_res
    res_az_theory = b_az * params.nominal_az_res

    return PointTargetMetrics(
        expected_az=float(expected_az),
        expected_range=float(expected_range),
        measured_az=float(meas_az),
        measured_range=float(meas_r),
        pos_error_az_px=float(err_az),
        pos_error_range_px=float(err_r),
        pos_error_px=err_px,
        res_az_m=float(res_az_m),
        res_range_m=float(res_r_m),
        res_az_theory_m=float(res_az_theory),
        res_range_theory_m=float(res_r_theory),
        res_az_rel_err=float(abs(res_az_m - res_az_theory) / res_az_theory),
        res_range_rel_err=float(abs(res_r_m - res_r_theory) / res_r_theory),
        pslr_az_db=float(pslr_az_db),
        pslr_range_db=float(pslr_r_db),
        islr_az_db=float(islr_az_db),
        islr_range_db=float(islr_r_db),
        peak_amp=float(np.abs(image[pk_az, pk_r])),
    )


def compute_nmse_db(test: np.ndarray, ref: np.ndarray) -> float:
    """Normalized Mean Square Error in dB: 10 * log10(sum(|test - ref|^2) / sum(|ref|^2))."""
    num = float(np.sum(np.abs(test - ref) ** 2))
    den = float(np.sum(np.abs(ref) ** 2))
    if den <= 0:
        return 0.0 if num == 0.0 else float("inf")
    if num == 0.0:
        return -150.0
    return 10.0 * float(np.log10(num / den))


def compute_ssim(test: np.ndarray, ref: np.ndarray, win_size: int = 7) -> float:
    """Compute SSIM on magnitude images (Wang et al. 2004) using uniform window."""
    a = np.abs(ref).astype(np.float64)
    b = np.abs(test).astype(np.float64)
    data_range = float(max(np.max(a), np.max(b), 1e-12))
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu1 = uniform_filter(a, size=win_size, mode="reflect")
    mu2 = uniform_filter(b, size=win_size, mode="reflect")
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(uniform_filter(a * a, size=win_size, mode="reflect") - mu1_sq, 0.0)
    sigma2_sq = np.maximum(uniform_filter(b * b, size=win_size, mode="reflect") - mu2_sq, 0.0)
    sigma12 = uniform_filter(a * b, size=win_size, mode="reflect") - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-24)
    return float(np.mean(ssim_map))
