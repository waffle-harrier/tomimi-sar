"""Host-side parameter estimation: Doppler centroid and azimuth FM rate tables."""

from __future__ import annotations

import numpy as np

from .config import RadarParams


def estimate_doppler_centroid_accc(
    rc_data: np.ndarray,
    prf: float,
) -> np.ndarray:
    """Estimate per-range-bin Doppler centroid f_dc[R] via Average Cross-Correlation Coefficient (ACCC).

    Madsen (1989): angle(sum_eta conj(s(eta, r)) * s(eta+1, r)) * PRF / (2 * pi).
    Returns f_dc in [-PRF/2, PRF/2) per range bin (shape: (n_range,)).
    """
    if rc_data.ndim != 2:
        raise ValueError(f"Expected 2D array (n_az, n_range), got shape {rc_data.shape}")
    # Conjugate product along slow time
    corr = np.sum(np.conj(rc_data[:-1, :]) * rc_data[1:, :], axis=0)
    phase = np.angle(corr)
    f_dc = (phase / (2.0 * np.pi)) * prf
    return f_dc.astype(np.float64)


def estimate_doppler_centroid_energy_balance(
    az_spectrum: np.ndarray,
    prf: float,
) -> np.ndarray:
    """Estimate per-range-bin Doppler centroid via spectral energy balance (circular mean on Doppler circle).

    Computes angle(sum_k |S(f_k, r)|^2 * exp(j * 2 * pi * k / N_az)) * PRF / (2 * pi).
    Works cleanly even when the signal wraps across +/- PRF/2.
    """
    if az_spectrum.ndim != 2:
        raise ValueError(f"Expected 2D array (n_az, n_range), got shape {az_spectrum.shape}")
    n_az = az_spectrum.shape[0]
    power = np.abs(az_spectrum) ** 2
    angles = 2.0 * np.pi * np.arange(n_az, dtype=np.float64) / float(n_az)
    phasor = np.exp(1j * angles)[:, None]
    vec = np.sum(power * phasor, axis=0)
    f_dc = (np.angle(vec) / (2.0 * np.pi)) * prf
    return f_dc.astype(np.float64)


def compute_ka_ephemeris(
    r0_axis: np.ndarray | list[float],
    vr: float,
    wavelength: float,
    f_dc: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Compute squint-aware azimuth FM rate table Ka[R] = 2 * Vr^2 * D(f_dc)^3 / (lambda * R0)."""
    r0 = np.asarray(r0_axis, dtype=np.float64)
    beta = (wavelength * np.asarray(f_dc, dtype=np.float64)) / (2.0 * vr)
    d_fac = np.sqrt(np.maximum(1.0 - beta * beta, 1e-12))
    return 2.0 * (vr ** 2) * (d_fac ** 3) / (wavelength * r0)


def estimate_doppler_ambiguity(
    rc_data: np.ndarray,
    params: RadarParams,
    f_dc_bb: float,
    m_min: int = -10,
    m_max: int = 10,
) -> tuple[int, float]:
    """Blindly resolve integer PRF ambiguity M_amb from range-compressed data via image contrast.

    Evaluates fast RCMC + azimuth compression on the active sub-swath across candidate
    M_amb in [m_min, m_max] and selects the integer ambiguity maximizing focused image contrast.
    """
    n_az, n_r = rc_data.shape
    # Restrict search to active non-zero swath for speed and zero-padding immunity
    row_energy = np.sum(np.abs(rc_data) ** 2, axis=1)
    col_energy = np.sum(np.abs(rc_data) ** 2, axis=0)
    nz_r = np.where(row_energy > 1e-12 * np.max(row_energy))[0]
    nz_c = np.where(col_energy > 1e-12 * np.max(col_energy))[0]
    a_hi = int(nz_r[-1]) + 1 if len(nz_r) else n_az
    c_hi = int(nz_c[-1]) + 1 if len(nz_c) else n_r
    # Pad power of 2 in azimuth covering active rows
    sub_az = n_az
    sub_r = min(n_r, max(256, c_hi))
    sub_rc = rc_data[:sub_az, :sub_r]

    s_rd = np.fft.fft(sub_rc, axis=0)
    f_base = np.fft.fftfreq(sub_az, d=1.0 / params.prf)
    r0_sub = np.asarray(params.r0_axis()[:sub_r], dtype=np.float64)[None, :]
    r_idx = np.arange(sub_r, dtype=np.float64)[None, :]
    rows = np.arange(sub_az)[:, None]
    lam = params.wavelength

    best_m = 0
    best_score = -1.0
    for m in range(m_min, m_max + 1):
        f_cand = f_dc_bb + m * params.prf
        if abs(lam * f_cand / (2.0 * params.vr)) >= 0.95:
            continue
        f_dop = f_cand + (((f_base - f_cand + 0.5 * params.prf) % params.prf) - 0.5 * params.prf)
        beta = (lam * f_dop) / (2.0 * params.vr)
        d_fac = np.sqrt(np.maximum(1.0 - beta * beta, 1e-12))
        shift = (r0_sub * ((1.0 / d_fac[:, None]) - 1.0)) / params.dr
        # Fast bilinear resampling for ambiguity scoring
        r_src = r_idx + shift
        i0 = np.floor(r_src).astype(np.int64)
        mu = r_src - i0
        v0 = np.where((i0 >= 0) & (i0 < sub_r), s_rd[rows, np.clip(i0, 0, sub_r - 1)], 0.0)
        v1 = np.where((i0 + 1 >= 0) & (i0 + 1 < sub_r), s_rd[rows, np.clip(i0 + 1, 0, sub_r - 1)], 0.0)
        s_rcmc = (1.0 - mu) * v0 + mu * v1

        d_fdc = float(np.sqrt(max(1.0 - ((lam * f_cand) / (2.0 * params.vr)) ** 2, 1e-12)))
        slope = -np.pi * r0_sub * lam * f_cand / ((params.vr ** 2) * d_fdc)
        phi = (4.0 * np.pi * r0_sub / lam) * d_fac[:, None] - slope * (f_dop[:, None] - f_cand)
        img = np.fft.ifft(s_rcmc * np.exp(1j * phi), axis=0)
        mag = np.abs(img[:a_hi, : max(64, c_hi - 160)])
        mean_m = float(np.mean(mag))
        if mean_m > 0:
            contrast = float(np.std(mag) / mean_m)
            if contrast > best_score:
                best_score = contrast
                best_m = m

    return best_m, f_dc_bb + best_m * params.prf


def generate_host_tables(
    params: RadarParams,
    f_dc_override: np.ndarray | float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Produce host tables (f_dc[R], Ka[R], Vr) from RadarParams."""
    r0_axis = np.asarray(params.r0_axis(), dtype=np.float64)
    if f_dc_override is None:
        f_dc_table = np.full(params.n_range, params.f_dc, dtype=np.float64)
    elif np.ndim(f_dc_override) == 0:
        f_dc_table = np.full(params.n_range, float(f_dc_override), dtype=np.float64)
    else:
        f_dc_table = np.asarray(f_dc_override, dtype=np.float64)
        if f_dc_table.shape != (params.n_range,):
            raise ValueError(f"f_dc_table shape {f_dc_table.shape} != ({params.n_range},)")
    ka_table = compute_ka_ephemeris(r0_axis, params.vr, params.wavelength, f_dc_table)
    return f_dc_table, ka_table, float(params.vr)
