"""Chirp Scaling Algorithm (CSA) stripmap SAR focusing variant (M9 stretch goal)."""

from __future__ import annotations

import numpy as np

from .config import C_LIGHT, RDAConfig, RadarParams
from .processor import doppler_axis_hz
from .simulator import build_chirp_replica
from .windows import make_window


def run_csa(
    raw: np.ndarray,
    params: RadarParams,
    cfg: RDAConfig | None = None,
) -> np.ndarray:
    """Focus stripmap SAR raw data using the Standard Chirp Scaling Algorithm (Raney et al., 1994).

    Avoids RCMC interpolation completely by replacing interpolation with three FFT/IFFT
    operations and phase multiplies (chirp scaling, bulk RCMC + range compression, azimuth + phase residual).
    """
    params.assert_consistent()
    if cfg is None:
        cfg = RDAConfig()
    n_az, n_r = raw.shape
    lam = params.wavelength
    vr = params.vr
    r_ref = params.r0_center
    f_dop = doppler_axis_hz(n_az, params.prf, params.f_dc)

    # Migration parameter D(f_dop, Vr) = sqrt(1 - (lambda*f/(2*Vr))^2)
    beta = (lam * f_dop) / (2.0 * vr)
    d_fac = np.sqrt(np.maximum(1.0 - beta ** 2, 1e-12))
    d_ref = float(np.sqrt(max(1.0 - ((lam * params.f_dc) / (2.0 * vr)) ** 2, 1e-12)))

    # Range-chirp rate in range-Doppler domain (Km)
    # 1 / Km = 1 / Kr - (2 * R_ref * lambda * (d_fac^2 - 1)) / (c^2 * d_fac^3) -- standard first-order approx
    r0_axis = np.asarray(params.r0_axis(), dtype=np.float64)
    tau_rel = (2.0 * (r0_axis - r_ref)) / C_LIGHT  # fast-time relative to scene center
    tau_ref = (2.0 * r_ref) / C_LIGHT

    # Azimuth FFT
    s_rd = np.fft.fft(raw, axis=0)

    # Modified FM rate Km(f)
    inv_km = (1.0 / params.kr) + (2.0 * r_ref * lam * (beta ** 2)) / ((C_LIGHT ** 2) * (d_fac ** 3))
    km = 1.0 / inv_km  # (n_az,)

    # Step 1: Chirp Scaling phase multiply in range-Doppler domain
    # Scales range migration curvature at all ranges to match R_ref
    cs_ratio = (d_ref / d_fac) - 1.0  # (n_az,)
    tau_scl = tau_rel[None, :] - tau_ref * cs_ratio[:, None]
    phi_cs = np.pi * km[:, None] * cs_ratio[:, None] * (tau_rel[None, :] ** 2)
    s1 = s_rd * np.exp(1j * phi_cs)

    # Step 2: Range FFT -> Range Compression + Bulk RCMC + SRC
    s1_2d = np.fft.fft(s1, axis=1)
    f_tau = np.fft.fftfreq(n_r, d=1.0 / params.fs_range)

    # Range window across active chirp BW
    in_band = np.abs(f_tau) <= (0.5 * params.chirp_bw)
    n_band = int(np.sum(in_band))
    w_band = make_window(cfg.range_window, n_band, cfg.taylor_nbar, cfg.taylor_sll_db)
    w_freq = np.zeros(n_r, dtype=np.float64)
    idx_b = np.where(in_band)[0]
    w_freq[idx_b[np.argsort(f_tau[idx_b])]] = w_band

    # Range compression + bulk RCM shift
    phi_rc = np.pi * (d_fac[:, None] / (km[:, None] * d_ref)) * (f_tau[None, :] ** 2)
    phi_bulk = 4.0 * np.pi * (r_ref / C_LIGHT) * ((1.0 / d_fac[:, None]) - (1.0 / d_ref)) * f_tau[None, :]
    s2_2d = s1_2d * (w_freq[None, :] * np.exp(1j * (phi_rc + phi_bulk)))

    # Range IFFT
    s2_rd = np.fft.ifft(s2_2d, axis=1) / float(max(params.n_chirp, 1))

    # Step 3: Azimuth Compression + Residual Phase Compensation
    f_rel = f_dop - params.f_dc
    ka_axis = 2.0 * (vr ** 2) / (lam * r0_axis)
    phi_az = -np.pi * (f_rel[:, None] ** 2) / ka_axis[None, :]
    # Residual phase from chirp scaling
    phi_res = -(4.0 * np.pi / C_LIGHT) ** 2 * 0.0  # absorbed for small scene swath; exact quadratic residual:
    phi_cs_res = -np.pi * km[:, None] * cs_ratio[:, None] * (d_fac[:, None] / d_ref) * (tau_rel[None, :] ** 2)

    # Azimuth window across Doppler BW
    b_d = params.doppler_bw
    w_lut = make_window(cfg.az_window, 1024, cfg.taylor_nbar, cfg.taylor_sll_db)
    u_grid = np.linspace(0.0, 1.0, 1024)
    w_az = np.where(
        np.abs(f_rel) <= 0.5 * b_d,
        np.interp(np.clip(f_rel / b_d + 0.5, 0.0, 1.0), u_grid, w_lut),
        0.0,
    )

    s3_rd = s2_rd * (w_az[:, None] * np.exp(1j * (phi_az + phi_cs_res)) / float(max(params.n_ap, 1)))
    img = np.fft.ifft(s3_rd, axis=0)
    return img.astype(np.complex128)
