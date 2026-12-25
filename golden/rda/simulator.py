"""Deterministic float64 stripmap SAR raw-data simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .config import C_LIGHT, RadarParams


@dataclass(frozen=True)
class PointTarget:
    """Point scatterer specified in focused image (azimuth, range) pixel coordinates."""

    az_idx: float
    range_idx: float
    amplitude: float = 1.0
    phase_rad: float = 0.0


def build_chirp_replica(params: RadarParams) -> np.ndarray:
    """Return complex baseband LFM chirp replica of length params.n_chirp (float64/complex128).

    Index n_p // 2 corresponds to t = 0 so matched filtering produces zero group-delay bias.
    """
    n_p = params.n_chirp
    t = (np.arange(n_p, dtype=np.float64) - float(n_p // 2)) / params.fs_range
    phase = np.pi * params.kr * (t ** 2)
    return np.exp(1j * phase).astype(np.complex128)


def simulate_raw(
    params: RadarParams,
    targets: Sequence[PointTarget],
    snr_db: float | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Simulate deterministic raw stripmap SAR I/Q data (shape: (n_az, n_range), complex128).

    Each target at (az_idx, range_idx) corresponds to beam-center azimuth time eta_c and
    zero-Doppler slant range R0, with hyperbolic slant range R(eta) = sqrt(R0^2 + Vr^2*(eta - eta_zd)^2)
    where eta_zd = eta_c + f_dc / Ka(R0).
    """
    params.assert_consistent()
    n_az = params.n_az
    n_r = params.n_range
    raw = np.zeros((n_az, n_r), dtype=np.complex128)

    eta = np.arange(n_az, dtype=np.float64) / params.prf
    tau = np.arange(n_r, dtype=np.float64) / params.fs_range
    r0_axis = np.asarray(params.r0_axis(), dtype=np.float64)

    half_tp = 0.5 * params.chirp_duration
    half_ta = 0.5 * params.ta
    lam = params.wavelength

    for tgt in targets:
        # Interpolate R0 at possibly fractional range_idx
        r0 = float(params.r0_center + (tgt.range_idx - (n_r // 2)) * params.dr)
        tau_0 = float(tgt.range_idx) / params.fs_range
        eta_c = float(tgt.az_idx) / params.prf
        ka = params.ka_at_range(r0)
        # Zero-Doppler crossing time so beam-center (eta_c) has instantaneous Doppler f_dc
        eta_zd = eta_c + params.f_dc / ka

        # Hyperbolic slant range R(eta)
        r_eta = np.sqrt(r0 ** 2 + (params.vr * (eta - eta_zd)) ** 2)
        d_tau_az = 2.0 * (r_eta - r0) / C_LIGHT
        tau_tgt = tau_0 + d_tau_az  # (n_az,)

        # Illumination window centered at beam center eta_c over synthetic aperture Ta
        az_mask = np.abs(eta - eta_c) <= half_ta
        if not np.any(az_mask):
            continue

        eta_active = eta[az_mask]
        r_active = r_eta[az_mask]
        tau_active = tau_tgt[az_mask][:, None]  # (n_active, 1)

        # Fast-time delay relative to target slant range
        t_fast = tau[None, :] - tau_active  # (n_active, n_r)
        rng_mask = np.abs(t_fast) <= half_tp

        az_phase = -4.0 * np.pi * r_active / lam + tgt.phase_rad
        rng_phase = np.pi * params.kr * (t_fast ** 2)
        echo = tgt.amplitude * np.exp(1j * (az_phase[:, None] + rng_phase))
        echo *= rng_mask
        raw[az_mask, :] += echo

    if snr_db is not None:
        rng = np.random.default_rng(seed)
        sig_power = float(np.mean(np.abs(raw) ** 2))
        if sig_power > 0:
            noise_power = sig_power / (10.0 ** (snr_db / 10.0))
            sigma = np.sqrt(noise_power / 2.0)
            noise = sigma * (
                rng.standard_normal(raw.shape) + 1j * rng.standard_normal(raw.shape)
            )
            raw = raw + noise

    return raw
