"""Export and load golden stage dumps (.npy and HLS binary layout)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import C_LIGHT, RDAConfig, RadarParams
from .processor import RDAResult, build_range_matched_filter, build_sinc_lut, stage_dict


def write_complex_f32_bin(path: Path, arr: np.ndarray) -> None:
    """Write complex array as interleaved little-endian float32 (re, im) row-major."""
    c64 = np.ascontiguousarray(arr, dtype=np.complex64)
    # complex64 is already interleaved (float32 re, float32 im)
    c64.view(np.float32).astype("<f4").tofile(path)


def read_complex_f32_bin(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    """Read interleaved little-endian float32 (re, im) binary back to complex128."""
    raw = np.fromfile(path, dtype="<f4")
    c64 = raw.astype(np.float32).view(np.complex64)
    return c64.reshape(shape).astype(np.complex128)


def write_complex_i16_bin(path: Path, arr: np.ndarray, scale: float) -> None:
    """Quantize complex array by `scale` and write interleaved little-endian int16 (re, im)."""
    re = np.clip(np.rint(np.real(arr) * scale), -32768, 32767).astype("<i2")
    im = np.clip(np.rint(np.imag(arr) * scale), -32768, 32767).astype("<i2")
    interleaved = np.empty(arr.size * 2, dtype="<i2")
    interleaved[0::2] = re.ravel()
    interleaved[1::2] = im.ravel()
    interleaved.tofile(path)


def export_test_vectors(
    out_dir: str | Path,
    raw: np.ndarray,
    res: RDAResult,
    params: RadarParams,
    cfg: RDAConfig,
    rcmc_phases: int = 32,
) -> Path:
    """Save .npy stage dumps and HLS-ready binary vectors + metadata."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save raw and stages as .npy
    np.save(out / "raw.npy", raw)
    for name, arr in stage_dict(res).items():
        np.save(out / f"{name}.npy", arr)

    # Binary float32 vectors for HLS float reference kernels & comparison
    write_complex_f32_bin(out / "raw_f32.bin", raw)
    for name, arr in stage_dict(res).items():
        write_complex_f32_bin(out / f"{name}_f32.bin", arr)

    # Quantized int16 raw input (full-scale = 16384 for headroom)
    peak = float(max(np.max(np.abs(np.real(raw))), np.max(np.abs(np.imag(raw))), 1e-30))
    raw_scale = 16384.0 / peak
    write_complex_i16_bin(out / "raw_i16.bin", raw, raw_scale)

    # Host filters & tables
    h_r = build_range_matched_filter(params, cfg)
    if cfg.enable_src and abs(params.f_dc) > 1e-6:
        # Fold Range-Doppler centroid SRC into K1's range matched filter
        f_tau = np.fft.fftfreq(params.n_range, d=1.0 / params.fs_range)
        beta_c = (params.wavelength * params.f_dc) / (2.0 * params.vr)
        d_c = float(np.sqrt(max(1.0 - beta_c * beta_c, 1e-12)))
        k_src_c = (2.0 * (params.vr ** 2) * (params.fc ** 3) * (d_c ** 3)) / (
            C_LIGHT * params.r0_center * (params.f_dc ** 2)
        )
        h_r = h_r * np.exp(-1j * np.pi * (f_tau ** 2) / k_src_c)
    write_complex_f32_bin(out / "hr_f32.bin", h_r)
    np.asarray(res.f_dc_table, dtype="<f4").tofile(out / "fdc_f32.bin")
    np.asarray(res.ka_table, dtype="<f4").tofile(out / "ka_f32.bin")
    r0_arr = np.asarray(params.r0_axis(), dtype=np.float64)
    np.asarray(r0_arr, dtype="<f4").tofile(out / "r0_f32.bin")

    # Bulk integer RCM shift (used by K2 rolling buffer on high-squint scenes)
    f_mat = res.doppler_axis[:, None] if res.doppler_axis.ndim == 1 else res.doppler_axis
    beta_rd = (params.wavelength * f_mat) / (2.0 * params.vr)
    d_rd = np.sqrt(np.maximum(1.0 - beta_rd * beta_rd, 1e-12))
    shifts = (r0_arr[None, :] * ((1.0 / d_rd) - 1.0)) / params.dr
    bulk_rcm_bins = max(0, int(np.floor(float(np.min(shifts)))))

    # 8-tap sinc LUT
    lut = build_sinc_lut(num_taps=8, num_phases=rcmc_phases)
    np.asarray(lut, dtype="<f4").tofile(out / "rcmc_lut_f32.bin")

    meta = {
        "n_az": params.n_az,
        "n_range": params.n_range,
        "n_ap": params.n_ap,
        "n_chirp": params.n_chirp,
        "prf": params.prf,
        "fs_range": params.fs_range,
        "vr": params.vr,
        "wavelength": params.wavelength,
        "dr": params.dr,
        "dx": params.dx,
        "f_dc_scalar": params.f_dc,
        "az_proc_bw": float(params.effective_az_bw),
        "bulk_rcm_bins": bulk_rcm_bins,
        "chirp_sign": int(params.chirp_sign),
        "raw_i16_scale": raw_scale,
        "rcmc_kernel": cfg.rcmc_kernel,
        "rcmc_phases": rcmc_phases,
        "range_window": cfg.range_window,
        "az_window": cfg.az_window,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
