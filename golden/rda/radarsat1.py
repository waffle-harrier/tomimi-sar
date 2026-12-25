"""RADARSAT-1 Vancouver (Cumming & Wong CDdata1.mat) data loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

from .config import C_LIGHT, RDAConfig, RadarParams
from .estimation import estimate_doppler_ambiguity, estimate_doppler_centroid_accc
from .processor import RDAResult, range_compress, run_rda


@dataclass(frozen=True)
class Radarsat1Block:
    raw_iq: np.ndarray
    params: RadarParams


def load_radarsat1_cddata(
    mat_path: str | Path = "data/radarsat1/CDdata1.mat",
    n_az_pad: int = 2048,
    n_range_pad: int = 4096,
) -> Radarsat1Block:
    """Load Cumming & Wong RADARSAT-1 Vancouver raw I/Q block (CDdata1.mat) into generic RadarParams.

    Exact radar parameters from UBC RRSG extract_data.m / SAR_RADARSAT1_CSA.m:
      fc = 5.300e9 Hz, fs_range = 32.317e6 Hz, Kr = -0.72135e12 Hz/s (down-chirp),
      Tr = 41.74e-6 s, PRF = 1256.98 Hz, Vr = 7062 m/s, t0 = 6.5956e-3 s.
    """
    mat = sio.loadmat(str(mat_path))
    raw_orig = np.asarray(mat["data"], dtype=np.complex128)
    n_az_orig, n_r_orig = raw_orig.shape

    raw_pad = np.zeros((n_az_pad, n_range_pad), dtype=np.complex128)
    raw_pad[:n_az_orig, :n_r_orig] = raw_orig

    fc = 5.300e9
    fs_range = 32.317e6
    kr_abs = 0.72135e12
    chirp_dur = 41.74e-6
    chirp_bw = kr_abs * chirp_dur
    prf = 1256.98
    vr = 7062.0
    t0 = 6.5956e-3
    r0_near = t0 * C_LIGHT / 2.0
    dr = C_LIGHT / (2.0 * fs_range)
    r0_center = r0_near + (n_range_pad // 2) * dr

    # Base RadarParams with f_dc=0 initially; blind estimation resolves full f_dc
    params = RadarParams(
        fc=fc,
        chirp_bw=chirp_bw,
        chirp_duration=chirp_dur,
        fs_range=fs_range,
        prf=prf,
        vr=vr,
        r0_center=r0_center,
        antenna_length=15.0,
        f_dc=0.0,
        chirp_sign=-1,
        r0_near=r0_near,
        az_proc_bw=prf,
        n_range=n_range_pad,
        n_az=n_az_pad,
    )
    params.assert_consistent()
    return Radarsat1Block(raw_iq=raw_pad, params=params)


def focus_radarsat1_via_general_rda(
    blk: Radarsat1Block,
    cfg: RDAConfig | None = None,
) -> tuple[RDAResult, dict[str, float]]:
    """Estimate baseband f_dc + blind ambiguity M_amb, then run the standard run_rda() engine."""
    if cfg is None:
        cfg = RDAConfig(enable_src=True)
    rc = range_compress(blk.raw_iq, blk.params, cfg)
    fdc_bb = float(np.median(estimate_doppler_centroid_accc(rc[:1536, :2048], blk.params.prf)))
    m_amb, f_dc_full = estimate_doppler_ambiguity(rc, blk.params, fdc_bb, m_min=-10, m_max=10)

    params_full = RadarParams(
        fc=blk.params.fc,
        chirp_bw=blk.params.chirp_bw,
        chirp_duration=blk.params.chirp_duration,
        fs_range=blk.params.fs_range,
        prf=blk.params.prf,
        vr=blk.params.vr,
        r0_center=blk.params.r0_center,
        antenna_length=blk.params.antenna_length,
        f_dc=f_dc_full,
        chirp_sign=blk.params.chirp_sign,
        r0_near=blk.params.r0_near,
        az_proc_bw=blk.params.az_proc_bw,
        n_range=blk.params.n_range,
        n_az=blk.params.n_az,
    )
    res = run_rda(blk.raw_iq, params_full, cfg=cfg)
    return res, {"fdc_baseband_hz": fdc_bb, "m_amb": float(m_amb), "fdc_total_hz": f_dc_full}
