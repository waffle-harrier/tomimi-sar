"""Sentinel-1 Level-0 Stripmap loader, validator, and checksum utilities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sentinel1decoder as s1

from .config import C_LIGHT, RDAConfig, RadarParams
from .estimation import compute_ka_ephemeris, estimate_doppler_centroid_accc
from .processor import RDAResult, range_compress, run_rda

# Sentinel-1 Level-0 Stripmap swath codes are 1..6; IW/EW TOPS swaths are 10..12+
STRIPMAP_SWATHS = {1, 2, 3, 4, 5, 6}
TOPS_IW_EW_SWATHS = {10, 11, 12, 20, 21, 22, 23, 24}

# Range decimation code -> sampling frequency (Hz) from Sentinel-1 Level-0 Product Spec
RANGE_SAMPLE_RATE_HZ: dict[int, float] = {
    0: 3 * 37.53472224e6,         # 112.60 MHz (no decimation / 3*F_REF)
    1: (8.0 / 3.0) * 37.53472224e6,
    2: 2.0 * 37.53472224e6,
    3: (4.0 / 3.0) * 37.53472224e6,  # ~50.05 MHz
    4: (16.0 / 9.0) * 37.53472224e6,
    5: (3.0 / 2.0) * 37.53472224e6,
    6: (4.0 / 3.0) * 37.53472224e6,
    7: 1.0 * 37.53472224e6,
}


@dataclass
class Sentinel1StripmapBlock:
    """Decoded Sentinel-1 Stripmap echo block with derived radar geometry."""

    raw_iq: np.ndarray
    params: RadarParams
    swath_num: int
    chunk_id: int
    sha256: str


def compute_sha256(path: str | Path, chunk_bytes: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_product_name_is_stripmap(path: str | Path) -> None:
    """Reject IW/EW/WV product names before opening."""
    name = Path(path).name.upper()
    if "_IW_" in name or "_EW_" in name or "_WV_" in name:
        raise ValueError(
            f"Unsupported Sentinel-1 mode in '{name}': IW/EW/WV are out of scope (Stripmap S1-S6 only)."
        )


def resolve_l0_dat_file(product_path: str | Path) -> Path:
    """Locate the primary measurement .dat file from a .SAFE folder or direct .dat path."""
    p = Path(product_path)
    verify_product_name_is_stripmap(p)
    if p.is_file():
        return p
    if p.is_dir():
        dats = sorted(
            f for f in p.rglob("*.dat")
            if "annot" not in f.name.lower() and "index" not in f.name.lower()
        )
        if not dats:
            raise FileNotFoundError(f"No Level-0 measurement .dat file found under {p}")
        for d in dats:
            verify_product_name_is_stripmap(d)
        return dats[0]
    raise FileNotFoundError(f"Product path does not exist: {p}")


def extract_effective_velocity(ephemeris_df: Any, r0_center: float) -> float:
    """Compute effective radar velocity Vr from orbital state vectors (approx sqrt(V_sat * V_g))."""
    vx = float(np.mean(ephemeris_df["X-axis position ECEF"].iloc[:] if False else ephemeris_df["X-axis velocity ECEF"]))
    vy = float(np.mean(ephemeris_df["Y-axis velocity ECEF"]))
    vz = float(np.mean(ephemeris_df["Z-axis velocity ECEF"]))
    v_sat = float(np.sqrt(vx ** 2 + vy ** 2 + vz ** 2))
    # Approximate orbital-to-ground effective velocity factor at ~700 km altitude (R_e / (R_e + h))
    r_earth = 6_371_000.0
    pos_cols = ("X-axis position ECEF", "Y-axis position ECEF", "Z-axis position ECEF")
    if all(c in ephemeris_df.columns for c in pos_cols):
        px = float(np.mean(ephemeris_df[pos_cols[0]]))
        py = float(np.mean(ephemeris_df[pos_cols[1]]))
        pz = float(np.mean(ephemeris_df[pos_cols[2]]))
        r_sat = float(np.sqrt(px ** 2 + py ** 2 + pz ** 2))
        ratio = r_earth / max(r_sat, r_earth)
    else:
        ratio = r_earth / (r_earth + 693_000.0)
    return v_sat * float(np.sqrt(ratio))


def _power_of_two_crop(arr: np.ndarray, max_az: int, max_range: int) -> np.ndarray:
    """Crop a 2-D array to largest powers of two <= min(shape, max_dim)."""
    def pow2_le(n: int) -> int:
        p = 1
        while (p << 1) <= n:
            p <<= 1
        return p

    n_az = pow2_le(min(arr.shape[0], max_az))
    n_r = pow2_le(min(arr.shape[1], max_range))
    return np.ascontiguousarray(arr[:n_az, :n_r], dtype=np.complex128)


def load_sentinel1_stripmap(
    product_path: str | Path,
    chunk_id: int | None = None,
    max_az: int = 4096,
    max_range: int = 2048,
) -> Sentinel1StripmapBlock:
    """Decode a Sentinel-1 Level-0 Stripmap chunk into complex I/Q and RadarParams."""
    dat_file = resolve_l0_dat_file(product_path)
    sha256 = compute_sha256(dat_file)

    l0 = s1.Level0File(str(dat_file))
    summary = l0.get_chunks_summary()

    # Reject TOPS IW/EW burst data
    if any(k.startswith("echo_swath_") for k in summary):
        raise ValueError(
            f"Product '{dat_file.name}' contains IW/EW TOPS swaths ({list(summary.keys())}), which are out of scope."
        )
    echo_chunks = summary.get("echo", [])
    if not echo_chunks:
        raise ValueError(f"No Stripmap echo chunks found in '{dat_file.name}'. Summary: {summary}")

    cid = echo_chunks[0] if chunk_id is None else chunk_id
    consts = l0.get_acquisition_chunk_constants(cid)
    swath = int(consts["swath_num"])
    if swath in TOPS_IW_EW_SWATHS or swath not in STRIPMAP_SWATHS:
        raise ValueError(f"Chunk {cid} swath {swath} is not a valid Stripmap swath (expected 1..6).")

    meta = l0.get_acquisition_chunk_metadata(cid)
    pri = float(consts["pri"])
    swst = float(consts["swst"])
    prf = 1.0 / pri

    # Extract range sampling rate and chirp parameters from first packet metadata
    row0 = meta.iloc[0]
    rgdec = int(row0.get("Range Decimation", 3))
    fs_range = RANGE_SAMPLE_RATE_HZ.get(rgdec, 50.046296e6)
    chirp_dur = float(row0.get("Tx Pulse Length", 40.0e-6))
    ramp_rate = abs(float(row0.get("Tx Pulse Ramp Rate", 1.5e12)))
    chirp_bw = min(ramp_rate * chirp_dur, fs_range * 0.95)
    if chirp_bw <= 0:
        chirp_bw = 0.8 * fs_range

    raw_full = l0.get_acquisition_chunk_data(cid)
    raw_block = _power_of_two_crop(raw_full, max_az=max_az, max_range=max_range)
    n_az, n_r = raw_block.shape

    r0_near = 0.5 * C_LIGHT * swst
    dr = C_LIGHT / (2.0 * fs_range)
    r0_center = r0_near + (n_r // 2) * dr

    vr = extract_effective_velocity(l0.ephemeris, r0_center)

    params = RadarParams(
        fc=s1.constants.TX_FREQ_HZ,
        chirp_bw=chirp_bw,
        chirp_duration=chirp_dur,
        fs_range=fs_range,
        prf=prf,
        vr=vr,
        r0_center=r0_center,
        antenna_length=12.3,
        f_dc=0.0,
        n_range=n_r,
        n_az=n_az,
    )
    return Sentinel1StripmapBlock(
        raw_iq=raw_block,
        params=params,
        swath_num=swath,
        chunk_id=cid,
        sha256=sha256,
    )


def focus_sentinel1_block(
    block: Sentinel1StripmapBlock,
    cfg: RDAConfig | None = None,
) -> RDAResult:
    """Estimate host tables (f_dc via ACCC, Ka via ephemeris) and focus Sentinel-1 block."""
    if cfg is None:
        cfg = RDAConfig()
    rc = range_compress(block.raw_iq, block.params, cfg)
    fdc_est = estimate_doppler_centroid_accc(rc, block.params.prf)
    # Smooth per-range-bin estimate with median for robust stripmap centroid
    fdc_median = float(np.median(fdc_est))
    fdc_table = np.full(block.params.n_range, fdc_median, dtype=np.float64)
    ka_table = compute_ka_ephemeris(block.params.r0_axis(), block.params.vr, block.params.wavelength)
    return run_rda(block.raw_iq, block.params, cfg=cfg, f_dc_table=fdc_table, ka_table=ka_table)
