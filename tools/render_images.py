"""Render log-magnitude SAR PNG previews from golden .npy and HLS .bin outputs."""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

from golden.rda.vectors import read_complex_f32_bin


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_png_gray(path: Path, img_u8: np.ndarray) -> None:
    """Write 2-D uint8 grayscale array as a PNG file using stdlib zlib."""
    h, w = img_u8.shape
    raw_rows = b"".join(b"\x00" + np.ascontiguousarray(img_u8[r]).tobytes() for r in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def sar_db_bounds(
    arr: np.ndarray,
    dyn_range_db: float = 45.0,
    lo_pct: float = 2.0,
    hi_pct: float = 99.7,
) -> tuple[float, float, float]:
    """Return (lo_db, hi_db, floor_eps) for calibrated SAR grayscale mapping."""
    mag = np.abs(arr)
    nz = mag[mag > 0]
    floor_eps = float(np.min(nz) * 1e-3) if nz.size > 0 else 1e-12
    db = 20.0 * np.log10(mag + floor_eps)
    sample = db[mag > 0] if nz.size > 0 else db
    hi = float(np.percentile(sample, hi_pct))
    lo = max(float(np.percentile(sample, lo_pct)), hi - dyn_range_db)
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi, floor_eps


def to_sar_log_u8_fixed(arr: np.ndarray, lo: float, hi: float, floor_eps: float) -> np.ndarray:
    """Apply fixed (lo, hi) dB scaling to a complex SAR array."""
    db = 20.0 * np.log10(np.abs(arr) + floor_eps)
    norm = np.clip((db - lo) / (hi - lo), 0.0, 1.0)
    return np.rint(norm * 255.0).astype(np.uint8)


def to_sar_log_u8(
    arr: np.ndarray,
    dyn_range_db: float = 45.0,
    lo_pct: float = 2.0,
    hi_pct: float = 99.7,
) -> np.ndarray:
    """Convert complex SAR array into log-magnitude uint8 grayscale with percentile clipping."""
    lo, hi, floor_eps = sar_db_bounds(arr, dyn_range_db, lo_pct, hi_pct)
    return to_sar_log_u8_fixed(arr, lo, hi, floor_eps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("docs/results/images"))
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. RADARSAT-1 Vancouver (real dataset, M_RAD1: active swath ~1536 x 1536 inside 4096 x 2048)
    rad_dir = Path("vectors/M_RAD1")
    if rad_dir.exists():
        raw = np.load(rad_dir / "raw.npy")[:1536, :1536]
        s1 = np.load(rad_dir / "stage1_rc.npy")[:1536, :1536]
        s5 = np.load(rad_dir / "stage5_image.npy")[:1536, :1536]

        write_png_gray(out_dir / "rad1_raw.png", to_sar_log_u8(raw, dyn_range_db=30.0, lo_pct=1.0, hi_pct=99.5))
        write_png_gray(out_dir / "rad1_stage1_rc.png", to_sar_log_u8(s1, dyn_range_db=35.0, lo_pct=2.0, hi_pct=99.7))
        write_png_gray(out_dir / "rad1_stage5_focused.png", to_sar_log_u8(s5, dyn_range_db=42.0, lo_pct=2.0, hi_pct=99.8))
        print(f"Rendered RADARSAT-1 images in {out_dir}")

    # 2. Simulated Size M (S-C) center crop around point targets + full downsampled 1024x1024
    msc_dir = Path("vectors/M_S-C")
    if msc_dir.exists():
        s5_m = np.load(msc_dir / "stage5_image.npy")
        # 4x2 stride preview (1024 x 1024) using local max-pooling so point targets stay bright
        s5_pool = np.max(np.abs(s5_m).reshape(1024, 4, 1024, 2), axis=(1, 3))
        write_png_gray(out_dir / "m_sc_stage5_focused.png", to_sar_log_u8(s5_pool, dyn_range_db=55.0, lo_pct=5.0, hi_pct=100.0))

    # 3. Simulated Size S (S-C) Golden vs HLS K1->K3->K2 comparison (all 5 stages + 2x upscale)
    ssc_dir = Path("vectors/S_S-C")
    if ssc_dir.exists():
        stages = [
            ("stage1_rc", "hls_stage1_rc_f32.bin", 35.0),
            ("stage2_az_fft", "hls_stage2_az_fft_f32.bin", 45.0),
            ("stage3_rcmc", "hls_stage3_rcmc_f32.bin", 45.0),
            ("stage4_az_comp", "hls_stage4_az_comp_f32.bin", 45.0),
            ("stage5_image", "hls_stage5_image_f32.bin", 55.0),
        ]
        strip_rows = []
        for st_name, hls_fname, dyn_db in stages:
            g_arr = np.load(ssc_dir / f"{st_name}.npy")
            hi_pct = 99.9 if st_name != "stage5_image" else 100.0
            lo, hi, eps = sar_db_bounds(g_arr, dyn_range_db=dyn_db, lo_pct=2.0, hi_pct=hi_pct)
            g_u8 = to_sar_log_u8_fixed(g_arr, lo, hi, eps)
            g_2x = np.repeat(np.repeat(g_u8, 2, axis=0), 2, axis=1)
            write_png_gray(out_dir / f"s_sc_golden_{st_name}.png", g_2x)
            if st_name == "stage5_image":
                write_png_gray(out_dir / "s_sc_golden.png", g_2x)

            hls_p = ssc_dir / hls_fname
            if hls_p.exists():
                h_arr = read_complex_f32_bin(hls_p, g_arr.shape)
                num = float(np.sum(np.abs(h_arr - g_arr) ** 2))
                den = float(np.sum(np.abs(g_arr) ** 2))
                nmse = 10.0 * np.log10(num / den) if den > 0 and num > 0 else -150.0
                print(f"S_S-C {st_name} HLS vs Golden NMSE = {nmse:.2f} dB")

                h_u8 = to_sar_log_u8_fixed(h_arr, lo, hi, eps)
                h_2x = np.repeat(np.repeat(h_u8, 2, axis=0), 2, axis=1)
                write_png_gray(out_dir / f"s_sc_hls_{st_name}.png", h_2x)
                if st_name == "stage5_image":
                    write_png_gray(out_dir / "s_sc_hls.png", h_2x)
                    div = np.full((512, 8), 255, dtype=np.uint8)
                    write_png_gray(out_dir / "s_sc_golden_vs_hls.png", np.hstack([g_2x, div, h_2x]))

                # Also stack stage pair cleanly: (256x256 native so 5 stages fit in 1 crisp strip)
                div_s = np.full((256, 6), 255, dtype=np.uint8)
                strip_rows.append(np.hstack([g_u8, div_s, h_u8]))

        if len(strip_rows) == 5:
            hsep = np.full((6, strip_rows[0].shape[1]), 255, dtype=np.uint8)
            combined = strip_rows[0]
            for r_img in strip_rows[1:]:
                combined = np.vstack([combined, hsep, r_img])
            write_png_gray(out_dir / "s_sc_all5_golden_vs_hls.png", combined)
            print("Rendered S_S-C all 5 stages Golden vs HLS strip")

    # 4. RADARSAT-1 Vancouver HLS 5 stages (if dumped under vectors/M_RAD1/hls_stage*_f32.bin)
    if rad_dir.exists() and (rad_dir / "hls_stage5_image_f32.bin").exists():
        rad_stages = [
            ("stage1_rc", "hls_stage1_rc_f32.bin", 35.0),
            ("stage2_az_fft", "hls_stage2_az_fft_f32.bin", 42.0),
            ("stage3_rcmc", "hls_stage3_rcmc_f32.bin", 42.0),
            ("stage4_az_comp", "hls_stage4_az_comp_f32.bin", 42.0),
            ("stage5_image", "hls_stage5_image_f32.bin", 42.0),
        ]
        rad_strip = []
        for st_name, hls_fname, dyn_db in rad_stages:
            h_p = rad_dir / hls_fname
            if h_p.exists():
                g_arr = np.load(rad_dir / f"{st_name}.npy")[:1536, :1536]
                h_arr = read_complex_f32_bin(h_p, (4096, 2048))[:1536, :1536]
                # For stage2, K2 skips columns < bulk_tile_off*16 (64); measure active cols [64:1536]
                c0 = 64 if st_name == "stage2_az_fft" else 0
                num = float(np.sum(np.abs(h_arr[:, c0:] - g_arr[:, c0:]) ** 2))
                den = float(np.sum(np.abs(g_arr[:, c0:]) ** 2))
                nmse = 10.0 * np.log10(num / den) if den > 0 and num > 0 else -150.0
                print(f"M_RAD1 {st_name} HLS vs Golden NMSE (active crop) = {nmse:.2f} dB")

                lo_r, hi_r, eps_r = sar_db_bounds(g_arr, dyn_range_db=dyn_db, lo_pct=2.0, hi_pct=99.8)
                g_u8 = to_sar_log_u8_fixed(g_arr, lo_r, hi_r, eps_r)
                h_u8 = to_sar_log_u8_fixed(h_arr, lo_r, hi_r, eps_r)
                write_png_gray(out_dir / f"rad1_hls_{st_name}.png", h_u8)
                if st_name == "stage5_image":
                    write_png_gray(out_dir / "rad1_stage5_focused.png", g_u8)
                    div5 = np.full((1536, 12), 255, dtype=np.uint8)
                    write_png_gray(out_dir / "rad1_stage5_golden_vs_hls.png", np.hstack([g_u8, div5, h_u8]))

                    # Vessel (893, 733) calibrated 192x192 ROI panels (upscaled 2x -> 384x384)
                    g_roi = g_arr[893 - 96 : 893 + 96, 733 - 96 : 733 + 96]
                    h_roi = h_arr[893 - 96 : 893 + 96, 733 - 96 : 733 + 96]
                    err_roi = np.abs(h_roi - g_roi) * 10.0  # +20 dB residual amplification
                    v_lo, v_hi, v_eps = sar_db_bounds(g_roi, dyn_range_db=42.0, lo_pct=1.0, hi_pct=99.9)
                    for fname, arr_roi in [
                        ("rad1_vessel_golden.png", g_roi),
                        ("rad1_vessel_hls.png", h_roi),
                        ("rad1_vessel_err20db.png", err_roi),
                    ]:
                        u8_r = to_sar_log_u8_fixed(arr_roi, v_lo, v_hi, v_eps)
                        write_png_gray(out_dir / fname, np.repeat(np.repeat(u8_r, 2, axis=0), 2, axis=1))

                # 2x max-pool downscale -> 768x768 for compact 5-stage strip
                g_ds = np.max(g_u8.reshape(768, 2, 768, 2), axis=(1, 3))
                h_ds = np.max(h_u8.reshape(768, 2, 768, 2), axis=(1, 3))
                div_s = np.full((768, 8), 255, dtype=np.uint8)
                rad_strip.append(np.hstack([g_ds, div_s, h_ds]))

        if len(rad_strip) == 5:
            hsep = np.full((8, rad_strip[0].shape[1]), 255, dtype=np.uint8)
            comb = rad_strip[0]
            for r_img in rad_strip[1:]:
                comb = np.vstack([comb, hsep, r_img])
            write_png_gray(out_dir / "rad1_all5_golden_vs_hls.png", comb)
            print("Rendered M_RAD1 all 5 stages Golden vs HLS strip")


if __name__ == "__main__":
    main()
