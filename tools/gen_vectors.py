"""Generate golden test vectors for HLS testbenches (Size S and Size M)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from golden.rda import RDAConfig, export_test_vectors, run_rda, simulate_raw
from golden.rda.config import RadarParams
from golden.rda.estimation import estimate_doppler_ambiguity, estimate_doppler_centroid_accc
from golden.rda.processor import range_compress
from golden.rda.radarsat1 import load_radarsat1_cddata
from golden.scenarios import build_scenario


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["S", "M", "all"], default="all")
    parser.add_argument("--out-root", type=Path, default=Path("vectors"))
    args = parser.parse_args()

    cfg = RDAConfig()
    jobs = []
    if args.size in ("S", "all"):
        jobs.extend([("S", "S-A"), ("S", "S-B"), ("S", "S-C"), ("S", "S-D")])
    if args.size in ("M", "all"):
        jobs.extend([("M", "S-A"), ("M", "S-C")])

    for sz, sid in jobs:
        spec = build_scenario(sid, size_class=sz)
        raw = simulate_raw(spec.params, spec.targets, snr_db=spec.snr_db, seed=spec.seed)
        res = run_rda(raw, spec.params, cfg=cfg)
        out_dir = args.out_root / f"{sz}_{sid}"
        export_test_vectors(out_dir, raw, res, spec.params, cfg)
        print(f"Exported vectors to {out_dir} ({spec.params.n_az}x{spec.params.n_range})")

    cddata = Path("data/radarsat1/CDdata1.mat")
    if args.size in ("M", "all") and cddata.exists():
        blk = load_radarsat1_cddata(cddata, n_az_pad=4096, n_range_pad=2048)
        rad_cfg = RDAConfig(enable_src=True)
        rc = range_compress(blk.raw_iq, blk.params, rad_cfg)
        fdc_bb = float(np.median(estimate_doppler_centroid_accc(rc[:1536, :2048], blk.params.prf)))
        _, f_dc_full = estimate_doppler_ambiguity(rc, blk.params, fdc_bb, m_min=-10, m_max=10)
        p = blk.params
        params_full = RadarParams(
            fc=p.fc,
            chirp_bw=p.chirp_bw,
            chirp_duration=p.chirp_duration,
            fs_range=p.fs_range,
            prf=p.prf,
            vr=p.vr,
            r0_center=p.r0_center,
            antenna_length=p.antenna_length,
            f_dc=f_dc_full,
            chirp_sign=p.chirp_sign,
            r0_near=p.r0_near,
            az_proc_bw=p.az_proc_bw,
            n_range=p.n_range,
            n_az=p.n_az,
        )
        res_rad = run_rda(blk.raw_iq, params_full, cfg=rad_cfg)
        out_rad = args.out_root / "M_RAD1"
        export_test_vectors(out_rad, blk.raw_iq, res_rad, params_full, rad_cfg)
        print(f"Exported vectors to {out_rad} ({params_full.n_az}x{params_full.n_range})")


if __name__ == "__main__":
    main()
