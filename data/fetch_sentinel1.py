"""Sentinel-1 Level-0 Stripmap fetch-instruction / validator / checksum / focus CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from golden.rda import RDAConfig
from golden.rda.sentinel1 import focus_sentinel1_block, load_sentinel1_stripmap


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate, checksum, decode, and focus a user-downloaded Sentinel-1 Stripmap L0 product."
    )
    parser.add_argument(
        "--product",
        type=Path,
        default=None,
        help="Path to downloaded .SAFE directory or measurement .dat file.",
    )
    parser.add_argument("--max-az", type=int, default=4096)
    parser.add_argument("--max-range", type=int, default=2048)
    parser.add_argument("--checksum-file", type=Path, default=Path("data/checksums.sha256"))
    args = parser.parse_args()

    if args.product is None:
        print(
            "No --product provided.\n"
            "Please download a Sentinel-1 Level-0 Stripmap (SM_RAW__0S, e.g. S1A_S1_RAW__0SDH_*.SAFE)\n"
            "from https://dataspace.copernicus.eu/ into data/s1_stripmap/ (see data/README.md),\n"
            "then re-run with: --product data/s1_stripmap/<PRODUCT>.SAFE"
        )
        return

    block = load_sentinel1_stripmap(args.product, max_az=args.max_az, max_range=args.max_range)
    args.checksum_file.parent.mkdir(parents=True, exist_ok=True)
    line = f"{block.sha256}  {args.product}\n"
    args.checksum_file.write_text(line, encoding="utf-8")
    print(f"Verified Stripmap swath S{block.swath_num}, chunk {block.chunk_id}, shape={block.raw_iq.shape}")
    print(f"SHA-256 recorded in {args.checksum_file}: {block.sha256}")

    res = focus_sentinel1_block(block, RDAConfig())
    mag = np.abs(res.stage5_image)
    contrast = float(np.std(mag) / max(np.mean(mag), 1e-12))
    print(
        f"Focused image: peak={mag.max():.3f}, mean={mag.mean():.3f}, "
        f"contrast={contrast:.3f}, median f_dc={np.median(res.f_dc_table):.2f} Hz"
    )


if __name__ == "__main__":
    main()
