"""DDR traffic, block-size exploration (M3), and fused-vs-naive performance model."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrafficResult:
    n_fft: int
    n_range: int
    n_ap: int
    n_valid: int
    efficiency: float
    b_raw: int
    b_interm: int
    b_out: int
    fused_bytes_block: int
    naive_bytes_block: int
    reduction_ratio: float
    fused_bytes_per_valid_line: float
    naive_bytes_per_valid_line: float
    onchip_buf_bytes_g32_h16: int
    fused_bytes_scene_8k: float
    naive_bytes_scene_8k: float
    ddr_peak_gbps: float
    burst_efficiency: float
    effective_gbps: float
    est_time_block_ms: float
    est_time_scene_8k_ms: float


def analyze_block_config(
    n_fft: int,
    n_range: int = 2048,
    n_ap: int = 955,
    b_raw: int = 4,
    b_interm: int = 4,
    b_out: int = 4,
    g_cols: int = 32,
    halo_bins: int = 16,
    ddr_peak_gbps: float = 19.2,
    burst_efficiency: float = 0.65,
    scene_az: int = 8192,
    scene_range: int = 8192,
) -> TrafficResult:
    """Compute DDR traffic and lower-bound time estimates for fused vs naive RDA pipelines.

    Fused minimum (Section 6.2):
      4 block-sized transfers:
        1) raw read (N_fft * N_r * B_raw)
        2) K1 tiled intermediate write (N_fft * N_r * B_interm)
        3) K2 tiled intermediate read (N_fft * N_r * B_interm)
        4) K2 image write (N_valid * N_r * B_out) -- note conservative block-sized upper bound uses N_fft

    Naive one-kernel-per-stage baseline (Section 6.2):
      5 separate stages each reading & writing DDR (10 transfers total):
        Range FFT (R+W), Range MF+IFFT (R+W), Azimuth FFT (R+W), RCMC (R+W), Az MF+IFFT (R+W).
      Plus non-tiled row-major transpose penalty if strided access degrades burst efficiency.
    """
    n_valid = n_fft - n_ap
    eff = n_valid / float(n_fft)
    samples_block = n_fft * n_range

    # Fused: raw read + interm write + interm read + output write (only N_valid lines written out,
    # or full N_fft block if uniform; we count full N_fft for raw+interm and N_valid for final image)
    fused_bytes = (
        samples_block * b_raw
        + 2 * samples_block * b_interm
        + (n_valid * n_range) * b_out
    )

    # Naive: 5 stages * (read + write) = 10 block-sized transfers (interm precision across stages)
    naive_bytes = (
        samples_block * b_raw
        + 8 * samples_block * b_interm
        + (n_valid * n_range) * b_out
    )

    # Scene-scale (8192 x 8192) requires ceil(scene_az / n_valid) azimuth blocks * (scene_range / n_range) range strips
    n_az_blocks = (scene_az + n_valid - 1) // n_valid
    n_rng_strips = scene_range / float(n_range)
    fused_scene = fused_bytes * n_az_blocks * n_rng_strips
    naive_scene = naive_bytes * n_az_blocks * n_rng_strips

    eff_gbps = ddr_peak_gbps * burst_efficiency
    # 1 GB/s = 1e9 bytes/s
    time_block_ms = (fused_bytes / (eff_gbps * 1e9)) * 1e3
    time_scene_ms = (fused_scene / (eff_gbps * 1e9)) * 1e3

    onchip_buf = n_fft * (g_cols + halo_bins) * b_interm

    return TrafficResult(
        n_fft=n_fft,
        n_range=n_range,
        n_ap=n_ap,
        n_valid=n_valid,
        efficiency=eff,
        b_raw=b_raw,
        b_interm=b_interm,
        b_out=b_out,
        fused_bytes_block=fused_bytes,
        naive_bytes_block=naive_bytes,
        reduction_ratio=naive_bytes / float(fused_bytes),
        fused_bytes_per_valid_line=fused_bytes / float(n_valid),
        naive_bytes_per_valid_line=naive_bytes / float(n_valid),
        onchip_buf_bytes_g32_h16=onchip_buf,
        fused_bytes_scene_8k=fused_scene,
        naive_bytes_scene_8k=naive_scene,
        ddr_peak_gbps=ddr_peak_gbps,
        burst_efficiency=burst_efficiency,
        effective_gbps=eff_gbps,
        est_time_block_ms=time_block_ms,
        est_time_scene_8k_ms=time_scene_ms,
    )


def generate_report(out_path: Path | None = None) -> str:
    ddr_peak = 19.2  # 64-bit DDR4-2400 peak (GB/s) per AMD UltraScale+ datasheet
    default_eff = 0.65

    lines = [
        "# M3 DDR Traffic & Block-Size Exploration Report",
        "",
        "> **Estimate Disclaimer:** All bandwidth and latency figures below are analytical DDR traffic lower-bound **estimates** assuming a 64-bit DDR4-2400 interface (`19.2 GB/s` datasheet peak) and stated burst efficiencies; no board hardware measurements were performed.",
        "",
        "## 1. Block-Size Trade-Off (`N_fft` in `{2048, 4096, 8192}`, `N_range = 2048`, `N_ap = 955`)",
        "",
        "| `N_fft` | `N_valid` | Block Eff | Fused / Block (MiB) | Naive / Block (MiB) | Traffic Reduction | K2 On-Chip Buf (`G=32,H=16,4B`) | Est Time / Block @ 65% eff (ms) | Scene 8k x 8k Fused (MiB) | Scene 8k x 8k Naive (MiB) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for n_fft in (2048, 4096, 8192):
        r = analyze_block_config(n_fft=n_fft, ddr_peak_gbps=ddr_peak, burst_efficiency=default_eff)
        mib = 1024.0 * 1024.0
        lines.append(
            f"| {r.n_fft} | {r.n_valid} | {r.efficiency*100:.1f}% | "
            f"{r.fused_bytes_block/mib:.2f} | {r.naive_bytes_block/mib:.2f} | "
            f"{r.reduction_ratio:.2f}x | {r.onchip_buf_bytes_g32_h16/1024:.0f} KiB | "
            f"{r.est_time_block_ms:.2f} | {r.fused_bytes_scene_8k/mib:.1f} | {r.naive_bytes_scene_8k/mib:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Intermediate Precision Comparison (`N_fft = 4096`, `N_range = 2048`, `65%` burst efficiency)",
        "",
        "| Intermediate Format | `B_interm` | Fused / Block (MiB) | K2 On-Chip Buf (`G=32,H=16`) | Fits 64 URAMs (2.25 MiB) on `xcku5p`? | Est Time / Block (ms) |",
        "| :--- | ---: | ---: | ---: | :---: | ---: |",
    ])

    for label, b_int in (("16-bit complex BFP (4 B/sample)", 4), ("24-bit complex BFP (6 B/sample)", 6), ("FP32 complex (8 B/sample)", 8)):
        r = analyze_block_config(n_fft=4096, b_interm=b_int, ddr_peak_gbps=ddr_peak, burst_efficiency=default_eff)
        mib = 1024.0 * 1024.0
        buf_mib = r.onchip_buf_bytes_g32_h16 / mib
        fits = "Yes" if buf_mib <= 2.25 else "Tight (reduce G to 16)"
        lines.append(
            f"| {label} | {b_int} B | {r.fused_bytes_block/mib:.2f} | {buf_mib:.2f} MiB | {fits} | {r.est_time_block_ms:.2f} |"
        )

    lines.extend([
        "",
        "## 3. Burst-Efficiency Sweep (`N_fft = 4096`, `N_range = 2048`, `B_s = 4 B`, Peak = `19.2 GB/s`)",
        "",
        "| Burst Efficiency | Effective BW (GB/s) | Fused Block Time (ms, est) | Naive Block Time @ same eff (ms, est) | Fused 8k x 8k Scene Time (ms, est) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])

    for eff in (0.35, 0.50, 0.65, 0.75, 0.85):
        r = analyze_block_config(n_fft=4096, ddr_peak_gbps=ddr_peak, burst_efficiency=eff)
        naive_ms = (r.naive_bytes_block / (r.effective_gbps * 1e9)) * 1e3
        lines.append(
            f"| {eff*100:.0f}% | {r.effective_gbps:.2f} | {r.est_time_block_ms:.2f} | {naive_ms:.2f} | {r.est_time_scene_8k_ms:.2f} |"
        )

    lines.extend([
        "",
        "## 4. Corner-Turn Tiling Impact",
        "",
        "- **Untiled row-major azimuth read**: stride `2048 * 4 B = 8 KiB` per sample causes continuous DDR4 row/page misses if bursts are length 1 (`< 15%` effective BW).",
        "- **Tiled `16 range x 64 azimuth` layout** (`4 KiB` contiguous tile): matches 4 KiB AXI4 burst boundary and DDR4 open-page locality, sustaining `65–80%` burst efficiency (`12.5–15.4 GB/s` effective on 64-bit DDR4-2400, or `3.1–3.8 GB/s` on a single 128-bit AXI port @ 300 MHz).",
    ])

    report = "\n".join(lines) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("docs/results/traffic_report.md"))
    args = parser.parse_args()
    text = generate_report(args.out)
    print(f"Wrote {args.out} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
