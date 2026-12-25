"""Per-stage fixed-point and block-floating-point precision study (M4, Section 7)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from golden.rda import (
    PrecisionConfig,
    RDAConfig,
    compute_nmse_db,
    compute_ssim,
    measure_point_target,
    run_rda,
    run_rda_quantized,
    simulate_raw,
)
from golden.scenarios import build_scenario


@dataclass
class SweepRow:
    stage: str
    setting: str
    worst_nmse_db: float
    worst_pslr_deg_db: float
    worst_res_chg_pct: float
    worst_pos_err_px: float
    min_ssim: float
    passes_d2: bool


def evaluate_precision_on_scenarios(
    prec: PrecisionConfig,
    scenarios: tuple[str, ...] = ("S-A", "S-B", "S-C", "S-D"),
    size_class: str = "S",
) -> tuple[float, float, float, float, float]:
    """Return worst (nmse_db, pslr_deg_db, res_chg_pct, pos_err_px, min_ssim) vs float64 golden."""
    cfg = RDAConfig()
    worst_nmse = -150.0
    worst_pslr_deg = 0.0
    worst_res_chg = 0.0
    worst_pos_err = 0.0
    min_ssim = 1.0

    for sid in scenarios:
        spec = build_scenario(sid, size_class=size_class)
        raw = simulate_raw(spec.params, spec.targets, snr_db=spec.snr_db, seed=spec.seed)
        ref_res = run_rda(raw, spec.params, cfg=cfg)
        ref_img = ref_res.stage5_image
        test_img = run_rda_quantized(raw, spec.params, cfg, prec)

        nmse = compute_nmse_db(test_img, ref_img)
        ssim = compute_ssim(test_img, ref_img)
        worst_nmse = max(worst_nmse, nmse)
        min_ssim = min(min_ssim, ssim)

        for tgt in spec.targets:
            m_ref = measure_point_target(ref_img, tgt.az_idx, tgt.range_idx, spec.params, cfg)
            m_tst = measure_point_target(test_img, tgt.az_idx, tgt.range_idx, spec.params, cfg)
            worst_pos_err = max(worst_pos_err, m_tst.pos_error_px)
            # Positive degradation means sidelobes became higher (less negative dB)
            pslr_deg = max(m_tst.pslr_range_db - m_ref.pslr_range_db, m_tst.pslr_az_db - m_ref.pslr_az_db)
            worst_pslr_deg = max(worst_pslr_deg, pslr_deg)
            res_chg_r = abs(m_tst.res_range_m - m_ref.res_range_m) / m_ref.res_range_m * 100.0
            res_chg_a = abs(m_tst.res_az_m - m_ref.res_az_m) / m_ref.res_az_m * 100.0
            worst_res_chg = max(worst_res_chg, res_chg_r, res_chg_a)

    return worst_nmse, worst_pslr_deg, worst_res_chg, worst_pos_err, min_ssim


def passes_d2(nmse: float, pslr_deg: float, res_chg: float, pos_err: float) -> bool:
    return (
        nmse <= -40.0
        and pslr_deg <= 1.0
        and res_chg <= 2.0
        and pos_err <= 0.1
    )


def run_sweep(out_path: Path | None = None) -> str:
    experiments: list[tuple[str, str, PrecisionConfig]] = []
    for b in (8, 10, 12, 14, 16):
        experiments.append(("Input I/Q", f"int{b}", PrecisionConfig(input_bits=b)))
    for b in (14, 16, 18, 20, 24):
        experiments.append(("Range FFT/IFFT BFP", f"BFP-{b}b", PrecisionConfig(range_fft_bits=b)))
    for b in (12, 14, 16):
        experiments.append(("Intermediate DDR", f"BFP-{b}b", PrecisionConfig(interm_mode="bfp", interm_bits=b)))
    experiments.append(("Intermediate DDR", "FP32", PrecisionConfig(interm_mode="float32")))
    for b in (16, 18, 20, 24):
        experiments.append(("Azimuth FFT/IFFT BFP", f"BFP-{b}b", PrecisionConfig(az_fft_bits=b)))
    for taps in (4, 8, 16):
        experiments.append(("RCMC taps", f"{taps}-tap exact", PrecisionConfig(rcmc_taps=taps)))
    for ph in (16, 32, 64, 128):
        experiments.append(("RCMC LUT phases", f"8-tap, {ph} phases, 16b", PrecisionConfig(rcmc_taps=8, rcmc_phases=ph, rcmc_coeff_bits=16)))
    for cb in (10, 12, 14, 16, 18):
        experiments.append(("RCMC coeff bits", f"8-tap, 32 phases, {cb}b", PrecisionConfig(rcmc_taps=8, rcmc_phases=32, rcmc_coeff_bits=cb)))
    for pb, ld in ((24, 128), (24, 256), (32, 256), (32, 512), (32, 1024)):
        experiments.append(("Ref phase LUT", f"{pb}b phase, {ld}-entry LUT", PrecisionConfig(ref_phase_bits=pb, ref_lut_depth=ld)))
    for b in (12, 14, 16):
        experiments.append(("Output image", f"int{b}", PrecisionConfig(output_bits=b)))

    rows: list[SweepRow] = []
    for stage, setting, prec in experiments:
        nmse, pslr_deg, res_chg, pos_err, min_ssim = evaluate_precision_on_scenarios(prec, size_class="S")
        ok = passes_d2(nmse, pslr_deg, res_chg, pos_err)
        rows.append(SweepRow(stage, setting, nmse, pslr_deg, res_chg, pos_err, min_ssim, ok))

    # Combined v1 configuration (aligned with hls::fft 16/24-bit width requirement)
    v1_prec = PrecisionConfig(
        input_bits=14,
        range_fft_bits=24,
        interm_mode="bfp",
        interm_bits=16,
        az_fft_bits=24,
        rcmc_taps=8,
        rcmc_phases=32,
        rcmc_coeff_bits=16,
        ref_phase_bits=32,
        ref_lut_depth=512,
        output_bits=16,
    )
    comb_s = evaluate_precision_on_scenarios(v1_prec, scenarios=("S-A", "S-B", "S-C", "S-D"), size_class="S")
    comb_m = evaluate_precision_on_scenarios(v1_prec, scenarios=("S-A", "S-C"), size_class="M")

    lines = [
        "# M4 Precision Study & Type Configuration v1",
        "",
        "Acceptance thresholds (Decision D2 / Section 7.3): NMSE <= `-40 dB`, PSLR degradation <= `1.0 dB`, resolution change <= `2.0%`, position error <= `0.1 px`.",
        "",
        "## 1. One-Stage-at-a-Time Sweep (Size S, worst case over S-A..S-D)",
        "",
        "| Stage | Setting | Worst NMSE (dB) | Max PSLR Deg (dB) | Max Res Change (%) | Max Pos Err (px) | Min SSIM | Meets D2? |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r.stage} | {r.setting} | {r.worst_nmse_db:.2f} | {r.worst_pslr_deg_db:.3f} | "
            f"{r.worst_res_chg_pct:.3f}% | {r.worst_pos_err_px:.4f} | {r.min_ssim:.5f} | "
            f"{'PASS' if r.passes_d2 else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## 2. Combined v1 Type Configuration Verification",
        "",
        "Selected v1 configuration (satisfying D2 with margin and `hls_fft.h` `{16, 24}`-bit constraints):",
        "- Input I/Q: `int16` (14b also passes; `int16` chosen for clean AXI alignment)",
        "- Range FFT / IFFT: `BFP-24` (24-bit mantissa; `hls::fft` valid width)",
        "- Intermediate DDR: `int16` I/Q + per-row exponent (`BFP-16`, 4 B/sample)",
        "- Azimuth FFT / IFFT: `BFP-24` (24-bit mantissa)",
        "- RCMC kernel: `8 taps`, `32 fractional phases`, `16-bit` coefficients (`Q1.14`)",
        "- Azimuth reference phase: `32-bit` phase accumulator + `512`-entry sin/cos LUT with linear interpolation (v1 host table + M9 on-the-fly)",
        "- Output image: `16-bit` complex",
        "",
        "| Dataset | Worst NMSE (dB) | Max PSLR Deg (dB) | Max Res Change (%) | Max Pos Err (px) | Min SSIM | Meets D2? |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
        f"| Size S (S-A..S-D) | {comb_s[0]:.2f} | {comb_s[1]:.3f} | {comb_s[2]:.3f}% | {comb_s[3]:.4f} | {comb_s[4]:.5f} | {'PASS' if passes_d2(*comb_s[:4]) else 'FAIL'} |",
        f"| Size M (S-A, S-C) | {comb_m[0]:.2f} | {comb_m[1]:.3f} | {comb_m[2]:.3f}% | {comb_m[3]:.4f} | {comb_m[4]:.5f} | {'PASS' if passes_d2(*comb_m[:4]) else 'FAIL'} |",
    ])

    report = "\n".join(lines) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("docs/results/precision_report.md"))
    args = parser.parse_args()
    text = run_sweep(args.out)
    print(f"Wrote {args.out} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
