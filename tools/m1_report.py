"""Generate M1 Golden Model verification summary table (S-A..S-D)."""

from __future__ import annotations

import argparse
from pathlib import Path

from golden.rda import RDAConfig, theoretical_irf_metrics
from golden.scenarios import build_scenario, evaluate_scenario


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/results/m1_golden_report.md")
    args = parser.parse_args()

    cfg = RDAConfig()
    _, theory_pslr = theoretical_irf_metrics(cfg.range_window, cfg.taylor_nbar, cfg.taylor_sll_db)

    lines = [
        "# M1 Golden Model Metrics Report",
        "",
        f"Window: Taylor (`nbar={cfg.taylor_nbar}`, `sll=-{cfg.taylor_sll_db:.0f} dB`), theoretical PSLR = `{theory_pslr:.2f} dB`.",
        "",
        "| Size | Scenario | Target # | Pos Error (px) | Range Res (m / err%) | Az Res (m / err%) | Range PSLR (dB) | Az PSLR (dB) | Range ISLR (dB) | Az ISLR (dB) |",
        "| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]

    for sz in ("S", "M"):
        scenarios = ("S-A", "S-B", "S-C", "S-D") if sz == "S" else ("S-A", "S-C")
        for sid in scenarios:
            spec = build_scenario(sid, size_class=sz)
            metrics = evaluate_scenario(spec, cfg=cfg)
            for idx, m in enumerate(metrics):
                lines.append(
                    f"| {sz} ({spec.params.n_range}x{spec.params.n_az}) | {sid} | {idx} | "
                    f"{m.pos_error_px:.4f} | "
                    f"{m.res_range_m:.3f} ({m.res_range_rel_err*100:.2f}%) | "
                    f"{m.res_az_m:.3f} ({m.res_az_rel_err*100:.2f}%) | "
                    f"{m.pslr_range_db:.2f} | {m.pslr_az_db:.2f} | "
                    f"{m.islr_range_db:.2f} | {m.islr_az_db:.2f} |"
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
