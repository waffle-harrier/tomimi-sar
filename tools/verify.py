"""Single-command verification ladder runner (make verify, Section 9)."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


def parse_csynth_report(path: Path) -> dict[str, str]:
    """Extract estimated clock, latency, and resource usage from Vitis HLS csynth report."""
    if not path.exists():
        return {"status": "MISSING"}
    text = path.read_text(encoding="utf-8", errors="replace")

    clk = re.search(r"\|\s*ap_clk\s*\|\s*([0-9.]+\s*ns)\s*\|\s*([0-9.]+\s*ns)\s*\|", text)
    lat = re.search(
        r"\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|\s*([0-9.]+\s*\w+)\s*\|\s*([0-9.]+\s*\w+)\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|\s*[^|]+\s*\|",
        text,
    )
    tot = re.search(
        r"\|\s*Total\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|",
        text,
    )
    avail = re.search(
        r"\|\s*Available\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|",
        text,
    )

    info: dict[str, str] = {"status": "OK"}
    if clk:
        est_ns = float(clk.group(2).split()[0])
        info["est_clk"] = clk.group(2).strip()
        info["est_fmax_mhz"] = f"{1000.0 / est_ns:.1f}"
    if lat:
        info["lat_cycles"] = f"{lat.group(1)}..{lat.group(2)}"
        info["lat_time"] = f"{lat.group(3)}..{lat.group(4)}"
    if tot and avail:
        info["bram18k"] = f"{tot.group(1)}/{avail.group(1)}"
        info["dsp"] = f"{tot.group(2)}/{avail.group(2)}"
        info["ff"] = f"{tot.group(3)}/{avail.group(3)}"
        info["lut"] = f"{tot.group(4)}/{avail.group(4)}"
        info["uram"] = f"{tot.group(5)}/{avail.group(5)}"
    return info


def parse_cosim_report(path: Path) -> dict[str, str]:
    """Extract RTL cosim pass status and measured RTL cycle count."""
    if not path.exists():
        return {"status": "NOT_RUN"}
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\|\s*Verilog\s*\|\s*(\w+)\s*\|\s*([0-9]+)\s*\|", text)
    if not m:
        return {"status": "UNKNOWN"}
    return {"status": m.group(1), "cycles": m.group(2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-hls", action="store_true", help="Re-run Vitis HLS flows (slow for cosim).")
    parser.add_argument("--out", type=Path, default=Path("docs/results/verification_summary.md"))
    args = parser.parse_args()

    py = sys.executable

    print("[1/4] Running Python golden model & loader tests...")
    r_pytest = subprocess.run([py, "-m", "pytest", "golden/tests", "-q"], check=False)
    pytest_ok = r_pytest.returncode == 0

    print("[2/4] Updating traffic and precision reports...")
    subprocess.run([py, "-m", "tools.traffic", "--out", "docs/results/traffic_report.md"], check=True)
    subprocess.run([py, "-m", "tools.m1_report", "--out", "docs/results/m1_golden_report.md"], check=True)

    if args.run_hls:
        print("[3/4] Running HLS flows (this may take several minutes)...")
        vitis = r"C:\AMDDesignTools\2026.2\Vitis\bin\vitis-run.bat"
        for script, sz, cosim in [
            ("hls/scripts/run_k1.tcl", "S", "1"),
            ("hls/scripts/run_k1.tcl", "M", "0"),
            ("hls/scripts/run_k2.tcl", "S", "1"),
            ("hls/scripts/run_k2.tcl", "M", "0"),
        ]:
            cmd = f'set RDA_SIZE={sz}&& set RDA_COSIM={cosim}&& "{vitis}" --mode hls --tcl {script}'
            subprocess.run(["cmd", "/c", cmd], check=True)
    else:
        print("[3/4] Parsing existing HLS synthesis & cosim reports...")

    print("[4/4] Writing verification summary table...")
    reports = [
        ("K0 (`k0_baq_decode`, stretch)", "S (4 blocks)", Path("hls/reports/k0_S_csynth.rpt"), Path("hls/reports/k0_S_cosim.rpt")),
        ("K1 (`k1_range_compress`)", "S (256x256)", Path("hls/reports/k1_S_csynth.rpt"), Path("hls/reports/k1_S_cosim.rpt")),
        ("K1 (`k1_range_compress`)", "M (2048x4096)", Path("hls/reports/k1_M_csynth.rpt"), Path("hls/reports/k1_M_cosim.rpt")),
        ("K2 (`k2_azimuth_focus`)", "S (256x256)", Path("hls/reports/k2_S_csynth.rpt"), Path("hls/reports/k2_S_cosim.rpt")),
        ("K2 (`k2_azimuth_focus`)", "M (2048x4096)", Path("hls/reports/k2_M_csynth.rpt"), Path("hls/reports/k2_M_cosim.rpt")),
        ("K3 (`k3_param_loader`)", "S (256 bins)", Path("hls/reports/k3_S_csynth.rpt"), Path("hls/reports/k3_S_cosim.rpt")),
    ]

    lines = [
        "# Verification Summary (`make verify`)",
        "",
        "- **Vitis HLS / Vivado**: `2026.2` (`SW Build 6713330`), Part: `xcku5p-ffvb676-2-e`, Clock target: `300 MHz` (`3.333 ns`), Fallback: `200 MHz` (`5.000 ns`)",
        "- **Disclaimer**: All hardware figures are Vitis HLS `csynth` / `xsim` C/RTL `cosim` **estimates**; no FPGA board measurements exist.",
        "",
        "## 1. Python Golden Model & Precision",
        "",
        f"- `pytest golden/tests`: **{'PASS' if pytest_ok else 'FAIL'}**",
        "- [M1 Golden Metrics Report](m1_golden_report.md)",
        "- [M3 Traffic Report](traffic_report.md)",
        "- [M4 Precision Report](precision_report.md)",
        "",
        "## 2. HLS Kernel Synthesis & Co-Simulation Summary",
        "",
        "| Kernel | Size | Est Clock / Fmax | Latency | LUT | FF | DSP | BRAM_18K | URAM | Cosim Status (Cycles) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for name, sz, syn_p, cos_p in reports:
        s = parse_csynth_report(syn_p)
        c = parse_cosim_report(cos_p)
        if s.get("status") != "OK":
            lines.append(f"| {name} | {sz} | - | - | - | - | - | - | - | {c.get('status')} |")
            continue
        cos_str = f"{c['status']} ({c['cycles']})" if "cycles" in c else c["status"]
        lines.append(
            f"| {name} | {sz} | {s.get('est_clk', '-')} ({s.get('est_fmax_mhz', '-')} MHz) | "
            f"{s.get('lat_time', '-')} ({s.get('lat_cycles', '-')} cyc) | "
            f"{s.get('lut', '-')} | {s.get('ff', '-')} | {s.get('dsp', '-')} | "
            f"{s.get('bram18k', '-')} | {s.get('uram', '-')} | {cos_str} |"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    if not pytest_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
