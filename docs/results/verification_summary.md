# Verification Summary (`make verify`)

- **Vitis HLS / Vivado**: `2026.2` (`SW Build 6713330`), Part: `xcku5p-ffvb676-2-e`, Clock target: `300 MHz` (`3.333 ns`), Fallback: `200 MHz` (`5.000 ns`)
- **Disclaimer**: All hardware figures are Vitis HLS `csynth` / `xsim` C/RTL `cosim` **estimates**; no FPGA board measurements exist.

## 1. Python Golden Model & Precision

- `pytest golden/tests`: **PASS**
- [M1 Golden Metrics Report](m1_golden_report.md)
- [M3 Traffic Report](traffic_report.md)
- [M4 Precision Report](precision_report.md)

## 2. HLS Kernel Synthesis & Co-Simulation Summary

| Kernel | Size | Est Clock / Fmax | Latency | LUT | FF | DSP | BRAM_18K | URAM | Cosim Status (Cycles) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| K0 (`k0_baq_decode`, stretch) | S (4 blocks) | 2.433 ns (411.0 MHz) | 1.410 us..0.110 ms (423..33063 cyc) | 3113/216960 | 2871/433920 | 2/1824 | 5/960 | 0/64 | Pass (829) |
| K1 (`k1_range_compress`) | S (256x256) | 2.633 ns (379.8 MHz) | 1.273 ms..1.273 ms (382004..382004 cyc) | 24436/216960 | 27689/433920 | 68/1824 | 33/960 | 4/64 | Pass (549934) |
| K1 (`k1_range_compress`) | M (2048x4096) | 2.633 ns (379.8 MHz) | 0.149 sec..0.149 sec (44759572..44759572 cyc) | 32056/216960 | 36637/433920 | 104/1824 | 63/960 | 32/64 | NOT_RUN |
| K2 (`k2_azimuth_focus`) | S (256x256) | 3.239 ns (308.7 MHz) | 1.849 ms..3.014 ms (554681..904148 cyc) | 56570/216960 | 51953/433920 | 113/1824 | 66/960 | 11/64 | Pass (1031398) |
| K2 (`k2_azimuth_focus`) | M (2048x4096) | 3.239 ns (308.7 MHz) | 0.192 sec..0.308 sec (57619545..92294852 cyc) | 66968/216960 | 63995/433920 | 149/1824 | 144/960 | 56/64 | NOT_RUN |
| K3 (`k3_param_loader`) | S (256 bins) | 2.433 ns (411.0 MHz) | 2.600 us..2.600 us (780..780 cyc) | 1478/216960 | 1238/433920 | 0/1824 | 2/960 | 0/64 | Pass (1038) |
