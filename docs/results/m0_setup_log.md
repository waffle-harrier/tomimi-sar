# M0 Reproducible Setup Log

- **Date**: 2026-12-23
- **Vitis / Vivado**: `vitis-run v2026.2 (64-bit)` / `Vivado v2026.2 (64-bit)`, SW Build `6713330`
- **Target Part**: `xcku5p-ffvb676-2-e` (primary), `xcku3p-ffva676-2-e` (secondary); see [DECISIONS.md](../../DECISIONS.md) D5
- **Clock Target**: 300 MHz (`3.333 ns`), fallback 200 MHz (`5.000 ns`)
- **Python Environment**: `.venv` (`CPython 3.12.10`), packages pinned in [requirements.txt](../../requirements.txt):
  - `numpy==2.5.5`, `scipy==1.18.1`, `pytest==9.2.0`, `sentinel1decoder==2.1.0`, `pandas==3.1.2`
- **Trivial Kernel C Simulation (`make trivial`)**:
  - Top: `trivial_check` (`hls/kernels/trivial_check.cpp`)
  - Testbench: `hls/tb/tb_trivial_check.cpp`
  - Result: **PASS** (`trivial_check(12, 30) = 42`, 0 errors, elapsed 6 s)
- **GPU Observed**: NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB)
