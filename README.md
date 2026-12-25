# TOMIMI — Range-Doppler SAR Focusing Engine (Vitis HLS / UltraScale+)

**TOMIMI** is a block-based, memory-aware Range-Doppler Algorithm (RDA) SAR focusing pipeline in Vitis HLS, validated against a deterministic `float64` Python golden model on simulated stripmap scenarios (`S-A`..`S-D`), RADARSAT-1 Vancouver stripmap data (`CDdata1.mat`), and Sentinel-1 Level-0 stripmap loaders.

> **Disclaimer:** No FPGA board is available. All hardware latency, resource, and DDR throughput figures are **estimated** (Vitis HLS `csynth`, `xsim` C/RTL co-simulation, or analytical traffic modeling) and are never reported as measured hardware performance.

## Tool Versions (Verified Local Environment)

- **Vitis / Vivado**: `vitis-run v2026.2 (64-bit)` / `Vivado v2026.2 (64-bit)`, SW Build `6713330` (`C:\AMDDesignTools\2026.2`)
- **Target Part**: `xcku5p-ffvb676-2-e` primary, `xcku3p-ffva676-2-e` secondary (see [`DECISIONS.md`](DECISIONS.md) D5 for deviation from spec's `xczu7ev-ffvc1156-2-e`)
- **Python**: `3.12.10` in `.venv` (`numpy==2.5.5`, `scipy==1.18.1`, `pytest==9.2.0`, `sentinel1decoder==2.1.0`, `pandas==3.1.2`)
- **Build / Make**: `C:\AMDDesignTools\2026.2\Vitis\gnuwin\bin\make.exe`

## Repository Layout

```text
rda-engine/
  README.md  DECISIONS.md  requirements.txt  Makefile
  data/      fetch_sentinel1.py & dataset instructions (raw data gitignored)
  docs/      device_budget.md, results/ (reports + images/), paper/ (IEEE LaTeX)
  golden/    Python golden RDA/CSA package, quantizer, metrics, tests/
  hls/       kernels/ (K0..K3), tb/, scripts/, reports/
  tools/     traffic.py, precision_sweep.py, gen_vectors.py, benchmark.py,
             render_images.py, radarsat1_stress_test.py, verify.py
  vectors/   generated test vectors for HLS testbenches (gitignored)
```

## Quick Start

```powershell
# 1. Create virtualenv and install pinned Python dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run Python golden model, CSA, Sentinel-1, and RADARSAT-1 tests
.\.venv\Scripts\python.exe -m pytest golden/tests -v

# 3. Generate Size S / Size M HLS test vectors (plus M_RAD1 if CDdata1.mat is present)
.\.venv\Scripts\python.exe -m tools.gen_vectors --size all

# 4. Run full verification & refresh reports
.\.venv\Scripts\python.exe -m tools.verify

# 5. Render SAR PNG stage comparisons (docs/results/images/)
.\.venv\Scripts\python.exe -m tools.render_images
```

## IEEE Paper (`docs/paper/main.tex`)

Self-contained `IEEEtran` two-column source with TikZ architectures and PGFPlots figures is in [`docs/paper/main.tex`](docs/paper/main.tex) (compile via Overleaf or `pdflatex main.tex` twice from `docs/paper/`).
