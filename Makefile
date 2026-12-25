PYTHON ?= .venv/Scripts/python.exe
VITIS_RUN ?= C:/AMDDesignTools/2026.2/Vitis/bin/vitis-run.bat

.PHONY: all test trivial traffic precision verify clean

all: verify

test:
	$(PYTHON) -m pytest golden/tests -v

trivial:
	$(VITIS_RUN) --mode hls --tcl hls/scripts/run_trivial.tcl

traffic:
	$(PYTHON) tools/traffic.py --out docs/results/traffic_report.md

precision:
	$(PYTHON) tools/precision_sweep.py --out docs/results/precision_report.md

verify:
	$(PYTHON) tools/verify.py

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('hls/work'), pathlib.Path('.pytest_cache')]]"
