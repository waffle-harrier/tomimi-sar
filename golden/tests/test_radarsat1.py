"""Verification test running the generalized run_rda() + blind ambiguity estimator on RADARSAT-1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from golden.rda import RDAConfig
from golden.rda.metrics import _measure_1d_irf
from golden.rda.radarsat1 import focus_radarsat1_via_general_rda, load_radarsat1_cddata

CDDATA_PATH = Path("data/radarsat1/CDdata1.mat")


@pytest.mark.skipif(not CDDATA_PATH.exists(), reason="RADARSAT-1 CDdata1.mat not present")
def test_general_rda_focuses_radarsat1_blindly():
    blk = load_radarsat1_cddata(CDDATA_PATH)
    res, diag = focus_radarsat1_via_general_rda(blk, cfg=RDAConfig(enable_src=True))

    # Blind ambiguity estimator must recover the -6 PRF wrap (~ -7118 Hz) automatically
    assert int(diag["m_amb"]) == -6
    assert -7300.0 < diag["fdc_total_hz"] < -6900.0

    img = res.stage5_image
    mag = np.abs(img[:1536, :1400])
    pk = tuple(int(x) for x in np.unravel_index(int(np.argmax(mag)), mag.shape))
    peak_med = float(mag[pk] / np.median(mag))
    contrast = float(np.std(mag) / np.mean(mag))

    _, rng_res, _, _ = _measure_1d_irf(img[pk[0], max(0, pk[1] - 16) : pk[1] + 16], blk.params.dr)
    _, az_res, _, _ = _measure_1d_irf(
        img[max(0, pk[0] - 16) : pk[0] + 16, pk[1]],
        blk.params.dx,
        carrier_cycles_per_sample=diag["fdc_total_hz"] / blk.params.prf,
    )

    assert peak_med > 500.0
    assert contrast > 1.35
    assert rng_res < 7.5
    assert az_res < 10.5
