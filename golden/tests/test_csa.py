"""Tests for Chirp Scaling Algorithm (CSA) stretch variant (M9)."""

from __future__ import annotations

from golden.rda import RDAConfig, compute_ssim, measure_point_target, run_rda, simulate_raw
from golden.rda.csa import run_csa
from golden.scenarios import build_scenario


def test_csa_focuses_point_targets_sa_and_sc():
    cfg = RDAConfig()
    for sid in ("S-A", "S-C"):
        spec = build_scenario(sid, size_class="S")
        raw = simulate_raw(spec.params, spec.targets, snr_db=spec.snr_db, seed=spec.seed)
        img_csa = run_csa(raw, spec.params, cfg=cfg)
        img_rda = run_rda(raw, spec.params, cfg=cfg).stage5_image

        for t in spec.targets:
            m = measure_point_target(img_csa, t.az_idx, t.range_idx, spec.params, cfg)
            assert m.pos_error_px < 0.1
            assert m.res_range_rel_err < 0.05
            assert m.res_az_rel_err < 0.05
            assert m.pslr_range_db <= -28.0
            assert m.pslr_az_db <= -28.0

        # Compare normalized structural similarity (CSA and RDA use different range-filter gain constants)
        csa_norm = img_csa / max(abs(img_csa).max(), 1e-12)
        rda_norm = img_rda / max(abs(img_rda).max(), 1e-12)
        assert compute_ssim(csa_norm, rda_norm) > 0.99
