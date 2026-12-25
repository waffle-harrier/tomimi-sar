"""Unit and acceptance tests for the float64 Python RDA golden model (M1)."""

from __future__ import annotations

import numpy as np
import pytest

from golden.rda import (
    PointTarget,
    PrecisionConfig,
    RDAConfig,
    compute_ka_ephemeris,
    compute_nmse_db,
    compute_ssim,
    doppler_axis_hz,
    estimate_doppler_centroid_accc,
    estimate_doppler_centroid_energy_balance,
    export_test_vectors,
    preset_default_4k,
    preset_size_m,
    preset_size_s,
    quantize_complex_bfp,
    quantize_complex_fixed,
    range_compress,
    read_complex_f32_bin,
    run_rda,
    run_rda_quantized,
    simulate_raw,
    theoretical_irf_metrics,
)
from golden.scenarios import build_scenario, evaluate_scenario


def test_section41_derived_quantities():
    p0 = preset_default_4k(f_dc=0.0)
    assert np.isclose(p0.wavelength, 0.0554658, atol=1e-4)
    assert np.isclose(p0.kr, 1.5e12, rtol=1e-9)
    assert np.isclose(p0.dr, 2.0819, atol=1e-3)
    assert np.isclose(p0.dx, 4.1176, atol=1e-3)
    assert p0.doppler_bw < p0.prf
    assert 1160.0 < p0.doppler_bw < 1175.0
    assert 0.55 < p0.ta < 0.57
    assert p0.n_ap == 955
    assert 2070.0 < p0.ka_center < 2090.0
    # RCM at f_dc=0 (~2.3 m, ~1.1 range sample)
    rcm0 = p0.max_rcm_samples() * p0.dr
    assert 2.1 < rcm0 < 2.5

    p400 = preset_default_4k(f_dc=400.0)
    rcm400 = p400.max_rcm_samples() * p400.dr
    assert 5.8 < rcm400 < 6.8


def test_doppler_axis_unwrapping():
    f0 = doppler_axis_hz(256, 1700.0, 400.0)
    assert np.all(f0 >= 400.0 - 850.0 - 1e-9)
    assert np.all(f0 < 400.0 + 850.0 + 1e-9)
    # Every frequency should equal base + k*PRF
    f_base = np.fft.fftfreq(256, d=1.0 / 1700.0)
    diffs = np.round((f0 - f_base) / 1700.0) * 1700.0
    assert np.allclose(f0 - f_base, diffs, atol=1e-9)


def test_host_parameter_estimation():
    p = preset_size_s(f_dc=400.0)
    tgts = [PointTarget(128.0, 128.0, 1.0)]
    raw = simulate_raw(p, tgts)
    cfg = RDAConfig()
    rc = range_compress(raw, p, cfg)

    fdc_accc = estimate_doppler_centroid_accc(rc, p.prf)
    # Check at target range bin 128
    assert abs(fdc_accc[128] - 400.0) < 15.0

    az_spec = np.fft.fft(rc, axis=0)
    fdc_eb = estimate_doppler_centroid_energy_balance(az_spec, p.prf)
    assert abs(fdc_eb[128] - 400.0) < 25.0

    ka_tab = compute_ka_ephemeris(p.r0_axis(), p.vr, p.wavelength)
    assert np.isclose(ka_tab[p.n_range // 2], p.ka_center, rtol=1e-12)


def test_bit_for_bit_reproducibility():
    spec = build_scenario("S-D", size_class="S")
    cfg = RDAConfig()
    raw1 = simulate_raw(spec.params, spec.targets, snr_db=spec.snr_db, seed=spec.seed)
    raw2 = simulate_raw(spec.params, spec.targets, snr_db=spec.snr_db, seed=spec.seed)
    assert np.array_equal(raw1, raw2)
    res1 = run_rda(raw1, spec.params, cfg=cfg)
    res2 = run_rda(raw2, spec.params, cfg=cfg)
    assert np.array_equal(res1.stage5_image, res2.stage5_image)


@pytest.mark.parametrize("scenario_id", ["S-A", "S-B", "S-C", "S-D"])
def test_scenarios_acceptance_size_s(scenario_id: str):
    """Run S-A..S-D at size S and verify resolution, position, and finite-TBP sidelobe suppression."""
    spec = build_scenario(scenario_id, size_class="S")
    cfg = RDAConfig()
    metrics_list = evaluate_scenario(spec, cfg=cfg)

    for m in metrics_list:
        assert m.pos_error_px < 0.1, f"{scenario_id}: pos_error={m.pos_error_px:.4f} px"
        assert m.res_range_rel_err < 0.05, (
            f"{scenario_id}: rng res err={m.res_range_rel_err*100:.2f}% "
            f"(meas={m.res_range_m:.3f}, theory={m.res_range_theory_m:.3f})"
        )
        assert m.res_az_rel_err < 0.05, (
            f"{scenario_id}: az res err={m.res_az_rel_err*100:.2f}% "
            f"(meas={m.res_az_m:.3f}, theory={m.res_az_theory_m:.3f})"
        )
        # Size S has finite TBP (60 range, 43 az) limiting achievable Taylor PSLR to ~-30 dB
        assert m.pslr_range_db <= -28.0, f"{scenario_id}: range PSLR={m.pslr_range_db:.2f} dB"
        assert m.pslr_az_db <= -28.0, f"{scenario_id}: az PSLR={m.pslr_az_db:.2f} dB"


def test_scenario_sa_size_m_and_default_4k_derived():
    """Verify Size M (2048x4096) S-A and S-C focusing acceptance against Taylor -35 dB theory."""
    for sid in ("S-A", "S-C"):
        spec = build_scenario(sid, size_class="M")
        cfg = RDAConfig()
        _, theory_pslr = theoretical_irf_metrics(cfg.range_window, cfg.taylor_nbar, cfg.taylor_sll_db)
        metrics_list = evaluate_scenario(spec, cfg=cfg)
        for m in metrics_list:
            assert m.pos_error_px < 0.1
            assert m.res_range_rel_err < 0.05
            assert m.res_az_rel_err < 0.05
            tol_az = 1.5 if sid == "S-A" else 2.0
            assert m.pslr_range_db <= theory_pslr + 1.6
            assert m.pslr_az_db <= theory_pslr + tol_az


def test_rcmc_variants_and_src_flag():
    spec = build_scenario("S-C", size_class="S")
    raw = simulate_raw(spec.params, spec.targets)
    res_sinc8 = run_rda(raw, spec.params, RDAConfig(rcmc_kernel="sinc8"))
    res_sinc4 = run_rda(raw, spec.params, RDAConfig(rcmc_kernel="sinc4"))
    res_lin = run_rda(raw, spec.params, RDAConfig(rcmc_kernel="linear"))
    res_nn = run_rda(raw, spec.params, RDAConfig(rcmc_kernel="nearest"))
    res_src = run_rda(raw, spec.params, RDAConfig(rcmc_kernel="sinc8", enable_src=True))

    # Nearest neighbor has noticeably worse NMSE against sinc8 than sinc4
    nmse_s4 = compute_nmse_db(res_sinc4.stage5_image, res_sinc8.stage5_image)
    nmse_lin = compute_nmse_db(res_lin.stage5_image, res_sinc8.stage5_image)
    nmse_nn = compute_nmse_db(res_nn.stage5_image, res_sinc8.stage5_image)
    assert nmse_s4 < nmse_lin < nmse_nn
    assert compute_ssim(res_src.stage5_image, res_sinc8.stage5_image) > 0.99


def test_quantizer_and_vector_roundtrip(tmp_path):
    # Saturating fixed-point check
    z = np.array([0.5 + 2.5j, -3.0 - 0.25j], dtype=np.complex128)
    zq = quantize_complex_fixed(z, total_bits=8, frac_bits=6)  # range [-2, 1.984375]
    assert np.isclose(np.real(zq[0]), 0.5)
    assert np.isclose(np.imag(zq[0]), 1.984375)
    assert np.isclose(np.real(zq[1]), -2.0)

    # BFP check
    vec = np.array([[100.0 + 0.0j, 0.5 - 0.25j]], dtype=np.complex128)
    v_bfp = quantize_complex_bfp(vec, mantissa_bits=16, axis=1)
    assert compute_nmse_db(v_bfp, vec) < -80.0

    # Quantized RDA check
    spec = build_scenario("S-A", size_class="S")
    cfg = RDAConfig()
    raw = simulate_raw(spec.params, spec.targets)
    ref = run_rda(raw, spec.params, cfg).stage5_image
    img_q = run_rda_quantized(
        raw,
        spec.params,
        cfg,
        PrecisionConfig(input_bits=16, range_fft_bits=24, interm_mode="bfp", interm_bits=16, az_fft_bits=24, rcmc_taps=8, rcmc_phases=32, rcmc_coeff_bits=16),
    )
    assert compute_nmse_db(img_q, ref) < -40.0

    # Vector export roundtrip
    res = run_rda(raw, spec.params, cfg)
    out = export_test_vectors(tmp_path, raw, res, spec.params, cfg)
    loaded_s5 = read_complex_f32_bin(out / "stage5_image_f32.bin", raw.shape)
    assert compute_nmse_db(loaded_s5, res.stage5_image) < -100.0
