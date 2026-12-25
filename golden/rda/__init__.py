"""Golden float64 Range-Doppler Algorithm (RDA) package."""

from .config import (
    C_LIGHT,
    RDAConfig,
    RadarParams,
    preset_default_4k,
    preset_size_l,
    preset_size_m,
    preset_size_s,
)
from .estimation import (
    compute_ka_ephemeris,
    estimate_doppler_centroid_accc,
    estimate_doppler_centroid_energy_balance,
    generate_host_tables,
)
from .metrics import PointTargetMetrics, compute_nmse_db, compute_ssim, measure_point_target
from .processor import (
    RDAResult,
    azimuth_compress,
    azimuth_fft,
    azimuth_ifft,
    build_az_matched_filter,
    build_range_matched_filter,
    build_sinc_lut,
    doppler_axis_hz,
    range_compress,
    rcmc,
    run_rda,
    stage_dict,
)
from .quantizer import PrecisionConfig, quantize_complex_bfp, quantize_complex_fixed, run_rda_quantized
from .simulator import PointTarget, build_chirp_replica, simulate_raw
from .vectors import export_test_vectors, read_complex_f32_bin, write_complex_f32_bin, write_complex_i16_bin
from .windows import make_window, theoretical_irf_metrics

__all__ = [
    "C_LIGHT",
    "PointTarget",
    "PointTargetMetrics",
    "PrecisionConfig",
    "RDAConfig",
    "RDAResult",
    "RadarParams",
    "azimuth_compress",
    "azimuth_fft",
    "azimuth_ifft",
    "build_az_matched_filter",
    "build_chirp_replica",
    "build_range_matched_filter",
    "build_sinc_lut",
    "compute_ka_ephemeris",
    "compute_nmse_db",
    "compute_ssim",
    "doppler_axis_hz",
    "estimate_doppler_centroid_accc",
    "estimate_doppler_centroid_energy_balance",
    "export_test_vectors",
    "generate_host_tables",
    "make_window",
    "measure_point_target",
    "preset_default_4k",
    "preset_size_l",
    "preset_size_m",
    "preset_size_s",
    "quantize_complex_bfp",
    "quantize_complex_fixed",
    "range_compress",
    "rcmc",
    "read_complex_f32_bin",
    "run_rda",
    "run_rda_quantized",
    "simulate_raw",
    "stage_dict",
    "theoretical_irf_metrics",
    "write_complex_f32_bin",
    "write_complex_i16_bin",
]
