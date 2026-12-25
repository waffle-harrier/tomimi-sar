"""Standard SAR test scenarios S-A through S-E and M1 acceptance runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .rda import (
    PointTarget,
    PointTargetMetrics,
    RDAConfig,
    RadarParams,
    measure_point_target,
    preset_default_4k,
    preset_size_m,
    preset_size_s,
    run_rda,
    simulate_raw,
)


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    params: RadarParams
    targets: List[PointTarget]
    snr_db: float | None = None
    seed: int = 42


def build_scenario(
    scenario_id: str,
    size_class: str = "M",
) -> ScenarioSpec:
    """Build scenario S-A..S-E for size class 'S' (256x256), 'M' (2048x4096), or 'D4K' (4096x4096)."""
    sid = scenario_id.upper()
    f_dc = 400.0 if sid == "S-C" else 0.0

    if size_class == "S":
        params = preset_size_s(f_dc=f_dc)
    elif size_class == "M":
        params = preset_size_m(f_dc=f_dc)
    elif size_class == "D4K":
        params = preset_default_4k(f_dc=f_dc)
    else:
        raise ValueError(f"Unknown size_class: {size_class}")

    n_az, n_r = params.n_az, params.n_range
    az_c = n_az // 2
    r_c = n_r // 2

    # Valid interior margins so full synthetic aperture & range chirp illuminate edge targets
    az_margin = max(params.n_ap // 2 + 24, n_az // 8)
    r_margin = max(params.n_chirp // 2 + 24, n_r // 8)

    az_lo = az_margin
    az_hi = n_az - az_margin
    r_lo = r_margin
    r_hi = n_r - r_margin

    if sid == "S-A":
        targets = [PointTarget(az_idx=float(az_c), range_idx=float(r_c), amplitude=1.0)]
        return ScenarioSpec("S-A", params, targets)

    if sid in ("S-B", "S-C"):
        targets = [
            PointTarget(float(az_c), float(r_c), 1.0),
            PointTarget(float(az_lo), float(r_lo), 0.9),
            PointTarget(float(az_lo), float(r_hi), 0.85),
            PointTarget(float(az_hi), float(r_lo), 0.95),
            PointTarget(float(az_hi), float(r_hi), 0.8),
        ]
        return ScenarioSpec(sid, params, targets)

    if sid == "S-D":
        targets = [
            PointTarget(float(az_c), float(r_c), 1.0),
            PointTarget(float(az_c - 20), float(r_c + 18), 0.85),
            PointTarget(float(az_c + 24), float(r_c - 22), 0.75),
            PointTarget(float(az_c + 16), float(r_c + 26), 0.9),
        ]
        return ScenarioSpec("S-D", params, targets, snr_db=20.0, seed=42)

    if sid == "S-E":
        # Extended ship-like scatterer cluster (~80 m x 20 m)
        targets = []
        for da in (-10, -5, 0, 5, 10):
            for dr in (-4, 0, 4):
                amp = 1.0 if (da == 0 and dr == 0) else 0.7
                targets.append(PointTarget(float(az_c + da), float(r_c + dr), amp))
        return ScenarioSpec("S-E", params, targets, snr_db=25.0, seed=99)

    raise ValueError(f"Unknown scenario_id: {scenario_id}")


def evaluate_scenario(
    spec: ScenarioSpec,
    cfg: RDAConfig | None = None,
) -> list[PointTargetMetrics]:
    """Simulate and focus a scenario, returning metrics for every target."""
    if cfg is None:
        cfg = RDAConfig()
    raw = simulate_raw(spec.params, spec.targets, snr_db=spec.snr_db, seed=spec.seed)
    res = run_rda(raw, spec.params, cfg=cfg)
    return [
        measure_point_target(res.stage5_image, t.az_idx, t.range_idx, spec.params, cfg)
        for t in spec.targets
    ]
