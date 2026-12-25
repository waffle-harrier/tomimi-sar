"""Configuration, physical constants, and scenario presets for the RDA golden model."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

C_LIGHT: float = 299_792_458.0

RCMCKernel = Literal["sinc8", "sinc4", "linear", "nearest"]
WindowKind = Literal["taylor", "hamming", "hann", "rect"]


@dataclass(frozen=True)
class RadarParams:
    """Stripmap SAR system and block geometry parameters."""

    fc: float = 5.405e9               # Carrier frequency (Hz)
    chirp_bw: float = 60.0e6          # Range chirp bandwidth (Hz)
    chirp_duration: float = 40.0e-6   # Range chirp pulse duration (s)
    fs_range: float = 72.0e6          # Complex range sampling rate (Hz)
    prf: float = 1700.0               # Pulse repetition frequency (Hz)
    vr: float = 7000.0                # Effective radar velocity (m/s)
    r0_center: float = 850_000.0      # Scene center slant range (m)
    antenna_length: float = 12.0      # Azimuth antenna length (m)
    f_dc: float = 0.0                 # Doppler centroid (Hz, may exceed +/- PRF/2)
    chirp_sign: int = 1               # +1 for up-chirp, -1 for down-chirp
    r0_near: float | None = None      # Optional explicit near-range slant range (m)
    az_proc_bw: float | None = None   # Optional azimuth processed BW (defaults to doppler_bw)
    n_range: int = 4096               # Range samples per line (power of 2)
    n_az: int = 4096                  # Azimuth lines per block (power of 2)

    @property
    def wavelength(self) -> float:
        return C_LIGHT / self.fc

    @property
    def kr(self) -> float:
        return float(self.chirp_sign) * self.chirp_bw / self.chirp_duration

    @property
    def dr(self) -> float:
        """Slant range sample spacing (m)."""
        return C_LIGHT / (2.0 * self.fs_range)

    @property
    def dx(self) -> float:
        """Azimuth sample spacing (m)."""
        return self.vr / self.prf

    @property
    def nominal_range_res(self) -> float:
        """Unweighted 3 dB range resolution (m) ~ 0.886 * c / (2 * B_r) or c / (2 * B_r)."""
        return 0.886 * C_LIGHT / (2.0 * self.chirp_bw)

    @property
    def nominal_az_res(self) -> float:
        """Unweighted 3 dB azimuth resolution (m) ~ 0.886 * L_a / 2."""
        return 0.886 * self.antenna_length / 2.0

    @property
    def doppler_bw(self) -> float:
        """3 dB / mainlobe Doppler bandwidth (Hz): 2 * Vr / L_a."""
        return 2.0 * self.vr / self.antenna_length

    @property
    def ta(self) -> float:
        """Synthetic aperture integration time (s) at scene center."""
        return self.wavelength * self.r0_center / (self.antenna_length * self.vr)

    @property
    def n_ap(self) -> int:
        """Synthetic aperture length in pulses."""
        return int(math.ceil(self.ta * self.prf))

    @property
    def n_chirp(self) -> int:
        """Range chirp duration in samples."""
        return int(round(self.chirp_duration * self.fs_range))

    @property
    def n_valid_az(self) -> int:
        """Valid focused azimuth lines per block (N_fft - N_ap)."""
        return self.n_az - self.n_ap

    @property
    def block_efficiency(self) -> float:
        return self.n_valid_az / float(self.n_az)

    @property
    def ka_center(self) -> float:
        """Azimuth FM rate magnitude (Hz/s) at scene center: 2 * Vr^2 / (lambda * R0)."""
        return 2.0 * (self.vr ** 2) / (self.wavelength * self.r0_center)

    def ka_at_range(self, r0: float) -> float:
        """Azimuth FM rate magnitude (Hz/s) at slant range r0."""
        return 2.0 * (self.vr ** 2) / (self.wavelength * r0)

    def r0_axis(self) -> list[float]:
        """Slant range (m) for each range bin."""
        if self.r0_near is not None:
            return [self.r0_near + i * self.dr for i in range(self.n_range)]
        mid = self.n_range // 2
        return [self.r0_center + (i - mid) * self.dr for i in range(self.n_range)]

    @property
    def effective_az_bw(self) -> float:
        return self.doppler_bw if self.az_proc_bw is None else min(self.az_proc_bw, self.prf)

    def rcm_meters(self, f_hz: float, r0: float | None = None) -> float:
        """Exact hyperbolic range cell migration dR(f, R0) in meters."""
        r = self.r0_center if r0 is None else r0
        beta = (self.wavelength * f_hz) / (2.0 * self.vr)
        d_fac = math.sqrt(max(1.0 - beta * beta, 1e-12))
        return r * ((1.0 / d_fac) - 1.0)

    def rcm_samples(self, f_hz: float, r0: float | None = None) -> float:
        """Range cell migration in range samples."""
        return self.rcm_meters(f_hz, r0) / self.dr

    def max_rcm_samples(self) -> float:
        """Worst-case RCM across the illuminated Doppler band [f_dc - B_d/2, f_dc + B_d/2]."""
        bw = self.effective_az_bw
        f_max = max(abs(self.f_dc - 0.5 * bw), abs(self.f_dc + 0.5 * bw))
        return self.rcm_samples(f_max)

    def assert_consistent(self) -> None:
        """Assert physical and numerical self-consistency of all derived quantities."""
        assert self.fc > 0
        assert self.chirp_bw > 0
        assert self.chirp_duration > 0
        assert self.chirp_sign in (-1, 1), f"chirp_sign must be -1 or +1, got {self.chirp_sign}"
        assert self.fs_range >= self.chirp_bw, (
            f"Range sampling rate {self.fs_range} < chirp BW {self.chirp_bw}"
        )
        assert self.doppler_bw < self.prf, (
            f"Doppler BW {self.doppler_bw:.2f} Hz >= PRF {self.prf:.2f} Hz"
        )
        assert abs(self.wavelength * self.f_dc / (2.0 * self.vr)) < 1.0, (
            f"Doppler centroid {self.f_dc} Hz exceeds physical squint limit"
        )
        assert (self.n_range & (self.n_range - 1)) == 0, "n_range must be power of 2"
        assert (self.n_az & (self.n_az - 1)) == 0, "n_az must be power of 2"
        assert self.n_chirp < self.n_range, (
            f"Chirp length {self.n_chirp} must be < n_range {self.n_range}"
        )
        assert self.n_ap < self.n_az, (
            f"Aperture length {self.n_ap} must be < n_az {self.n_az}"
        )
        assert self.ta > 0 and self.ka_center > 0


@dataclass(frozen=True)
class RDAConfig:
    """Algorithmic configuration flags for RDA processing."""

    rcmc_kernel: RCMCKernel = "sinc8"
    range_window: WindowKind = "taylor"
    az_window: WindowKind = "taylor"
    taylor_nbar: int = 4
    taylor_sll_db: float = 35.0
    enable_src: bool = False
    use_csa: bool = False  # Stretch goal (M9)


def preset_default_4k(f_dc: float = 0.0) -> RadarParams:
    """Section 4.1 default C-band stripmap scenario at 4096 x 4096 (fits 2880-sample chirp)."""
    p = RadarParams(f_dc=f_dc, n_range=4096, n_az=4096)
    p.assert_consistent()
    return p


def preset_size_m(f_dc: float = 0.0) -> RadarParams:
    """Size M (2048 x 4096) preset for HLS C simulation and synthesis.

    Uses the exact Section 4.1 C-band geometry and azimuth aperture (N_ap=955, N_az=4096),
    with chirp_duration=8 us (576 samples) so linear convolution fits cleanly in N_range=2048.
    """
    p = RadarParams(
        chirp_duration=8.0e-6,
        f_dc=f_dc,
        n_range=2048,
        n_az=4096,
    )
    p.assert_consistent()
    return p


def preset_size_s(f_dc: float = 0.0) -> RadarParams:
    """Size S (256 x 256) preset for C/RTL co-simulation.

    Scales chirp_duration (1 us -> 72 samples) and r0_center (56 km -> N_ap=63 pulses)
    while keeping C-band wavelength, 60 MHz BW, 72 MHz sampling, and 1700 Hz PRF so
    point targets focus cleanly with multi-bin RCM when f_dc != 0.
    """
    p = RadarParams(
        chirp_duration=1.0e-6,
        r0_center=56_000.0,
        f_dc=f_dc,
        n_range=256,
        n_az=256,
    )
    p.assert_consistent()
    return p


def preset_size_l(f_dc: float = 0.0) -> RadarParams:
    """Size L (8192 x 8192) scene-scale preset for Python model and traffic calculator."""
    p = RadarParams(f_dc=f_dc, n_range=8192, n_az=8192)
    p.assert_consistent()
    return p
