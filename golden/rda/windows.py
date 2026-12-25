"""Window functions and theoretical mainlobe/sidelobe parameters."""

from __future__ import annotations

import numpy as np
from scipy.signal.windows import hamming, hann, taylor

from .config import WindowKind


def make_window(
    kind: WindowKind,
    length: int,
    taylor_nbar: int = 4,
    taylor_sll_db: float = 35.0,
) -> np.ndarray:
    """Return a 1-D float64 window normalized to unit coherent gain (mean = 1.0)."""
    if length <= 0:
        raise ValueError(f"Window length must be positive, got {length}")
    if kind == "rect":
        w = np.ones(length, dtype=np.float64)
    elif kind == "taylor":
        w = taylor(length, nbar=taylor_nbar, sll=taylor_sll_db, norm=False).astype(np.float64)
    elif kind == "hamming":
        w = hamming(length, sym=False).astype(np.float64)
    elif kind == "hann":
        w = hann(length, sym=False).astype(np.float64)
    else:
        raise ValueError(f"Unknown window kind: {kind}")

    mean_val = float(np.mean(w))
    if mean_val > 0:
        w = w / mean_val
    return w


def theoretical_irf_metrics(
    kind: WindowKind,
    taylor_nbar: int = 4,
    taylor_sll_db: float = 35.0,
) -> tuple[float, float]:
    """Compute exact theoretical (broadening_factor_vs_unweighted_sinc, pslr_db) numerically
    on a densely oversampled 1-D continuous window spectrum (16384-pt FFT of 256-pt window).
    """
    n_win = 256
    n_fft = 32768
    w = make_window(kind, n_win, taylor_nbar=taylor_nbar, taylor_sll_db=taylor_sll_db)
    # Compare against rectangular sinc (0.8859 bins)
    spec = np.abs(np.fft.fftshift(np.fft.fft(w, n=n_fft)))
    spec = spec / np.max(spec)
    mag_db = 20.0 * np.log10(np.maximum(spec, 1e-12))

    peak_idx = int(np.argmax(spec))
    # 3 dB width in bins of n_win
    half_pow = 10.0 ** (-3.0 / 20.0)
    left = peak_idx
    while left > 0 and spec[left] > half_pow:
        left -= 1
    right = peak_idx
    while right < n_fft - 1 and spec[right] > half_pow:
        right += 1
    # Linear interpolation of crossings
    l_frac = left + (half_pow - spec[left]) / max(spec[left + 1] - spec[left], 1e-12)
    r_frac = right - (half_pow - spec[right]) / max(spec[right - 1] - spec[right], 1e-12)
    width_bins = (r_frac - l_frac) * (n_win / float(n_fft))

    # First-null PSLR: walk outward from peak to first local minimum
    l_null = peak_idx
    while l_null > 1 and spec[l_null - 1] <= spec[l_null]:
        l_null -= 1
    r_null = peak_idx
    while r_null < n_fft - 2 and spec[r_null + 1] <= spec[r_null]:
        r_null += 1
    sidelobes = np.concatenate([mag_db[: l_null + 1], mag_db[r_null:]])
    pslr_db = float(np.max(sidelobes))  # negative dB relative to peak
    # Broadening factor relative to rectangular sinc 0.8859
    broadening = width_bins / 0.885895
    return broadening, pslr_db
