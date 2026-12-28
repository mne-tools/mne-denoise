"""Filter helpers shared across methods."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter


def design_butter_sos(
    order: int,
    freqs: float | tuple[float, float],
    btype: str,
    sfreq: float,
) -> np.ndarray:
    """Design a Butterworth filter as second-order sections.

    ``freqs`` is in Hz; normalization by Nyquist is handled internally via
    ``fs=sfreq`` rather than by the caller.
    """
    return butter(order, freqs, btype=btype, fs=sfreq, output="sos")


def line_band_mask(
    fft_freqs: np.ndarray, freqs: float | np.ndarray, half_width: float
) -> np.ndarray:
    """Return the FFT bins within ``half_width`` Hz of any of ``freqs``.

    A frequency whose band is narrower than the frequency resolution, and so
    holds no bin, gets its nearest bin instead.
    """
    band = np.zeros(len(fft_freqs), dtype=bool)
    for freq in np.unique(freqs):
        first = np.searchsorted(fft_freqs, freq - half_width, side="left")
        last = np.searchsorted(fft_freqs, freq + half_width, side="right")
        if first == last:
            first = np.argmin(np.abs(fft_freqs - freq))
            last = first + 1
        band[first:last] = True
    return band
