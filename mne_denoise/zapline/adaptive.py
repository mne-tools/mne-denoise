"""Adaptive ZapLine-plus helpers."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import numpy as np
from scipy import signal
from scipy.signal import find_peaks, welch
from scipy.special import digamma
from scipy.stats import f as f_distribution
from scipy.stats import gamma as gamma_distribution
from scipy.stats import t as t_distribution

from .._filtering import design_butter_sos


def _log_psd(psd: np.ndarray) -> np.ndarray:
    """Return the PSD in dB, floored 200 dB below its maximum to avoid log(0)."""
    floor = max(float(np.max(psd)) * 1e-20, np.finfo(float).tiny)
    return 10 * np.log10(np.maximum(psd, floor))


def _window_coefs(data, sfreq, nperseg, n_fft, bins):
    """Yield the Fourier coefficients of every window at some FFT bins.

    The mean of their squared magnitude over the windows equals
    ``welch(data, sfreq, nperseg=nperseg, nfft=n_fft)[1][..., bins]`` (Hann window,
    half overlap, constant detrend, density scaling), without the time and memory
    for the full spectrum of every window. Unlike there, a last window ends with
    the data, so that no samples are left out.
    """
    window = signal.get_window("hann", nperseg)
    one_sided = np.where((bins == 0) | (2 * bins == n_fft), 1.0, 2.0)
    scale = np.sqrt(one_sided / (sfreq * np.sum(window**2)))
    # an FFT is slower for a few bins, and for windows much shorter than n_fft
    with_fft = nperseg * len(bins) > 5 * n_fft * np.log2(n_fft)
    if not with_fft:
        kernel = np.exp(-2j * np.pi * np.outer(np.arange(nperseg), bins) / n_fft)
        kernel *= window[:, np.newaxis] * scale
        kernel = kernel.view(float)  # real and imaginary parts as columns
    last = data.shape[-1] - nperseg
    for start in [*range(0, last, nperseg - nperseg // 2), last]:
        segment = data[..., start : start + nperseg]
        segment = segment - segment.mean(axis=-1, keepdims=True)
        if with_fft:
            yield np.fft.rfft(segment * window, n_fft)[..., bins] * scale
        else:
            yield (segment @ kernel).view(complex)


def apply_cleanline_notch(
    data: np.ndarray,
    sfreq: float,
    freq: float,
    bandwidth: float = 0.5,
    order: int = 4,
) -> np.ndarray:
    """Apply a narrow Butterworth band-stop filter.

    Parameters
    ----------
    data : ndarray, shape (n_channels, n_times)
        Input data.
    sfreq : float
        Sampling frequency in Hz.
    freq : float
        Center frequency in Hz.
    bandwidth : float, default=0.5
        Notch width in Hz.
    order : int, default=4
        Filter order.

    Returns
    -------
    filtered : ndarray, shape (n_channels, n_times)
        Filtered data, or the input when the filter cannot be designed.
    """
    # Design notch filter
    nyquist = sfreq / 2
    low = max(0.001 * nyquist, freq - bandwidth / 2)
    high = min(0.999 * nyquist, freq + bandwidth / 2)

    if low >= high:
        return data  # Cannot filter, return unchanged

    # Use bandstop (notch) filter
    sos = design_butter_sos(order, [low, high], "bandstop", sfreq)
    # at most the default padding, which has to be shorter than the data
    n_pad = min(3 * (2 * len(sos) + 1), data.shape[1] - 1)
    return signal.sosfiltfilt(sos, data, axis=1, padlen=n_pad)


def apply_hybrid_cleanup(
    data: np.ndarray,
    sfreq: float,
    freq: float,
    bandwidth: float = 0.5,
    max_power_reduction_db: float = 3.0,
) -> np.ndarray:
    """Apply a notch only when surrounding spectral loss is acceptable.

    Parameters
    ----------
    data : ndarray, shape (n_channels, n_times)
        Input data.
    sfreq : float
        Sampling frequency in Hz.
    freq : float
        Center frequency in Hz.
    bandwidth : float, default=0.5
        Notch width in Hz.
    max_power_reduction_db : float, default=3.0
        Maximum allowed surrounding-band reduction.

    Returns
    -------
    cleaned : ndarray, shape (n_channels, n_times)
        Filtered data, or the original data when the reduction exceeds the limit.
    """
    # Apply notch
    filtered = apply_cleanline_notch(data, sfreq, freq, bandwidth)

    # Check spectral impact
    n_times = data.shape[1]
    n_fft = min(n_times, int(sfreq * 4))

    freqs, psd_orig = welch(data, fs=sfreq, nperseg=n_fft, axis=-1)
    # Recompute only necessary parts if optimization needed, but welch is fast
    _, psd_filt = welch(filtered, fs=sfreq, nperseg=n_fft, axis=-1)

    # Check power in surrounding frequencies (excluding notch region)
    surr_low = (freqs > freq - 3) & (freqs < freq - bandwidth)
    surr_high = (freqs > freq + bandwidth) & (freqs < freq + 3)
    surr_mask = surr_low | surr_high

    if not np.any(surr_mask):
        return data  # too short to tell what else the filter removes

    mean_orig = np.mean(psd_orig[:, surr_mask])
    mean_filt = np.mean(psd_filt[:, surr_mask])

    # Power reduction in dB
    reduction_db = 10 * np.log10(mean_orig / max(mean_filt, 1e-20 * mean_orig))

    if reduction_db > max_power_reduction_db:
        # Cleanup would cause too much collateral damage
        return data

    return filtered


def find_noise_freqs(
    data: np.ndarray,
    sfreq: float,
    fmin: float = 17.0,
    fmax: float = 99.0,
    window_length: float = 6.0,
    threshold_factor: float = 4.0,
) -> list[float]:
    """Detect candidate noise frequencies from a Welch PSD.

    Parameters
    ----------
    data : ndarray, shape ([n_epochs, ]n_channels, n_times)
        Data to analyze.
    sfreq : float
        Sampling frequency in Hz.
    fmin, fmax : float, default=17.0, 99.0
        Search range in Hz.
    window_length : float, default=6.0
        Local spectral-baseline width in Hz.
    threshold_factor : float, default=4.0
        Threshold above the local baseline.

    Returns
    -------
    detected_freqs : list of float
        Detected frequencies in Hz.
    """
    freqs, mean_log_psd, half_win = _search_spectrum(data, sfreq, window_length)
    detected_freqs = []
    # Peaks of the whole spectrum, so that they are found at the ends of the range too
    for idx in find_peaks(mean_log_psd)[0]:
        if fmin <= freqs[idx] <= fmax:
            level = _surrounding_level(mean_log_psd, idx, half_win)
            if mean_log_psd[idx] > level + threshold_factor:
                detected_freqs.append(freqs[idx])
    return detected_freqs


def _search_spectrum(data, sfreq, window_length):
    """Return frequencies, channel-mean log PSD, and half the baseline width in bins.

    Epochs may not follow each other, so each one has its own spectrum. The baseline
    is at least as wide as the line in the spectrum of such short data.
    """
    n_fft = max(int(sfreq * 4), 1024)
    nperseg = min(data.shape[-1], n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sfreq)
    windows = _window_coefs(data, sfreq, nperseg, n_fft, np.arange(len(freqs)))
    psd = np.zeros((data.shape[-2], len(freqs)))
    for n_windows, coefs in enumerate(windows, start=1):
        power = np.abs(coefs) ** 2
        power = power.mean(axis=0) if power.ndim == 3 else power
        psd += (power - psd) / n_windows
    # Geometric mean over channels (mean in log space)
    mean_log_psd = _log_psd(psd).mean(axis=0)
    width = max(window_length, 8 * sfreq / nperseg)
    return freqs, mean_log_psd, int(width / freqs[1]) // 2


def _surrounding_level(mean_log_psd, idx, half_win):
    """Return the mean over the outer thirds of the band around a bin, or inf."""
    window_psd = mean_log_psd[max(0, idx - half_win) : idx + half_win]
    n_third = len(window_psd) // 3
    if n_third == 0:
        return np.inf
    return np.mean(np.concatenate([window_psd[:n_third], window_psd[-n_third:]]))


def find_fine_peak(
    data: np.ndarray, sfreq: float, coarse_freq: float, search_width: float = 0.05
) -> float:
    """Refine a coarse frequency estimate using a local spectral peak.

    Parameters
    ----------
    data : ndarray, shape ([n_epochs, ]n_channels, n_times)
        Data to analyze.
    sfreq : float
        Sampling frequency in Hz.
    coarse_freq : float
        Initial frequency in Hz.
    search_width : float, default=0.05
        Half-width of the search interval in Hz.

    Returns
    -------
    fine_freq : float
        Refined frequency, or coarse_freq when no peak is found.
    """
    f_low = coarse_freq - search_width
    f_high = coarse_freq + search_width
    n_times = data.shape[-1]
    n_fft = max(n_times, int(sfreq / 0.01))

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sfreq)
    bins = np.flatnonzero((freqs >= f_low) & (freqs <= f_high))
    if len(bins) == 0:
        return coarse_freq

    windows = _window_coefs(data, sfreq, min(n_times, 4 * int(sfreq)), n_fft, bins)
    psd = sum(np.abs(coefs) ** 2 for coefs in windows)
    if psd.ndim == 3:
        psd = psd.mean(axis=0)
    psd_log = _log_psd(psd)
    mean_log_psd = np.mean(psd_log, axis=0)
    return freqs[bins[np.argmax(mean_log_psd)]]


# Correlation of neighbouring frequency bins of a Hann window: the mean of n bins
# varies as much as that of n / 1.94 independent ones.
_BINS_PER_INDEPENDENT = 1.94


class _Spectrum(NamedTuple):
    """Fourier coefficients of every window around some target frequencies.

    Every spectral check takes data or their spectrum. Coefficients are linear, so
    those of cleaned data follow from those of the data and of the components.
    """

    freqs: np.ndarray  # frequency of each bin
    coefs: np.ndarray  # shape (n_windows, n_channels, n_bins)
    n_windows: float  # number of independent windows


def _spectrum(data, sfreq, target_freqs):
    """Return the coefficients of 4 s windows around the target frequencies."""
    n_times = data.shape[-1]
    n_fft = min(n_times, int(sfreq * 4))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sfreq)
    distance = np.abs(freqs - np.reshape(target_freqs, (-1, 1))).min(axis=0)
    # the lowest and the highest bin of a spectrum follow other distributions
    inner = (freqs > 0) & (freqs < sfreq / 2)
    bins = np.flatnonzero((distance <= _half_width(n_fft, sfreq)) & inner)
    windows = list(_window_coefs(data, sfreq, n_fft, n_fft, bins))
    n_epochs = len(data) if data.ndim == 3 else 1
    shape = (len(windows) * n_epochs, data.shape[-2], len(bins))
    coefs = np.array(windows).reshape(shape)
    # Hann windows that overlap by half are nearly independent
    n_windows = 1 + (n_times - n_fft) / max(n_fft - n_fft // 2, 1)
    n_windows /= 1 + (1 - 1 / n_windows) / 18
    return _Spectrum(freqs[bins], coefs, n_windows * n_epochs)


def _half_width(n_fft, sfreq):
    """Return the half-width in Hz of the band in which a line is judged."""
    return max(3.0, 4.0 * sfreq / n_fft) * (1 + 1e-9)


def _band_psd(data, sfreq, target_freq):
    """Return the PSD of each channel around a target frequency.

    The band reaches 3 Hz to each side, or four frequency bins for short data, and
    ends at the Nyquist frequency. Also returns its frequencies, a mask of the outer
    two thirds, which hold no power of a line at the target, the distance of each bin
    to the closest one in bins, and the number of independent windows per channel.
    The PSD is None if there are too few frequencies.
    """
    freqs, coefs, n_windows = data
    steps = np.diff(freqs)
    half_width = _half_width(1, steps.min()) if len(steps) else 3.0
    band = np.abs(freqs - target_freq) <= half_width
    freqs = freqs[band]
    distance = np.abs(freqs - target_freq)
    flanks = distance > half_width / 3
    n_bins = np.abs(np.arange(len(freqs)) - np.argmin(distance)) if len(freqs) else []
    psd = None
    if target_freq < sfreq / 2 and flanks.sum() >= 2 and not flanks.all():
        power = np.abs(coefs[..., band]) ** 2
        psd = np.mean(power, axis=0)
        # A short loud burst makes a few windows count for most of the mean. What the
        # power of the windows varies by chance is no sign of this.
        surroundings = power[..., flanks].mean(axis=-1)
        mean = np.maximum(surroundings.mean(axis=0), np.finfo(float).tiny)
        by_chance = _BINS_PER_INDEPENDENT / flanks.sum()
        variation = np.var(surroundings / mean, axis=0) - by_chance
        n_windows = np.maximum(n_windows / (1 + np.maximum(variation, 0.0)), 1.0)
    return freqs, psd, flanks, np.asarray(n_bins), n_windows


def _level_beside(second, third, step):
    """Return the level next to a line, from the means 2 and 3 bins away, in dB.

    Also returns its variance relative to that of a single bin.

    With windows of 2 s or less these bins are 1 Hz or more away, and a rhythm rises
    further towards the target: continue it like a parabola, which is the shape of a
    Gaussian spectrum. With longer windows the bins are close enough. Continuing the
    rise would then hide lines that are switched on and off, whose spectrum is wider.
    """
    if step < 0.5 - 1e-9:
        return (second + third) / 2, 0.5
    return second + 0.8 * np.maximum(second - third, 0.0), 2.0


class _LineEvidence(NamedTuple):
    """The channel-mean spectrum at a target frequency."""

    peak: float  # dB above the surroundings
    sharpness: float  # dB above the bins just beside the width of a line
    rise: float  # dB by which the inner surroundings exceed the outer ones
    variability: float  # distance in dB of the surroundings to their lower 5%
    chance: float  # peak that is rarely exceeded by chance
    chance_beside: float  # sharpness that is rarely exceeded by chance
    around: np.ndarray  # dB of every bin above the expected level
    freqs: np.ndarray

    def stands_out(self, freq_detect_mult=2.0):
        """Return whether there is a peak, which can be a line or a rhythm.

        With many channels or a long recording the variability gets close to zero, and
        peaks of a few tenths of a dB would count: ask for 1 dB.
        """
        return self.peak > max(freq_detect_mult * self.variability, self.chance, 1.0)

    def is_line(self, freq_detect_mult=2.0):
        """Return whether there is a peak that is too narrow for a rhythm.

        The slopes of a rhythm raise the surroundings too. A peak without such slopes
        is a line, even if changes in its strength or frequency broaden it. Rhythms
        also rarely stand out by 20 dB, while such a strong line leaks into the
        surroundings. All other peaks have to be sharp.
        """
        narrow = (
            self.rise < 0.1 * self.peak
            or self.peak >= 20.0
            or self.sharpness > max(self.chance_beside, 1.0)
        )
        return self.stands_out(freq_detect_mult) and narrow


def _line_evidence(data, sfreq, target_freq, alpha=0.001):
    """Measure how far the channel mean stands out at a target frequency.

    A brain rhythm around the target raises the spectrum over several Hz, a line only
    in the closest bins. The peak is therefore compared with the mean of the log PSD
    over the outer two thirds of the band, and with the level just beside the line.
    A rhythm also slopes off within these two thirds.

    Returns None if there are too few frequencies.
    """
    if not isinstance(data, _Spectrum):
        data = _spectrum(data, sfreq, [target_freq])
    freqs, psd, flanks, n_bins, n_windows = _band_psd(data, sfreq, target_freq)
    if psd is None:
        return None
    log_psd = _log_psd(psd).mean(axis=0)
    level = np.mean(log_psd[flanks])
    spread = np.std(log_psd[flanks], ddof=1)
    n_independent = max(flanks.sum() / _BINS_PER_INDEPENDENT, 1.0)
    sides = (
        log_psd[flanks & side] for side in (freqs < target_freq, freqs > target_freq)
    )
    variability = level - np.mean(
        [np.percentile(side, 5) for side in sides if len(side)]
    )
    chance = partial(_chance_level, spread, n_independent, n_windows)
    peak = log_psd[n_bins == 0][0]
    sharpness, beside_var, rise = np.inf, 0.0, 0.0
    expected = level
    second, third = n_bins == 2, n_bins == 3
    if second.any() and third.any():
        beside, beside_var = _level_beside(
            log_psd[second].mean(), log_psd[third].mean(), freqs[1] - freqs[0]
        )
        sharpness = peak - beside
        distance = np.abs(freqs - target_freq)
        inner = flanks & (distance <= 2 * distance.max() / 3)
        outer = flanks & ~inner
        if inner.any() and outer.any():
            rise = log_psd[inner].mean() - log_psd[outer].mean()
        if rise >= 1.0 and peak - level < 20.0:
            # a dip in a rhythm is one below the rhythm
            expected = max(level, beside)
    return _LineEvidence(
        peak=float(peak - level),
        sharpness=float(sharpness),
        rise=float(rise),
        variability=float(variability),
        chance=chance(1 / n_independent, alpha),
        # Only a rhythm gets as far as this second test, so it can be less strict
        chance_beside=chance(beside_var, 10 * alpha),
        around=log_psd - expected,
        freqs=freqs,
    )


def _chance_level(spread, n_independent, n_windows, level_var, alpha):
    """Return how many dB a channel mean rarely exceeds its surroundings by chance.

    Two limits hold, and the lower one is used. The first treats the peak as one
    more draw from the surrounding bins, whose spread shows how steady the mean is.
    With few bins it is uncertain. The second assumes that all channels record the
    same activity and are high at the same time. The limit of their mean is then the
    mean of their limits, which differ if only some channels have bursts.
    """
    limits = []
    if n_independent > 1:
        limits.append(t_distribution.isf(alpha, n_independent - 1) * spread)
    single = np.log(gamma_distribution.isf(alpha, n_windows) / n_windows)
    single = single - digamma(n_windows) + np.log(n_windows)
    limits.append(10 / np.log(10) * np.mean(single))
    return float(min(limits) * np.sqrt(1 + level_var))


def check_artifact_presence(
    data: np.ndarray,
    sfreq: float,
    target_freq: float,
    alpha: float = 0.001,
) -> bool:
    """Check whether a target line-noise peak is present.

    Parameters
    ----------
    data : ndarray, shape ([n_epochs, ]n_channels, n_times)
        Data to analyze.
    sfreq : float
        Sampling frequency in Hz.
    target_freq : float
        Target frequency in Hz.
    alpha : float, default=0.001
        Approximate probability that a peak occurs by chance in data without a line.

    Returns
    -------
    present : bool
        Whether the spectral threshold is exceeded.
    """
    line = _line_evidence(data, sfreq, target_freq, alpha)
    return line is not None and line.is_line()


def check_channel_lines(
    data: np.ndarray,
    sfreq: float,
    target_freqs: np.ndarray,
    alpha: float = 0.001,
    min_peak: float = 1.0,
) -> bool:
    """Test whether any single channel has a line at any target frequency.

    Finds lines on a few channels, which the channel-mean spectrum hides. Without a
    line, the power at the target relative to the mean power of its surroundings
    follows an F distribution. The power has to stand out from the outer two thirds
    of the band and from the bins just outside the width of a line, because recorded
    data can have broader peaks that are not line noise.

    Parameters
    ----------
    data : ndarray, shape ([n_epochs, ]n_channels, n_times)
        Data to analyze.
    sfreq : float
        Sampling frequency in Hz.
    target_freqs : array-like of float
        Target frequencies in Hz.
    alpha : float, default=0.001
        Approximate probability of a false detection over all channels and
        frequencies.
    min_peak : float, default=1.0
        Smallest peak in dB that counts as a line.

    Returns
    -------
    present : bool
        Whether a line is found.
    """
    spectrum = data
    if not isinstance(data, _Spectrum):
        spectrum = _spectrum(data, sfreq, target_freqs)
    for target_freq in target_freqs:
        freqs, psd, flanks, n_bins, n_windows = _band_psd(spectrum, sfreq, target_freq)
        if psd is None:
            continue
        if not {2, 3} <= set(n_bins):
            continue  # too short to tell a line from its surroundings
        closest = np.argmin(n_bins)
        dof = 2 * n_windows
        second, third = (_log_psd(psd[:, n_bins == n].mean(axis=1)) for n in (2, 3))
        beside, beside_var = _level_beside(second, third, freqs[1] - freqs[0])
        found = np.ones(len(psd), dtype=bool)
        for level, n_independent, level_alpha in (
            (psd[:, flanks].mean(axis=1), flanks.sum() / _BINS_PER_INDEPENDENT, alpha),
            # On many single channels, count the few bins beside as one at most. As
            # for the channel mean, this second test can be less strict.
            (10 ** (beside / 10), min(1 / beside_var, 1.0), 10 * alpha),
        ):
            chance = f_distribution.isf(
                level_alpha / (len(psd) * len(target_freqs)),
                dof,
                dof * n_independent,
            )
            found &= psd[:, closest] > np.maximum(chance, 10 ** (min_peak / 10)) * level
        if found.any():
            return True
    return False


def line_share(data: np.ndarray, sfreq: float, target_freqs: np.ndarray) -> np.ndarray:
    """Return which part of the power at the target frequencies is line noise.

    The power just beside each frequency shows how much of it is other activity.

    Parameters
    ----------
    data : ndarray, shape ([n_epochs, ]n_channels, n_times)
        Data to analyze.
    sfreq : float
        Sampling frequency in Hz.
    target_freqs : array-like of float
        Target frequencies in Hz.

    Returns
    -------
    share : ndarray, shape (n_channels,)
        Values from 0 (no line) to 1 (only line) for each channel.
    """
    spectrum = data
    if not isinstance(data, _Spectrum):
        spectrum = _spectrum(data, sfreq, target_freqs)
    total = np.full(spectrum.coefs.shape[1], np.finfo(float).tiny)
    line = np.zeros(len(total))
    for target_freq in target_freqs:
        freqs, psd, _, n_bins, _ = _band_psd(spectrum, sfreq, target_freq)
        if psd is None or not {2, 3} <= set(n_bins):
            continue
        power = psd[:, np.argmin(n_bins)]
        second, third = (_log_psd(psd[:, n_bins == n].mean(axis=1)) for n in (2, 3))
        beside, _ = _level_beside(second, third, freqs[1] - freqs[0])
        total += power
        line += power - 10 ** (beside / 10)
    return np.clip(line / total, 0.0, 1.0)


def detect_harmonics(
    data: np.ndarray,
    sfreq: float,
    fundamental: float,
    max_harmonics: int | None = None,
    threshold_factor: float = 4.0,
    window_length: float = 6.0,
) -> list[float]:
    """Detect spectral peaks at harmonics of a fundamental frequency.

    Parameters
    ----------
    data : ndarray, shape ([n_epochs, ]n_channels, n_times)
        Data to analyze.
    sfreq : float
        Sampling frequency in Hz.
    fundamental : float
        Fundamental frequency in Hz.
    max_harmonics : int or None, default=None
        Maximum number of harmonics; None searches below Nyquist.
    threshold_factor : float, default=4.0
        Threshold above the local baseline.
    window_length : float, default=6.0
        Local spectral-baseline width in Hz.

    Returns
    -------
    harmonics : list of float
        Detected harmonic frequencies in Hz.
    """
    nyquist = sfreq / 2

    if max_harmonics is None:
        max_harmonics = int(np.floor(nyquist / fundamental)) - 1

    freqs, mean_log_psd, half_win = _search_spectrum(data, sfreq, window_length)
    detected = []
    for h in range(2, max_harmonics + 2):
        harmonic_freq = fundamental * h
        if harmonic_freq >= nyquist:
            break
        idx = np.argmin(np.abs(freqs - harmonic_freq))
        level = _surrounding_level(mean_log_psd, idx, half_win)
        if mean_log_psd[idx] > level + threshold_factor:
            detected.append(harmonic_freq)

    return detected


def line_departure(data: np.ndarray, sfreq: float, target_freq: float) -> float:
    """Return how far the spectrum at a target frequency is from its surroundings.

    Parameters
    ----------
    data : ndarray, shape ([n_epochs, ]n_channels, n_times)
        Data to analyze.
    sfreq : float
        Sampling frequency in Hz.
    target_freq : float
        Target frequency in Hz.

    Returns
    -------
    departure : float
        Largest absolute difference in dB at the closest bin and within 0.4 Hz of
        the target, positive for a remaining line as well as for a notch.
    """
    line = _line_evidence(data, sfreq, target_freq)
    if line is None:
        return 0.0
    distance = np.abs(line.freqs - target_freq)
    near = distance <= max(0.4, distance.min())
    return float(np.max(np.abs(line.around[near])))


def check_spectral_qa(
    data: np.ndarray,
    sfreq: float,
    target_freq: float,
    max_prop_above: float = 0.005,
    max_prop_below: float = 0.005,
    freq_detect_mult: float = 2.0,
) -> str:
    """Classify residual spectral impact around a target frequency.

    Parameters
    ----------
    data : ndarray, shape ([n_epochs, ]n_channels, n_times)
        Cleaned data.
    sfreq : float
        Sampling frequency in Hz.
    target_freq : float
        Target frequency in Hz.
    max_prop_above : float, default=0.005
        Maximum proportion above the upper threshold.
    max_prop_below : float, default=0.005
        Maximum proportion below the lower threshold.
    freq_detect_mult : float, default=2.0
        Multiplier for the local detector.

    Returns
    -------
    status : {"ok", "weak", "strong"}
        Spectral QA classification.
    """
    line = _line_evidence(data, sfreq, target_freq)
    if line is None:
        return "ok"
    freqs = line.freqs

    # A line is judged by one frequency bin, so the proportion above is 0 or 1
    if float(line.is_line(freq_detect_mult)) > max_prop_above:
        return "weak"

    # With many channels or long data the variability is far below 1 dB, and a dip too
    # small to matter would reject a good result.
    thresh_lower = -max(freq_detect_mult * line.variability, 1.0)
    closest = np.argmin(np.abs(freqs - target_freq))

    # Strong check - detailedFreqBoundsLower = [-0.4, 0.1]
    f_notch_low = target_freq - 0.4
    f_notch_high = target_freq + 0.1
    mask_notch = (freqs >= f_notch_low) & (freqs <= f_notch_high)
    mask_notch[closest] = True
    notch_psd = line.around[mask_notch]

    # Proportion-based check
    if len(notch_psd) > 0:
        prop_below = np.sum(notch_psd < thresh_lower) / len(notch_psd)
        if prop_below > max_prop_below:
            return "strong"

    return "ok"
