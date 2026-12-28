"""Unit tests for spectral denoisers (BandpassBias, NotchBias)."""

import numpy as np
import pytest
from scipy.signal import welch

from mne_denoise.dss.denoisers.spectral import BandpassBias, LineNoiseBias


def test_bandpass_bias():
    """Test BandpassBias for rhythm extraction."""
    sfreq = 250
    times = np.arange(1000) / sfreq

    # Signal: 10 Hz Alpha
    alpha = np.sin(2 * np.pi * 10 * times)
    # Noise: 50 Hz Line
    line = np.sin(2 * np.pi * 50 * times)

    data = (alpha + line)[np.newaxis, :]

    # Extract Alpha (8-12 Hz)
    bias = BandpassBias(freq_band=(8, 12), sfreq=sfreq, order=4)
    biased_data = bias.apply(data)

    # 1. 50 Hz should be gone
    _, psd = welch(biased_data, fs=sfreq)

    corr_alpha = np.corrcoef(biased_data[0], alpha)[0, 1]
    corr_line = np.corrcoef(biased_data[0], line)[0, 1]

    assert abs(corr_alpha) > 0.95, "Bandpass should preserve target rhythm"
    assert abs(corr_line) < 0.1, "Bandpass should attenuate out-of-band noise"


def test_notch_bias_isolation():
    """Test LineNoiseBias isolates the target frequency (for later removal)."""
    sfreq = 250
    times = np.arange(1000) / sfreq

    # Main signal (slow)
    slow = np.sin(2 * np.pi * 5 * times)
    # Line noise (50 Hz)
    line = np.sin(2 * np.pi * 50 * times)

    data = (slow + line)[np.newaxis, :]

    # Bias to FIND the line noise (so we isolate 50 Hz)
    # LineNoiseBias replaces NotchBias logic for DSS
    bias = LineNoiseBias(freq=50, sfreq=sfreq, bandwidth=2.0)
    biased_data = bias.apply(data)

    # Output should correspond to the line noise, NOT the slow signal
    corr_line = np.corrcoef(biased_data[0], line)[0, 1]
    corr_slow = np.corrcoef(biased_data[0], slow)[0, 1]

    assert abs(corr_line) > 0.95, "LineNoiseBias should isolate the target frequency"
    assert abs(corr_slow) < 0.1, "LineNoiseBias should reject other frequencies"


def test_bandpass_bias_low_freq_error():
    """Test BandpassBias raises error when low freq <= 0."""
    with pytest.raises(ValueError, match="Low frequency must be > 0"):
        BandpassBias(freq_band=(0, 10), sfreq=250)

    with pytest.raises(ValueError, match="Low frequency must be > 0"):
        BandpassBias(freq_band=(-5, 10), sfreq=250)


def test_bandpass_bias_high_freq_error():
    """Test BandpassBias raises error when high freq >= Nyquist."""
    # Nyquist = 125 for sfreq=250
    with pytest.raises(ValueError, match="must be < Nyquist"):
        BandpassBias(freq_band=(10, 130), sfreq=250)


def test_bandpass_bias_unknown_method():
    """Test BandpassBias raises error for unknown method."""
    with pytest.raises(ValueError, match="Unknown filter method"):
        BandpassBias(freq_band=(8, 12), sfreq=250, method="unknown")


@pytest.mark.parametrize("overlap", [0.5, 0.75])
def test_line_noise_bias_keeps_amplitude_and_rejects_other_activity(overlap):
    """The line passes unchanged and strong slow activity does not leak in."""
    sfreq = 250
    times = np.arange(10000) / sfreq
    line = np.sin(2 * np.pi * 50 * times)
    slow = np.sin(2 * np.pi * 9.7 * times)
    # 1000 samples per block: 50 Hz falls on a bin, 9.7 Hz between two bins
    bias = LineNoiseBias(freq=50, sfreq=sfreq, nfft=1000, overlap=overlap)

    # The first and last blocks are only partly filled with data.
    inside = slice(1000, -1000)
    biased_line = bias.apply(line[np.newaxis])[0]
    np.testing.assert_allclose(biased_line[inside], line[inside], atol=1e-6)
    biased_slow = bias.apply(slow[np.newaxis])[0]
    assert np.std(biased_slow[inside]) < 1e-4


def test_line_noise_bias_rejects_invalid_overlap():
    """Blocks that overlap completely cannot advance."""
    with pytest.raises(ValueError, match="overlap"):
        LineNoiseBias(freq=50, sfreq=250, overlap=1.0)


@pytest.mark.parametrize("overlap", [0.0, 0.25, 0.3, 0.5, 0.75])
@pytest.mark.parametrize("nfft", [255, 256])
def test_line_noise_bias_keeps_the_amplitude_for_every_overlap(overlap, nfft):
    """A line in the retained bin comes back with its own amplitude."""
    sfreq = 256.0
    freq = 50 * sfreq / nfft
    line = np.sin(2 * np.pi * freq * np.arange(3000) / sfreq)[np.newaxis]
    bias = LineNoiseBias(freq, sfreq, n_harmonics=1, nfft=nfft, overlap=overlap)
    # Only the first and last block hold less than a whole number of periods.
    inside = slice(nfft, -nfft)
    np.testing.assert_allclose(bias.apply(line)[:, inside], line[:, inside], atol=1e-9)


def test_line_noise_bias_does_not_count_a_harmonic_at_nyquist():
    """The number of harmonics is the number of targeted frequencies."""
    bias = LineNoiseBias(50.0, 500.0)
    assert bias.n_harmonics == len(bias._harmonic_freqs) == 4


def test_line_noise_bias_accepts_integer_epochs():
    """Integer epochs give the same result as the same numbers with decimals."""
    line = np.round(1000 * np.sin(np.pi * np.arange(600) / 2)).reshape(1, 300, 2)
    bias = LineNoiseBias(50.0, 200.0, nfft=100)
    np.testing.assert_array_equal(bias.apply(line.astype(int)), bias.apply(line))


def test_line_noise_bias_follows_the_line_with_the_given_overlap():
    """More overlap follows a line that is switched on more smoothly."""
    times = np.arange(5000) / 250.0
    line = (np.sin(2 * np.pi * 50.0 * times) * (times > 10))[np.newaxis]
    steps = []
    for overlap in (0.0, 0.5, 0.75):
        output = LineNoiseBias(50.0, 250.0, nfft=500, overlap=overlap).apply(line)
        strength = np.abs(output.reshape(-1, 5)).max(axis=1)
        steps.append(np.max(np.abs(np.diff(strength))))
    assert steps[0] > 1.2 * steps[1] > 1.2 * 1.2 * steps[2]


def test_line_noise_bias_uses_blocks_of_two_seconds_by_default():
    """The default follows the sampling rate."""
    data = np.random.default_rng(0).standard_normal((2, 4000))
    for sfreq in (200.0, 500.0):
        expected = LineNoiseBias(50.0, sfreq, nfft=int(2 * sfreq)).apply(data)
        np.testing.assert_array_equal(LineNoiseBias(50.0, sfreq).apply(data), expected)


def test_line_noise_bias_keeps_the_amplitude_close_to_nyquist():
    """Sine and cosine are not orthogonal there, which must not add power."""
    line = np.cos(2 * np.pi * 99.96 * np.arange(8000) / 200.0)[np.newaxis]
    output = LineNoiseBias(49.98, 200.0, nfft=400).apply(line)
    inside = slice(400, -400)
    np.testing.assert_allclose(output[:, inside], line[:, inside], atol=0.02)


@pytest.mark.parametrize(
    "params", [{"nfft": 0}, {"freq": 0.0}, {"freq": -50.0}, {"sfreq": 0.0}]
)
def test_line_noise_bias_rejects_impossible_values(params):
    """Wrong settings are reported when the bias is created."""
    with pytest.raises(ValueError, match=next(iter(params))):
        LineNoiseBias(**{"freq": 50.0, "sfreq": 250.0, **params})


def test_line_noise_bias_accepts_unsigned_nfft():
    """Block starts are negative at first, which unsigned integers cannot hold."""
    data = np.random.default_rng(0).standard_normal((2, 2000))
    expected = LineNoiseBias(50.0, 250.0, nfft=500).apply(data)
    result = LineNoiseBias(50.0, 250.0, nfft=np.uint16(500)).apply(data)
    np.testing.assert_allclose(result, expected)
