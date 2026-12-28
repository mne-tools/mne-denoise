"""Tests for ZapLine's line-noise-specific behavior."""

from __future__ import annotations

import warnings
from unittest.mock import patch

import mne
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import signal

from mne_denoise._filtering import line_band_mask
from mne_denoise.zapline.core import ZapLine


@pytest.fixture
def line_noise_data():
    """Generate synthetic data with 50 Hz line noise and a 10 Hz signal."""
    rng = np.random.default_rng(42)
    sfreq = 500
    n_channels = 8
    n_times = 5000
    times = np.arange(n_times) / sfreq

    brain_signal = np.sin(2 * np.pi * 10 * times) * 0.5
    brain_signal = brain_signal[np.newaxis, :] + rng.normal(
        0, 0.2, (n_channels, n_times)
    )

    line_50hz = np.sin(2 * np.pi * 50 * times) * 10.0
    line_100hz = np.sin(2 * np.pi * 100 * times) * 3.0
    line_noise = line_50hz + line_100hz

    return {
        "data": brain_signal + line_noise[np.newaxis, :],
        "sfreq": sfreq,
        "line_freq": 50.0,
        "brain_signal": brain_signal,
        "times": times,
    }


@pytest.fixture
def minimal_data():
    """Generate small data with a single line-noise component."""
    rng = np.random.default_rng(42)
    sfreq = 250
    n_channels = 4
    n_times = 1000
    times = np.arange(n_times) / sfreq

    line_noise = np.sin(2 * np.pi * 50 * times) * 5.0
    data = rng.normal(0, 1, (n_channels, n_times))
    data[0] += line_noise

    return {"data": data, "sfreq": sfreq, "line_freq": 50.0, "times": times}


@pytest.fixture
def mixed_sensor_raw():
    """Create mixed-unit MNE data for the whitening path."""
    rng = np.random.default_rng(37)
    sfreq = 250.0
    n_times = 2000
    times = np.arange(n_times) / sfreq
    ch_types = ["mag", "mag", "grad", "grad", "eeg", "eeg", "stim"]
    scales = np.array([1e-12, 1e-12, 1e-11, 1e-11, 1e-5, 1e-5, 1.0])
    data = rng.standard_normal((len(ch_types), n_times)) * scales[:, None]
    data[:6] += np.sin(2 * np.pi * 50.0 * times) * scales[:6, None] * 5.0
    data[-1, 500:510] = 1.0
    info = mne.create_info(
        [f"CH{idx}" for idx in range(len(ch_types))], sfreq, ch_types
    )
    return mne.io.RawArray(data, info, verbose=False)


@pytest.fixture(scope="module")
def smooth_spectrum_line_noise():
    """Generate stochastic line noise distributed across a smooth spectrum."""
    sfreq = 500.0
    line_freq = 50.0
    n_channels = 19
    n_times = int(sfreq * 120)
    rng = np.random.default_rng(0)
    bandpass = signal.butter(
        2,
        [(line_freq - 0.2) / (sfreq / 2), (line_freq + 0.2) / (sfreq / 2)],
        btype="band",
    )

    sources = np.empty((n_channels, n_times))
    for component in range(n_channels):
        pink = np.cumsum(rng.standard_normal(n_times))
        pink /= pink.std()
        white = rng.standard_normal(n_times)
        white /= white.std()
        sources[component] = (pink + 0.15 * white) * (1 + 0.35 * component / n_channels)

    amplitudes = np.array(
        [0.35, 0.21, 0.155, 0.08, 0.047, 0.03, 0.02]
        + [0.02 * 0.8 ** (component + 1) for component in range(n_channels - 7)]
    )
    for component, amplitude in enumerate(amplitudes):
        line = signal.filtfilt(bandpass[0], bandpass[1], rng.standard_normal(n_times))
        sources[component] += amplitude * line / line.std()

    mixing, _ = np.linalg.qr(rng.standard_normal((n_channels, n_channels)))
    return (mixing @ sources) * 3e-6, sfreq, line_freq


def _power_at(data, freq, sfreq):
    """Return mean Welch power at the closest frequency bin."""
    freqs, psd = signal.welch(
        data, fs=sfreq, nperseg=min(int(sfreq), data.shape[-1]), axis=-1
    )
    index = np.argmin(np.abs(freqs - freq))
    return float(np.mean(psd[..., index]))


def _make_mixed_meg_raw(sensor_type, n_channels, seed):
    """Create a mixed MEG/misc Raw for channel-picking policy tests."""
    rng = np.random.default_rng(seed)
    sfreq = 400.0
    n_times = int(20 * sfreq)
    times = np.arange(n_times) / sfreq
    scale = 1e-12 if sensor_type == "mag" else 1e-11
    phases = rng.uniform(0, 2 * np.pi, n_channels)
    sensor_data = rng.normal(0, 0.2 * scale, (n_channels, n_times))
    sensor_data += 2 * scale * np.sin(2 * np.pi * 50 * times[None, :] + phases[:, None])
    misc_data = rng.normal(0, 1.0, (1, n_times))
    info = mne.create_info(
        [f"MEG{i:03d}" for i in range(n_channels)] + ["MISC001"],
        sfreq,
        [sensor_type] * n_channels + ["misc"],
    )
    return mne.io.RawArray(np.vstack([sensor_data, misc_data]), info, verbose=False)


def test_zapline_suppresses_line_noise_and_preserves_non_target(line_noise_data):
    """Cleaning reduces target power while retaining a non-target rhythm."""
    data = line_noise_data["data"]
    sfreq = line_noise_data["sfreq"]

    cleaned = ZapLine(
        line_freq=50.0, sfreq=sfreq, n_select=1, n_harmonics=1
    ).fit_transform(data)

    power_before = _power_at(data, 50.0, sfreq)
    power_after = _power_at(cleaned, 50.0, sfreq)
    alpha_before = _power_at(data, 10.0, sfreq)
    alpha_after = _power_at(cleaned, 10.0, sfreq)

    assert power_after < power_before * 0.9
    assert alpha_after / alpha_before > 0.5


def test_zapline_reconstruction_is_exact(minimal_data):
    """The cleaned and removed parts reconstruct the input exactly."""
    data = minimal_data["data"]
    cleaned = ZapLine(
        line_freq=minimal_data["line_freq"],
        sfreq=minimal_data["sfreq"],
        n_select=1,
    ).fit_transform(data)
    removed = data - cleaned

    assert_allclose(cleaned + removed, data, rtol=1e-10)


def test_zapline_explicit_component_count_is_clipped_to_rank(minimal_data):
    """An explicit component count is honored and bounded by the fit rank."""
    data = minimal_data["data"]
    sfreq = minimal_data["sfreq"]

    selected = ZapLine(line_freq=50.0, sfreq=sfreq, n_select=2).fit(data)
    clipped = ZapLine(line_freq=50.0, sfreq=sfreq, n_select=50).fit(data)

    assert selected.n_removed_ == 2
    assert clipped.n_removed_ == len(clipped.eigenvalues_)


def test_zapline_auto_fallback_removes_distributed_line_noise(
    smooth_spectrum_line_noise,
):
    """Auto-selection suppresses distributed stochastic line noise."""
    data, sfreq, line_freq = smooth_spectrum_line_noise
    estimator = ZapLine(sfreq=sfreq, line_freq=line_freq, n_select="auto").fit(data)
    cleaned = estimator.transform(data)

    power_before = _power_at(data, line_freq, sfreq)
    power_after = _power_at(cleaned, line_freq, sfreq)

    assert estimator.n_removed_ > 0
    assert power_after < power_before * 0.1


def test_zapline_auto_selection_leaves_clean_data_unchanged():
    """Automatic selection does not remove components from clean data."""
    rng = np.random.default_rng(0)
    sfreq = 250.0
    data = rng.standard_normal((12, int(sfreq * 60))) * 1e-6
    estimator = ZapLine(sfreq=sfreq, line_freq=50.0, n_select="auto").fit(data)

    assert estimator.n_removed_ == 0


def _noise_with_line_sources(n_channels, freqs, *, sfreq=250.0, duration=60.0, seed=0):
    """Return white noise and line noise with one source for each frequency.

    The amplitude of each source changes slowly and in its own way, so that sources
    of the same frequency stay apart.
    """
    rng = np.random.default_rng(seed)
    times = np.arange(int(duration * sfreq)) / sfreq
    phases = rng.uniform(0, 2 * np.pi, len(freqs))
    sources = np.sin(2 * np.pi * np.outer(freqs, times) + phases[:, None])
    changes = 2 * np.pi * np.outer(0.05 + 0.03 * np.arange(len(freqs)), times)
    sources *= 1 + 0.5 * np.sin(changes)
    line = rng.standard_normal((n_channels, len(freqs))) @ sources
    return rng.standard_normal((n_channels, len(times))), line


@pytest.mark.parametrize("n_channels, n_sources", [(8, 1), (8, 3), (10, 4), (32, 2)])
def test_zapline_auto_selection_removes_every_source_of_the_line(n_channels, n_sources):
    """Components are added until no line is visible, however few channels there are."""
    noise, line = _noise_with_line_sources(n_channels, [50.0] * n_sources, seed=1)
    model = ZapLine(sfreq=250.0, line_freq=50.0).fit(noise + 3 * line)
    cleaned = model.transform(noise + 3 * line)

    assert model.n_removed_ == n_sources
    assert _power_at(cleaned, 50.0, 250.0) < _power_at(noise, 50.0, 250.0) * 10**0.1


def test_zapline_auto_selection_keeps_a_rhythm_around_the_line():
    """A broad rhythm centred on the line frequency is not taken for line noise."""
    noise, line = _noise_with_line_sources(16, [50.0], sfreq=500.0)
    rng = np.random.default_rng(1)
    band = signal.butter(2, [42.0, 58.0], "bandpass", fs=500.0, output="sos")
    rhythm = signal.sosfiltfilt(band, rng.standard_normal(noise.shape[1]))
    clean = noise + np.outer(rng.standard_normal(16), 2 * rhythm / rhythm.std())

    model = ZapLine(sfreq=500.0, line_freq=50.0).fit(clean + 3 * line)

    assert model.n_removed_ == 1
    error = model.transform(clean + 3 * line) - clean
    assert np.std(error) < 0.2 * np.std(3 * line)


def test_zapline_auto_selection_finds_lines_the_channel_mean_hides():
    """A line on one channel, or only at a harmonic, is removed as well."""
    noise, line = _noise_with_line_sources(64, [50.0], sfreq=500.0)
    line[1:] = 0
    model = ZapLine(sfreq=500.0, line_freq=50.0).fit(noise + line)
    assert model.n_removed_ == 1

    noise, line = _noise_with_line_sources(16, [50.0, 150.0], sfreq=500.0)
    cleaned = ZapLine(sfreq=500.0, line_freq=50.0).fit_transform(noise + line)
    for freq in (50.0, 150.0):
        limit = _power_at(noise, freq, 500.0) * 10**0.1
        assert _power_at(cleaned, freq, 500.0) < limit


@pytest.mark.parametrize(
    "n_channels, n_times, rank", [(64, 600, None), (64, 1024, None), (8, 1000, 1)]
)
def test_zapline_auto_selection_leaves_short_clean_data_unchanged(
    n_channels, n_times, rank
):
    """Short recordings, which have few FFT blocks, do not lose components."""
    for seed in range(10):
        data = np.random.default_rng(seed).standard_normal((n_channels, n_times))
        model = ZapLine(sfreq=200.0, line_freq=50.0, rank=rank).fit(data)
        assert model.n_removed_ == 0


def test_zapline_auto_selection_does_not_depend_on_the_order_of_epochs():
    """Epochs with different line phases give the same result in any order."""
    noise, line = _noise_with_line_sources(8, [50.0, 50.0], sfreq=200.0)
    data = (noise + 3 * line).reshape(8, 60, 200).transpose(1, 0, 2)
    data[1::2] -= 6 * line.reshape(8, 60, 200).transpose(1, 0, 2)[1::2]
    order = np.random.default_rng(0).permutation(60)

    cleaned = ZapLine(sfreq=200.0, line_freq=50.0).fit_transform(data)
    shuffled = ZapLine(sfreq=200.0, line_freq=50.0).fit_transform(data[order])

    assert_allclose(shuffled, cleaned[order], atol=1e-8)


def test_zapline_auto_selection_warns_when_it_cannot_separate_the_line():
    """As many sources as channels need all components; the user is told so."""
    noise, line = _noise_with_line_sources(2, [50.0, 49.98])
    with pytest.warns(UserWarning, match="removes 2 of 2 component"):
        model = ZapLine(sfreq=250.0, line_freq=50.0).fit(noise + 5 * line)
    assert model.n_removed_ == 2

    with (
        patch("mne_denoise.zapline.core.check_artifact_presence", return_value=True),
        pytest.warns(UserWarning, match="remains visible"),
    ):
        model = ZapLine(sfreq=250.0, line_freq=50.0).fit(noise)
    assert model.n_removed_ == 1


@pytest.mark.parametrize(
    "params, message",
    [
        ({"sfreq": -1.0}, "sfreq"),
        ({"line_freq": 0.0}, "line_freq"),
        ({"line_freq": 125.0}, "Nyquist"),
        ({"n_harmonics": 0}, "n_harmonics"),
        ({"nfft": 0}, "nfft"),
        ({"nfft": 4}, "one period"),
        ({"n_select": -1}, "n_select"),
        ({"crossfade": -1.0}, "crossfade"),
    ],
)
@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_rejects_settings_that_cannot_work(params, message, adaptive):
    """Impossible settings raise an error instead of returning the data unchanged."""
    data = np.random.default_rng(0).standard_normal((4, 1000))
    params = {"sfreq": 250.0, "line_freq": 50.0, "adaptive": adaptive, **params}
    with pytest.raises(ValueError, match=message):
        ZapLine(**params).fit_transform(data)


@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_checks_its_input(adaptive):
    """Unusable values raise an error; integers and single precision work."""
    noise, line = _noise_with_line_sources(4, [50.0])
    data = noise + 3 * line
    params = {"sfreq": 250.0, "line_freq": 50.0, "adaptive": adaptive}
    cleaned = ZapLine(**params).fit_transform(data)

    with_nan = data.copy()
    with_nan[1, 7] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ZapLine(**params).fit_transform(with_nan)
    with pytest.raises(TypeError, match="complex"):
        ZapLine(**params).fit_transform(data + 0j)
    with pytest.raises(ValueError, match="at least one"):
        ZapLine(**params).fit_transform(data[:, :0])

    single = ZapLine(**params).fit_transform(data.astype(np.float32))
    assert_allclose(single, cleaned, atol=1e-4)
    integers = np.round(1000 * data).astype(int)
    for shape in ((4, -1), (1, 4, -1)):  # continuous data and epochs
        whole = ZapLine(**params).fit_transform(integers.reshape(shape))
        assert_allclose(whole.reshape(4, -1) / 1000, cleaned, atol=0.01)


def test_zapline_transform_needs_the_fitted_channels():
    """Another number of channels, or NaN, is reported clearly in transform."""
    noise, line = _noise_with_line_sources(4, [50.0])
    model = ZapLine(sfreq=250.0, line_freq=50.0, n_select=1).fit(noise + line)
    with pytest.raises(ValueError, match="fitted on 4 channels"):
        model.transform(noise[:3])
    with pytest.raises(ValueError, match="NaN"):
        model.transform(np.full((4, 1000), np.nan))


def test_zapline_can_be_fitted_again_with_other_settings():
    """Settings changed after a fit take effect, and only once."""
    noise, line = _noise_with_line_sources(8, [50.0])
    model = ZapLine(sfreq=250.0, line_freq=50.0, n_select=np.int64(2), nkeep=2, rank=4)
    assert model.fit(noise + line).n_removed_ == 2
    assert len(model.eigenvalues_) == 2
    model.set_params(nkeep=None).fit(noise + line)
    assert len(model.eigenvalues_) == 4

    model.set_params(adaptive=True).fit_transform(noise + line)
    assert model.adaptive_results_ is not None
    model.set_params(adaptive=False).fit(noise + line)
    assert model.adaptive_results_ is None


@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_uses_parameters_changed_after_initialization(adaptive):
    """set_params gives the same result as a new estimator."""
    noise, line = _noise_with_line_sources(8, [50.0, 100.0], sfreq=500.0)
    data = noise + 3 * line
    wanted = {"sfreq": 500.0, "line_freq": 50.0, "n_harmonics": None, "threshold": 2.0}
    others = {"sfreq": 250.0, "line_freq": 60.0, "n_harmonics": 1, "threshold": 3.0}
    expected = ZapLine(**wanted, adaptive=adaptive)
    changed = ZapLine(**others, adaptive=adaptive).set_params(**wanted)

    assert_allclose(changed.fit_transform(data), expected.fit_transform(data))
    assert changed.n_harmonics_ == expected.n_harmonics_ == 4
    assert changed.selection_threshold == 2.0


@pytest.mark.parametrize("width", [2.2, 3.0])
@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_tells_a_line_from_a_narrow_rhythm(width, adaptive):
    """A rhythm a few Hz wide at the line frequency is kept, with and without a line."""
    sfreq = 500.0
    noise, line = _noise_with_line_sources(16, [50.0], sfreq=sfreq)
    rng = np.random.default_rng(2)
    freqs = np.fft.rfftfreq(noise.shape[1], 1 / sfreq)
    spectrum = rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs))
    rhythm = np.fft.irfft(spectrum * np.exp(-(((freqs - 50) / width) ** 2)))
    clean = noise + np.outer(rng.standard_normal(16), rhythm / rhythm.std())
    model = ZapLine(sfreq=sfreq, line_freq=50.0, adaptive=adaptive)

    assert_allclose(model.fit_transform(clean), clean)

    cleaned = model.fit_transform(clean + 3 * line)
    assert np.std(cleaned - clean) < 0.15 * np.std(3 * line)


def test_zapline_error_does_not_depend_on_the_fft_bins():
    """A line between two bins of a block is removed as well as one on a bin."""
    noise, line = _noise_with_line_sources(32, [50.0, 50.0], sfreq=500.0)
    mixing = np.random.default_rng(0).standard_normal((32, 32))
    clean = mixing @ (noise * np.geomspace(1, 0.01, 32)[:, np.newaxis])
    data = clean + 30 * line
    errors = []
    for nfft in (1000, 1005):  # 100 and 100.5 line periods
        model = ZapLine(sfreq=500.0, line_freq=50.0, n_select=2, nfft=nfft)
        errors.append(np.std(model.fit_transform(data) - clean))
    assert errors[1] < 1.1 * errors[0]


@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_finds_several_sources_in_short_separate_epochs(adaptive):
    """Epochs of 0.3 s that do not follow each other do not hide the line."""
    sfreq = 250.0
    noise, line = _noise_with_line_sources(32, [50.0] * 10, sfreq=sfreq, duration=90)
    rng = np.random.default_rng(3)
    starts = np.cumsum(rng.integers(100, 200, 140))
    clean, artifact = (
        np.stack([part[:, start : start + 75] for start in starts])
        for part in (noise, line)
    )
    cleaned = ZapLine(sfreq=sfreq, line_freq=50.0, adaptive=adaptive).fit_transform(
        clean + artifact
    )
    assert np.std(cleaned - clean) < 0.4 * np.std(artifact)


def test_zapline_transform_does_not_depend_on_the_layout_of_the_fitted_data():
    """The borders of the fitted epochs are not applied to other data."""
    noise, line = _noise_with_line_sources(8, [50.0])
    data = noise + 3 * line
    epochs = data.reshape(8, 100, 150).transpose(1, 0, 2)
    params = {"sfreq": 250.0, "line_freq": 50.0, "n_select": 1}
    on_epochs = ZapLine(**params).fit(epochs)
    expected = on_epochs.transform(data)
    for other in (epochs, epochs[:, :, :100], data[:, :777]):
        on_epochs.transform(other)
        assert_allclose(on_epochs.transform(data), expected)

    # each epoch is cleaned on its own, also by an estimator fitted on continuous data
    for model in (ZapLine(**params).fit(data), on_epochs):
        single = [model.transform(epoch[np.newaxis]) for epoch in epochs]
        assert_allclose(model.transform(epochs), np.concatenate(single))


def test_zapline_line_bandwidth_treats_epochs_separately():
    """An epoch without a signal stays empty next to one with a line."""
    data = np.zeros((2, 1, 200))
    data[0, 0] = np.sin(np.pi * np.arange(200) / 2)
    cleaned = ZapLine(
        sfreq=200.0, line_freq=50.0, n_select=1, line_bandwidth=1.0
    ).fit_transform(data)
    assert np.max(np.abs(cleaned[1])) < 1e-12


def test_zapline_removes_requested_harmonics(line_noise_data):
    """The line-noise bias can target the fundamental and its harmonics."""
    data = line_noise_data["data"]
    sfreq = line_noise_data["sfreq"]
    estimator = ZapLine(line_freq=50.0, sfreq=sfreq, n_harmonics=2, n_select=1).fit(
        data
    )
    cleaned = estimator.transform(data)

    assert estimator.n_harmonics_ == 2
    assert _power_at(cleaned, 100.0, sfreq) < _power_at(data, 100.0, sfreq)


def test_zapline_supports_requested_line_frequency():
    """The same line-noise operation works for a 60 Hz target."""
    rng = np.random.default_rng(42)
    sfreq = 250.0
    times = np.arange(2000) / sfreq
    data = rng.normal(0, 1, (4, len(times)))
    data += np.sin(2 * np.pi * 60 * times) * 5.0

    cleaned = ZapLine(
        line_freq=60.0, sfreq=sfreq, n_select=1, n_harmonics=1
    ).fit_transform(data)

    assert _power_at(cleaned, 60.0, sfreq) < _power_at(data, 60.0, sfreq) * 0.5


def test_zapline_removes_strong_line_at_fractional_period():
    """A strong line is removed when the period is not a whole number of samples."""
    rng = np.random.default_rng(3)
    sfreq = 200.0  # 60 Hz line: a period of 10/3 samples
    times = np.arange(int(sfreq * 60)) / sfreq
    clean = rng.standard_normal((8, len(times)))
    line = rng.standard_normal((8, 1)) * np.sin(2 * np.pi * 60.0 * times) * 30.0

    cleaned = ZapLine(line_freq=60.0, sfreq=sfreq, n_select=1).fit_transform(
        clean + line
    )

    # The line is ~47 dB above the floor; at most 1 dB of it may remain.
    assert _power_at(cleaned, 60.0, sfreq) < _power_at(clean, 60.0, sfreq) * 10**0.1


def test_zapline_auto_selection_ignores_a_strong_rhythm_away_from_the_line():
    """A strong alpha rhythm does not change how many components are removed."""
    rng = np.random.default_rng(0)
    sfreq = 500.0
    times = np.arange(int(sfreq * 60)) / sfreq
    noise = rng.standard_normal((19, len(times)))
    alpha = np.outer(rng.standard_normal(19), np.sin(2 * np.pi * 10 * times)) * 5

    # The alpha source has almost no power at 60 Hz, so its DSS score drops far
    # below the others, at the bottom of the spectrum.
    n_noise = ZapLine(sfreq=sfreq, line_freq=60.0).fit(noise).n_removed_
    n_alpha = ZapLine(sfreq=sfreq, line_freq=60.0).fit(noise + alpha).n_removed_
    assert n_alpha == n_noise


@pytest.mark.parametrize(
    "sfreq, line_freq", [(250.0, 50.0), (200.0, 50.0), (200.0, 60.0), (500.0, 53.0)]
)
def test_zapline_smoother_is_centred_and_has_no_line_at_the_edges(sfreq, line_freq):
    """The smooth part keeps slow activity in place and holds no line anywhere."""
    times = np.arange(int(20 * sfreq)) / sfreq
    slow = np.sin(2 * np.pi * 2.0 * times)[np.newaxis]
    line = np.sin(2 * np.pi * line_freq * times + 1.0)[np.newaxis]
    model = ZapLine(sfreq=sfreq, line_freq=line_freq)

    # A delay of half a period would leave more than 5% of 2 Hz activity.
    middle = slice(100, -100)
    assert np.ptp((slow - model._smooth(slow))[:, middle]) < 0.01
    assert np.max(np.abs(model._smooth(line))) < 0.02


def test_zapline_auto_selection_ignores_the_rank_of_the_bias():
    """Few FFT blocks and many channels do not look like many line components."""
    rng = np.random.default_rng(0)
    sfreq = 200.0
    data = rng.standard_normal((64, int(sfreq * 60)))
    line = np.sin(2 * np.pi * 50.0 * np.arange(data.shape[1]) / sfreq)
    with_line = data + np.outer(rng.standard_normal(64), line)

    assert ZapLine(sfreq=sfreq, line_freq=50.0).fit(data).n_removed_ == 0
    assert ZapLine(sfreq=sfreq, line_freq=50.0).fit(with_line).n_removed_ in (1, 2)


def test_zapline_cleans_epochs_that_do_not_follow_each_other():
    """Gaps between epochs do not hide the line or leave it at the epoch edges."""
    rng = np.random.default_rng(0)
    sfreq = 250.0
    n_epochs, n_channels, n_times = 100, 8, 150
    clean = rng.standard_normal((n_epochs, n_channels, n_times))
    clean += 3 * rng.standard_normal((n_epochs, n_channels, 1))
    # The line has changed sign at the start of every other epoch.
    line = np.sin(2 * np.pi * 50.0 * np.arange(n_times) / sfreq)
    signs = (-1.0) ** np.arange(n_epochs)
    line = signs[:, None, None] * np.outer(rng.standard_normal(n_channels), 5 * line)

    cleaned = ZapLine(sfreq=sfreq, line_freq=50.0).fit_transform(clean + line)

    # Mean error of each sample of the epoch, in units of the line power
    error = np.mean((cleaned - clean) ** 2, axis=(0, 1)) / np.mean(line**2)
    assert np.max(error) < 0.05


def test_zapline_requires_line_frequency_in_standard_mode():
    """Standard fitting requires a target frequency."""
    data = np.random.default_rng(0).standard_normal((4, 1000))

    with pytest.raises(ValueError, match="line_freq required"):
        ZapLine(line_freq=None, sfreq=250.0).fit(data)


def test_zapline_whiten_handles_mixed_sensor_types(mixed_sensor_raw):
    """Whitening permits one joint ZapLine fit across mixed sensor units."""
    raw = mixed_sensor_raw
    stim_before = raw.get_data(picks="stim")
    estimator = ZapLine(
        line_freq=50.0,
        sfreq=raw.info["sfreq"],
        n_select=1,
        whiten=True,
    )

    cleaned = estimator.fit_transform(raw)

    assert isinstance(cleaned, mne.io.BaseRaw)
    assert estimator.filters_.shape[1] == 6
    assert cleaned.ch_names == raw.ch_names
    np.testing.assert_array_equal(cleaned.get_data(picks="stim"), stim_before)


def test_zapline_mne_uses_magnetometers_then_gradiometers_when_needed():
    """MNE channel policy prefers mags and falls back to grads."""
    for sensor_type, n_channels, n_select, seed in (
        ("mag", 8, 2, 34),
        ("grad", 4, 1, 35),
    ):
        raw = _make_mixed_meg_raw(sensor_type, n_channels, seed)
        sensor_before = raw.get_data(picks=sensor_type)
        misc_before = raw.get_data(picks="misc")
        estimator = ZapLine(
            sfreq=raw.info["sfreq"],
            line_freq=50.0,
            n_select=n_select,
            n_harmonics=1,
            nfft=400,
        )
        cleaned = estimator.fit_transform(raw)

        expected_names = [f"MEG{i:03d}" for i in range(n_channels)]
        assert estimator._mne_ch_names_ == expected_names
        assert _power_at(cleaned.get_data(picks=sensor_type), 50.0, 400.0) < (
            _power_at(sensor_before, 50.0, 400.0) * 0.1
        )
        np.testing.assert_array_equal(cleaned.get_data(picks="misc"), misc_before)


def test_zapline_auto_meg_like_many_coequal_components():
    """Auto-selection suppresses line noise across many MEG-like components."""
    rng = np.random.default_rng(34)
    sfreq = 400.0
    n_channels = 64
    n_times = 8000
    times = np.arange(n_times) / sfreq

    line = np.zeros((n_channels, n_times))
    for freq in (50.0, 100.0, 150.0):
        phases = rng.uniform(0, 2 * np.pi, n_channels)
        amps = rng.normal(1.0, 0.3, n_channels) * 5.0
        line += amps[:, None] * np.sin(
            2 * np.pi * freq * times[None, :] + phases[:, None]
        )

    data = rng.normal(0, 1, (n_channels, n_times)) + line
    estimator = ZapLine(
        line_freq=50.0, sfreq=sfreq, n_select="auto", n_harmonics=3
    ).fit(data)
    cleaned = estimator.transform(data)

    assert estimator.n_removed_ >= 3
    reduction_db = 10 * np.log10(
        _power_at(data, 50.0, sfreq) / max(_power_at(cleaned, 50.0, sfreq), 1e-30)
    )
    assert reduction_db > 10.0


def test_zapline_exposes_only_n_select():
    """The public component-selection parameter is the inherited n_select."""
    estimator = ZapLine(sfreq=500.0)

    assert not hasattr(estimator, "n_remove")
    assert "n_select" in estimator.get_params()
    assert ZapLine(sfreq=500.0, line_freq=60.0, n_select="auto").n_select == "auto"
    assert ZapLine(sfreq=500.0, line_freq=60.0, n_select=3).n_select == 3


def _eeg_with_muscle_and_line(sfreq, line_amplitudes, *, duration=60.0, seed=0):
    """Return 19-channel EEG-like data with muscle on 3 channels and a 60 Hz line.

    ``line_amplitudes`` gives the relative amplitude of each 60 Hz harmonic.
    """
    rng = np.random.default_rng(seed)
    n_channels, n_times = 19, int(sfreq * duration)
    times = np.arange(n_times) / sfreq
    brain = np.cumsum(rng.standard_normal((n_channels, n_times)), axis=1)
    brain = signal.sosfiltfilt(
        signal.butter(2, 0.5, "hp", fs=sfreq, output="sos"), brain
    )
    mixing = np.eye(n_channels) + 0.3 * rng.standard_normal((n_channels, n_channels))
    data = mixing @ brain
    muscle_band = signal.butter(
        4, [20.0, 0.95 * sfreq / 2], "bp", fs=sfreq, output="sos"
    )
    data[:3] += 20.0 * signal.sosfiltfilt(
        muscle_band, rng.standard_normal((3, n_times))
    )
    line = sum(
        amplitude * np.sin(2 * np.pi * 60.0 * (harmonic + 1) * times + harmonic)
        for harmonic, amplitude in enumerate(line_amplitudes)
    )
    return data + 30.0 * rng.uniform(0.5, 1.0, n_channels)[:, None] * line


def _welch_db_change(before, after, sfreq):
    """Return frequencies and per-channel Welch power change in dB."""
    freqs, psd_before = signal.welch(before, fs=sfreq, nperseg=int(4 * sfreq))
    _, psd_after = signal.welch(after, fs=sfreq, nperseg=int(4 * sfreq))
    return freqs, 10 * np.log10(psd_after / psd_before)


def _line_reduction_db(before, after, sfreq, freq):
    """Return the drop in summed Welch power within 0.5 Hz of freq, in dB.

    Unlike ``_power_at``, the 0.25 Hz resolution keeps the broadband power next
    to the line, which only the whole-component subtraction removes, out of the
    measure.
    """
    freqs, psd_before = signal.welch(before, fs=sfreq, nperseg=int(4 * sfreq))
    _, psd_after = signal.welch(after, fs=sfreq, nperseg=int(4 * sfreq))
    near = np.abs(freqs - freq) <= 0.5
    return 10 * np.log10(psd_before[:, near].sum() / psd_after[:, near].sum())


@pytest.mark.parametrize(
    ("sfreq", "n_harmonics", "line_amplitudes"),
    [
        (200.0, None, (1.0,)),  # fractional period; only 60 Hz is below Nyquist
        (500.0, 2, (1.0, 0.5)),
    ],
)
def test_zapline_line_bandwidth_leaves_spectrum_outside_the_line_unchanged(
    sfreq, n_harmonics, line_amplitudes
):
    """Line-only subtraction keeps the default's line removal without its broadband cost.

    With three components, the default whole-component subtraction moves the
    muscle activity of some channels onto others; subtracting only each
    component's part within 1 Hz of the harmonics leaves every other Fourier bin
    of the input unchanged.
    """
    data = _eeg_with_muscle_and_line(sfreq, line_amplitudes)
    harmonics = 60.0 * np.arange(1, len(line_amplitudes) + 1)
    params = {
        "sfreq": sfreq,
        "line_freq": 60.0,
        "n_select": 3,
        "n_harmonics": n_harmonics,
    }
    default = ZapLine(**params).fit_transform(data)
    line_only = ZapLine(**params, line_bandwidth=1.0).fit_transform(data)

    freqs, change = _welch_db_change(data, default, sfreq)
    away = np.all(np.abs(freqs[:, None] - harmonics) > 1.5, axis=1) & (freqs >= 1.0)
    assert change[:, away].max() > 3.0

    fft_freqs = np.fft.rfftfreq(data.shape[-1], d=1.0 / sfreq)
    outside = np.all(np.abs(fft_freqs[:, None] - harmonics) > 1.0, axis=1)
    spectrum = np.fft.rfft(data, axis=-1)
    assert_allclose(
        np.fft.rfft(line_only, axis=-1)[:, outside],
        spectrum[:, outside],
        rtol=0,
        atol=1e-9 * np.abs(spectrum).max(),
    )

    for freq in harmonics:
        reduction = _line_reduction_db(data, line_only, sfreq, freq)
        assert reduction > 20.0
        assert reduction == pytest.approx(
            _line_reduction_db(data, default, sfreq, freq), abs=0.5
        )


def test_zapline_line_bandwidth_in_adaptive_mode_keeps_the_segment_selection():
    """Adaptive segments select as by default; only the line band is subtracted.

    The segments' spectral checks see whole-component subtraction, so they
    remove the same number of components, and the band is applied to the
    removed signal of the whole recording, so no segment boundary leaks into
    the spectrum outside the line bands.
    """
    sfreq = 200.0
    data = _eeg_with_muscle_and_line(sfreq, (1.0,))
    params = {
        "sfreq": sfreq,
        "line_freq": 60.0,
        "adaptive": True,
        "adaptive_params": {"min_chunk_len": 20.0},
    }
    default = ZapLine(**params)
    cleaned_default = default.fit_transform(data)
    line_only = ZapLine(**params, line_bandwidth=1.0)
    cleaned = line_only.fit_transform(data)

    assert len(line_only.adaptive_results_["chunk_info"]) > 1
    assert line_only.n_removed_ == default.n_removed_

    # The segments refine the line frequency to within 0.05 Hz.
    fft_freqs = np.fft.rfftfreq(data.shape[-1], d=1.0 / sfreq)
    outside = np.abs(fft_freqs - 60.0) > 1.1
    spectrum = np.fft.rfft(data, axis=-1)
    assert_allclose(
        np.fft.rfft(cleaned, axis=-1)[:, outside],
        spectrum[:, outside],
        rtol=0,
        atol=1e-9 * np.abs(spectrum).max(),
    )
    reduction = _line_reduction_db(data, cleaned, sfreq, 60.0)
    assert reduction > 20.0
    assert reduction == pytest.approx(
        _line_reduction_db(data, cleaned_default, sfreq, 60.0), abs=0.5
    )


@pytest.mark.parametrize(
    ("line_bandwidth", "error"),
    [(0.0, ValueError), (-2.0, ValueError), (np.inf, ValueError), (True, TypeError)],
)
def test_zapline_rejects_invalid_line_bandwidth(minimal_data, line_bandwidth, error):
    """line_bandwidth must be a positive, finite number of hertz, also when set later."""
    data, sfreq = minimal_data["data"], minimal_data["sfreq"]
    model = ZapLine(sfreq=sfreq, line_freq=50.0, line_bandwidth=line_bandwidth)
    with pytest.raises(error, match="line_bandwidth"):
        model.fit(data)

    fitted = ZapLine(sfreq=sfreq, line_freq=50.0, n_select=1).fit(data)
    fitted.set_params(line_bandwidth=line_bandwidth)
    with pytest.raises(error, match="line_bandwidth"):
        fitted.transform(data)


@pytest.mark.parametrize("on, off", [(1.0, 1.0), (2.0, 8.0), (10.0, 20.0)])
@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_finds_a_line_that_is_switched_on_and_off(on, off, adaptive):
    """The wider spectrum of such a line is not taken for a brain rhythm."""
    noise, line = _noise_with_line_sources(16, [50.0], sfreq=250.0)
    times = np.arange(noise.shape[1]) / 250.0
    line *= 3 * (times % (on + off) < on)
    model = ZapLine(sfreq=250.0, line_freq=50.0, adaptive=adaptive)
    cleaned = model.fit_transform(noise + line)
    segments = model.segment_results_ or [{"n_selected": model.n_removed_}]
    assert [segment["n_selected"] for segment in segments] == [1] * len(segments)
    assert np.std(cleaned - noise) < 0.3 * np.std(line)


@pytest.mark.parametrize("width", [3.0, 5.0])
@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_keeps_a_rhythm_in_epochs_of_one_second(width, adaptive):
    """With bins of 1 Hz, the rise of the rhythm is continued to the line frequency."""
    sfreq = 200.0
    noise, line = _noise_with_line_sources(16, [50.0], sfreq=sfreq)
    rng = np.random.default_rng(2)
    freqs = np.fft.rfftfreq(noise.shape[1], 1 / sfreq)
    spectrum = rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs))
    rhythm = np.fft.irfft(spectrum * np.exp(-(((freqs - 50) / width) ** 2)))
    clean = noise + np.outer(rng.standard_normal(16), rhythm / rhythm.std())
    clean, line = (
        part.reshape(16, 60, 200).transpose(1, 0, 2) for part in (clean, 3 * line)
    )
    model = ZapLine(sfreq=sfreq, line_freq=50.0, adaptive=adaptive)

    assert_allclose(model.fit_transform(clean), clean)
    cleaned = model.fit_transform(clean + line)
    assert np.std(cleaned - clean) < 0.2 * np.std(line)


def test_zapline_auto_selection_finds_a_harmonic_on_a_single_channel():
    """Single channels are checked at the harmonics as well."""
    noise, line = _noise_with_line_sources(64, [150.0], sfreq=500.0)
    line[1:] = 0
    model = ZapLine(sfreq=500.0, line_freq=50.0).fit(noise + line)
    assert model.n_removed_ == 1


def test_zapline_auto_selection_finds_a_weak_line_in_long_recordings():
    """A peak of 2 to 4 dB is found if the spectrum is steady enough."""
    noise, line = _noise_with_line_sources(16, [50.0], duration=300.0)
    weak = 0.045 * line / np.std(line, axis=1, keepdims=True)
    ratio = _power_at(noise + weak, 50.0, 250.0) / _power_at(noise, 50.0, 250.0)
    assert ratio < 2
    assert ZapLine(sfreq=250.0, line_freq=50.0).fit(noise + weak).n_removed_ == 1
    assert ZapLine(sfreq=250.0, line_freq=50.0).fit(noise).n_removed_ == 0


def test_zapline_auto_selection_finds_a_strong_line_that_drifts():
    """The wide foot of a very strong line does not hide the line itself."""
    noise, _ = _noise_with_line_sources(8, [50.0], sfreq=250.0)
    times = np.arange(noise.shape[1]) / 250.0
    # the frequency changes by up to 0.6 Hz
    phase = 2 * np.pi * 50 * times + 60 * np.sin(2 * np.pi * 0.01 * times)
    line = np.outer(np.random.default_rng(1).standard_normal(8), 300 * np.sin(phase))
    model = ZapLine(sfreq=250.0, line_freq=50.0)
    cleaned = model.fit_transform(noise + line)
    assert model.n_removed_ >= 1
    assert np.std(cleaned - noise) < 0.05 * np.std(line)


def test_zapline_weak_lines_on_single_channels_do_not_use_up_all_components(caplog):
    """They add no more components than the scores suggest, and give a message."""
    noise, line = _noise_with_line_sources(16, [50.0], sfreq=250.0)

    def weak_line(*args, min_peak=1.0):
        return min_peak < 10

    with (
        patch("mne_denoise.zapline.core.check_channel_lines", weak_line),
        caplog.at_level("INFO", logger="mne_denoise"),
    ):
        model = ZapLine(sfreq=250.0, line_freq=50.0).fit(noise + 3 * line)
    assert model.n_removed_ == 1
    assert "a weak line is still visible" in caplog.text


def test_zapline_auto_selection_checks_the_end_of_the_recording():
    """A line in the last, incomplete window is found whatever the length."""
    noise, line = _noise_with_line_sources(8, [50.0], sfreq=200.0, duration=20.0)
    line[:, :3609] = 0
    for n_times in (3999, 4000):
        model = ZapLine(sfreq=200.0, line_freq=50.0)
        model.fit((noise + 5 * line)[:, :n_times])
        assert model.n_removed_ == 1


def test_zapline_auto_selection_ignores_offsets_between_epochs():
    """Steps between epochs that do not follow each other are not a line."""
    data = np.random.default_rng(0).standard_normal((120, 8, 50))
    data += 5 * (-1.0) ** np.arange(120)[:, np.newaxis, np.newaxis]
    assert ZapLine(sfreq=200.0, line_freq=50.0).fit(data).n_removed_ == 0


@pytest.mark.parametrize(
    "name, value",
    [
        ("adaptive_params", None),
        ("line_freq", np.int64(50)),
        ("line_freq", np.float32(50.0)),
        ("rank", np.int64(3)),
        ("n_select", None),
    ],
)
def test_zapline_accepts_numpy_numbers_and_defaults_in_set_params(name, value):
    """The same values work in set_params as in the constructor."""
    noise, line = _noise_with_line_sources(4, [50.0])
    adaptive = name not in ("rank", "n_select")
    params = {"sfreq": 250.0, "line_freq": 50.0, "adaptive": adaptive}
    expected = ZapLine(**params).set_params(rank=3 if name == "rank" else None)
    changed = ZapLine(**params).set_params(**{name: value})
    data = noise + 3 * line
    assert_allclose(changed.fit_transform(data), expected.fit_transform(data))
    if name == "rank":
        assert len(changed.eigenvalues_) == 3


def test_zapline_rejects_a_truth_value_as_component_count():
    """True does not silently mean one component."""
    data = np.random.default_rng(0).standard_normal((4, 1000))
    with pytest.raises(TypeError, match="n_select"):
        ZapLine(sfreq=250.0, line_freq=50.0, n_select=True).fit(data)


@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_removes_clear_lines_from_every_single_channel(adaptive):
    """Two channels with their own line need two components, whatever the scores."""
    sfreq = 200.0
    clean = np.random.default_rng(0).standard_normal((16, 12000))
    times = np.arange(12000) / sfreq
    line = np.zeros_like(clean)
    line[0] = 0.4 * np.sin(2 * np.pi * 50 * times)
    line[1] = 0.4 * np.cos(2 * np.pi * 50 * times)
    model = ZapLine(sfreq=sfreq, line_freq=50.0, adaptive=adaptive)
    cleaned = model.fit_transform(clean + line)
    assert model.n_removed_ == 2
    for channel in (0, 1):
        limit = 2 * _power_at(clean[channel], 50.0, sfreq)
        assert _power_at(cleaned[channel], 50.0, sfreq) < limit


def test_zapline_line_bandwidth_mask_matches_the_requested_bands():
    """Overlapping, narrow, and repeated bands select the expected bins."""
    freqs = np.fft.rfftfreq(1000, 1 / 250.0)
    wanted = np.array([50.0, 50.1, 50.0, 99.93, 124.9])
    expected = np.zeros(len(freqs), dtype=bool)
    for freq in wanted:
        band = np.abs(freqs - freq) <= 0.05
        band[np.argmin(np.abs(freqs - freq))] = True
        expected |= band
    np.testing.assert_array_equal(line_band_mask(freqs, wanted, 0.05), expected)


def test_zapline_uses_the_given_block_length():
    """nfft reaches the line-noise bias, also when it is changed later."""
    noise, line = _noise_with_line_sources(4, [50.0])
    model = ZapLine(sfreq=250.0, line_freq=50.0, nfft=300).fit(noise + line)
    assert model.bias.nfft == 300
    scores = model.eigenvalues_
    assert model.set_params(nfft=None).fit(noise + line).bias.nfft is None
    assert not np.allclose(model.eigenvalues_, scores)


@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_removes_a_clear_harmonic_whatever_the_scores(adaptive):
    """With three channels, the scores do not show that the harmonic needs two."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    times = np.arange(15000) / sfreq
    clean = rng.standard_normal((3, len(times)))
    phases = rng.uniform(0, 2 * np.pi, (3, 1))
    line = 2 * np.sin(2 * np.pi * 100 * times + phases)
    model = ZapLine(sfreq=sfreq, line_freq=50.0, adaptive=adaptive)
    cleaned = model.fit_transform(clean + line)
    assert model.n_removed_ == 2
    assert _power_at(cleaned, 100.0, sfreq) < 1.5 * _power_at(clean, 100.0, sfreq)


@pytest.mark.parametrize("n_times", [2, 3, 7])
@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_returns_data_of_a_few_samples_unchanged(n_times, adaptive):
    """Such data are too short to see a line."""
    data = np.random.default_rng(0).standard_normal((4, n_times))
    model = ZapLine(sfreq=250.0, line_freq=50.0, adaptive=adaptive)
    assert_allclose(model.fit_transform(data), data, atol=1e-12)


def _broad_line(kind, sfreq=250.0, n_channels=16, level=1.0, seed=0):
    """Return noise and a line that is broadened by quick changes."""
    rng = np.random.default_rng(seed)
    times = np.arange(int(60 * sfreq)) / sfreq
    if kind == "strength":  # it also changes its sign
        shape = np.exp(-0.5 * np.fft.rfftfreq(len(times), 1 / sfreq) ** 2)
        strength = np.fft.irfft(np.fft.rfft(rng.standard_normal(len(times))) * shape)
        source = np.sin(2 * np.pi * 50 * times) * strength / np.std(strength)
    else:  # the frequency swings by 0.5 Hz to each side
        source = np.sin(2 * np.pi * 50 * times - 25 * np.cos(2 * np.pi * 0.02 * times))
    line = level * np.outer(rng.standard_normal(n_channels), source)
    return rng.standard_normal((n_channels, len(times))), line


@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_finds_a_line_whose_frequency_wanders(adaptive):
    """Its spectrum is flat on top like that of a rhythm, but has no slopes."""
    noise, line = _broad_line("frequency")
    model = ZapLine(sfreq=250.0, line_freq=50.0, adaptive=adaptive)
    cleaned = model.fit_transform(noise + line)
    assert np.std(cleaned - noise) < 0.5 * np.std(line)


@pytest.mark.parametrize("adaptive", [False, True])
def test_zapline_warns_about_a_broad_peak_it_keeps(adaptive):
    """A line without a sharp peak looks like a rhythm: the user has to decide."""
    noise, line = _broad_line("strength")
    model = ZapLine(sfreq=250.0, line_freq=50.0, adaptive=adaptive)
    with pytest.warns(UserWarning, match="keeps a broad peak at the line frequency"):
        cleaned = model.fit_transform(noise + line)
    assert_allclose(cleaned, noise + line)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit_transform(noise)
        for n_select in (1, 12):  # a given count is the user's own decision
            model = ZapLine(sfreq=250.0, line_freq=50.0, n_select=n_select)
            model.fit_transform(noise + line)
            assert model.n_removed_ == n_select


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("n_channels, n_sources", [(1, 1), (8, 6)])
def test_zapline_warns_when_most_components_go(n_channels, n_sources, adaptive):
    """More than half of the components hold more than the line."""
    noise, line = _noise_with_line_sources(n_channels, [50.0] * n_sources)
    model = ZapLine(
        sfreq=250.0,
        line_freq=50.0,
        adaptive=adaptive,
        adaptive_params={"n_remove_params": {"max_prop": 0.9}},
    )
    with pytest.warns(UserWarning, match="ZapLine removes . of . component"):
        model.fit_transform(noise + 3 * line)
    assert model.n_removed_ > n_channels / 2


def test_zapline_keeps_a_rhythm_with_the_rest_of_a_harmonic():
    """The rhythm has a high score, but its power at the line is no line noise."""
    sfreq = 500.0
    times = np.arange(30000) / sfreq
    freqs = np.fft.rfftfreq(30000, 1 / sfreq)
    counts = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        noise = np.fft.irfft(
            np.fft.rfft(rng.standard_normal((16, 30000))) / np.sqrt(freqs + 1)
        )
        shape = np.exp(-(((freqs - 50) / 5) ** 2))
        rhythm = np.fft.irfft(np.fft.rfft(rng.standard_normal(30000)) * shape)
        noise /= noise.std()
        noise += np.outer(rng.standard_normal(16), rhythm / rhythm.std())
        line = np.sin(2 * np.pi * 50 * times) + 0.3 * np.sin(2 * np.pi * 100 * times)
        data = noise + np.outer(rng.standard_normal(16), line)
        # one channel has a weak harmonic of its own
        data[3] += 0.05 * np.sin(2 * np.pi * 100 * times + 1)
        model = ZapLine(sfreq=sfreq, line_freq=50.0).fit(data)
        assert model.auto_select() == 2
        counts.append(model.n_removed_)
    assert np.mean(counts) < 1.5


def test_zapline_removes_every_strong_source_in_two_seconds():
    """In one window, chance could explain what the first component leaves."""
    counts = []
    for seed in range(10):
        noise, line = _noise_with_line_sources(16, [50.0] * 2, duration=2.0, seed=seed)
        model = ZapLine(sfreq=250.0, line_freq=50.0).fit(noise + line)
        counts.append(model.n_removed_)
    assert np.mean(counts) > 1.8


def test_zapline_does_not_warn_about_components_cut_to_the_line_band():
    """With line_bandwidth, the other activity of the components stays."""
    noise, line = _noise_with_line_sources(1, [50.0])
    model = ZapLine(sfreq=250.0, line_freq=50.0, line_bandwidth=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit_transform(noise + 3 * line)
    assert model.n_removed_ == 1


def test_zapline_refit_forgets_the_earlier_decomposition():
    """Adaptive mode has no decomposition of its own."""
    noise, line = _noise_with_line_sources(8, [50.0])
    model = ZapLine(sfreq=250.0, line_freq=50.0)
    model.fit_transform(noise + line)
    model.set_params(adaptive=True)
    model.fit_transform(noise[:3])
    assert model._full_filters_ is None
    assert model._qa_mixing_ is None


def test_zapline_keeps_weak_rhythms_around_the_line():
    """A rhythm as strong as the background raises the spectrum by 3 dB only."""
    sfreq = 250.0
    freqs = np.fft.rfftfreq(15000, 1 / sfreq)
    found = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((16, 15000))
        shape = np.exp(-0.5 * ((freqs - 50) / 1.5) ** 2)
        rhythm = np.fft.irfft(np.fft.rfft(rng.standard_normal((3, 15000))) * shape)
        mixing = rng.standard_normal((16, 3))
        data = noise + mixing @ rhythm / np.sqrt(3)
        found += ZapLine(sfreq=sfreq, line_freq=50.0).fit(data).n_removed_ > 0
    assert found <= 1
