import tracemalloc
import warnings
from unittest.mock import patch

import mne
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import signal

from mne_denoise.dss.segmentation import FixedWindowSegmenter
from mne_denoise.zapline import ZapLine
from mne_denoise.zapline.adaptive import (
    _band_psd,
    _line_evidence,
    _LineEvidence,
    _search_spectrum,
    _spectrum,
    _window_coefs,
    apply_cleanline_notch,
    apply_hybrid_cleanup,
    check_artifact_presence,
    check_channel_lines,
    check_spectral_qa,
    detect_harmonics,
    find_fine_peak,
    find_noise_freqs,
    line_departure,
    line_share,
)


@pytest.fixture
def line_noise_data():
    """Generate synthetic data with 50 Hz line noise."""
    rng = np.random.default_rng(42)
    sfreq = 250.0
    n_channels = 4
    n_times = 2500
    times = np.arange(n_times) / sfreq
    brain = rng.normal(0, 0.5, (n_channels, n_times))
    line_noise = np.sin(2 * np.pi * 50 * times) * 2.0
    return {
        "data": brain + line_noise[np.newaxis, :],
        "sfreq": sfreq,
        "line_freq": 50.0,
        "times": times,
    }


def _power_at(data, freq, sfreq):
    """Return mean Welch power at the closest frequency bin."""
    freqs, psd = signal.welch(
        data, fs=sfreq, nperseg=min(int(sfreq), data.shape[-1]), axis=-1
    )
    index = np.argmin(np.abs(freqs - freq))
    return float(np.mean(psd[..., index]))


def _nonstationary_line_data(sfreq=250.0, duration=60.0, n_ch=4):
    """Create line noise with a spatially changing amplitude."""
    rng = np.random.default_rng(0)
    n_times = int(duration * sfreq)
    times = np.arange(n_times) / sfreq
    data = rng.standard_normal((n_ch, n_times)) * 0.1
    amplitude = np.concatenate(
        [np.full(n_times // 2, 5.0), np.full(n_times - n_times // 2, 1.0)]
    )
    data += np.sin(2 * np.pi * 50.0 * times) * amplitude
    return data, sfreq


def _frequency_drift_data():
    """Create two strong, spatially distinct line frequencies and a quiet tail."""
    rng = np.random.default_rng(42)
    sfreq = 250.0
    n_times = int(120 * sfreq)
    times = np.arange(n_times) / sfreq
    first_end = n_times // 3
    second_end = 2 * n_times // 3
    data = rng.standard_normal((4, n_times)) * 0.05
    data[:2, :first_end] += 10 * np.sin(2 * np.pi * 50.0 * times[:first_end])
    data[2:, first_end:second_end] += 10 * np.sin(
        2 * np.pi * 50.04 * times[first_end:second_end]
    )
    return data, sfreq, first_end, second_end


def test_adaptive_detects_line_frequency_and_artifact():
    """Adaptive helpers identify a line peak but not an unrelated frequency."""
    rng = np.random.default_rng(42)
    sfreq = 1000.0
    times = np.arange(10000) / sfreq
    data = rng.standard_normal((4, len(times))) * 0.1
    data += 2.0 * np.sin(2 * np.pi * 50 * times)

    frequencies = find_noise_freqs(data, sfreq, fmin=45.0, fmax=55.0)

    assert frequencies
    assert np.isclose(frequencies[0], 50.0, atol=1.0)
    assert check_artifact_presence(data, sfreq, target_freq=50.0)
    assert not check_artifact_presence(data, sfreq, target_freq=60.0)

    # the same decisions for data in other units, e.g. MEG in tesla
    meg = data * 1e-12
    assert find_noise_freqs(meg, sfreq, fmin=45.0, fmax=55.0) == frequencies
    assert check_artifact_presence(meg, sfreq, target_freq=50.0)
    assert find_fine_peak(meg, sfreq, 50.0) == find_fine_peak(data, sfreq, 50.0)
    assert check_spectral_qa(meg, sfreq, 50.0) == check_spectral_qa(data, sfreq, 50.0)


def test_adaptive_tracks_frequency_drift_and_preserves_quiet_tail():
    """Adaptive cleaning follows segment-specific targets and leaves quiet data usable."""
    data, sfreq, first_end, second_end = _frequency_drift_data()
    zap = ZapLine(
        sfreq=sfreq,
        line_freq=None,
        adaptive=True,
        adaptive_params={
            "fmin": 49.0,
            "fmax": 51.0,
            "min_chunk_len": 10.0,
            "n_remove_params": {"sigma": 3.0},
            "qa_params": {"max_sigma": 4.0},
        },
    )

    cleaned = zap.fit_transform(data)
    chunks = zap.adaptive_results_["chunk_info"]
    active = [chunk for chunk in chunks if chunk["artifact_present"]]
    early = [chunk for chunk in active if chunk["start"] < first_end]
    shifted = [chunk for chunk in active if first_end <= chunk["start"] < second_end]

    assert early and shifted
    assert np.isclose(
        np.median([chunk["fine_freq"] for chunk in early]), 50.0, atol=0.03
    )
    assert np.isclose(
        np.median([chunk["fine_freq"] for chunk in shifted]), 50.04, atol=0.04
    )
    assert (
        _power_at(cleaned[:, :first_end], 50.0, sfreq)
        < _power_at(data[:, :first_end], 50.0, sfreq) * 0.1
    )
    assert (
        _power_at(cleaned[:, first_end:second_end], 50.04, sfreq)
        < _power_at(data[:, first_end:second_end], 50.04, sfreq) * 0.1
    )
    assert np.isclose(
        np.var(cleaned[:, second_end:]), np.var(data[:, second_end:]), rtol=0.5
    )


def test_cleanline_notch_suppresses_target_and_preserves_other_signal(line_noise_data):
    """The notch fallback removes target power without damaging alpha power."""
    data = line_noise_data["data"].copy()
    sfreq = line_noise_data["sfreq"]
    data[0] += np.sin(2 * np.pi * 10.0 * line_noise_data["times"])

    cleaned = apply_cleanline_notch(data, sfreq=sfreq, freq=50.0)

    assert _power_at(cleaned, 50.0, sfreq) < _power_at(data, 50.0, sfreq) * 0.1
    assert _power_at(cleaned[:1], 10.0, sfreq) / _power_at(data[:1], 10.0, sfreq) > 0.8


def test_cleanline_notch_handles_nyquist_and_invalid_bandwidth():
    """Notch construction remains bounded at Nyquist and invalid edges."""
    rng = np.random.default_rng(42)
    data = rng.standard_normal((4, 1000))
    sfreq = 100.0

    near_nyquist = apply_cleanline_notch(data, sfreq=sfreq, freq=49.0, bandwidth=0.5)
    invalid_bandwidth = apply_cleanline_notch(
        data, sfreq=sfreq, freq=49.9, bandwidth=10.0
    )
    collapsed_band = apply_cleanline_notch(
        data, sfreq=sfreq, freq=49.99, bandwidth=0.001
    )

    assert near_nyquist.shape == data.shape
    assert np.isfinite(near_nyquist).all()
    assert invalid_bandwidth.shape == data.shape
    assert np.isfinite(invalid_bandwidth).all()
    assert_allclose(collapsed_band, data)


def test_hybrid_cleanup_suppresses_target(line_noise_data):
    """Hybrid cleanup reduces line power when a notch is safe to apply."""
    data = line_noise_data["data"]
    sfreq = line_noise_data["sfreq"]

    cleaned = apply_hybrid_cleanup(data, sfreq=sfreq, freq=50.0)

    assert cleaned.shape == data.shape
    assert _power_at(cleaned, 50.0, sfreq) < _power_at(data, 50.0, sfreq)


def test_hybrid_cleanup_falls_back_for_short_or_overcleaned_data():
    """Hybrid cleanup retains data when QA cannot justify the fallback."""
    rng = np.random.default_rng(42)
    data = np.sin(2 * np.pi * 50 * np.arange(1000) / 1000.0)[None, :]

    for scale in (1.0, 1e-24):  # also with PSDs of MEG data in tesla
        with patch("mne_denoise.zapline.adaptive.welch") as mock_welch:
            freqs = np.linspace(0, 100, 100)
            mock_welch.side_effect = [
                (freqs, np.full((1, 100), scale)),
                (freqs, np.full((1, 100), 1e-10 * scale)),
            ]
            cleaned = apply_hybrid_cleanup(data, sfreq=1000.0, freq=50.0)
        assert_allclose(cleaned, data)

    short = rng.standard_normal((4, 100))
    short_cleaned = apply_hybrid_cleanup(short, sfreq=100.0, freq=25.0)

    assert short_cleaned.shape == short.shape


def test_frequency_detection_handles_empty_and_small_windows():
    """Frequency detection handles empty search bands and insufficient windows."""
    rng = np.random.default_rng(42)
    empty_band = rng.standard_normal((4, 1024))
    small_window = rng.standard_normal((4, 1024))

    assert find_noise_freqs(empty_band, 250.0, fmin=200.0, fmax=250.0) == []
    assert isinstance(
        find_noise_freqs(
            small_window,
            256.0,
            fmin=50.0,
            fmax=51.0,
            window_length=0.1,
        ),
        list,
    )


def test_fine_peak_finds_the_welch_maximum_or_falls_back():
    """Fine target estimation finds the Welch peak, or falls back when unusable."""
    rng = np.random.default_rng(42)
    data = rng.standard_normal((4, 1000))

    assert find_fine_peak(data, 250.0, coarse_freq=200.0, search_width=0.05) == 200.0

    sfreq = 250.0
    times = np.arange(int(60 * sfreq)) / sfreq
    data = rng.standard_normal((8, times.size)) + 3 * np.sin(2 * np.pi * 50.03 * times)
    freqs, psd = signal.welch(
        data, fs=sfreq, nperseg=int(4 * sfreq), nfft=int(sfreq / 0.01), axis=-1
    )
    band = np.abs(freqs - 50.0) <= 0.05
    expected = freqs[band][np.argmax(np.mean(10 * np.log10(psd[:, band]), axis=0))]
    fine = find_fine_peak(data, sfreq, coarse_freq=50.0)
    assert fine == pytest.approx(expected, abs=1e-9)
    assert abs(fine - 50.03) < 0.006


def test_fine_peak_memory_does_not_grow_with_the_recording():
    """A recording with many bins in the search range needs little memory."""
    sfreq = 100.0
    times = np.arange(int(700 * sfreq)) / sfreq
    data = np.random.default_rng(0).standard_normal((8, times.size))
    data += np.sin(2 * np.pi * 10.03 * times)

    tracemalloc.start()
    fine = find_fine_peak(data, sfreq, coarse_freq=10.0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert fine == pytest.approx(10.03, abs=0.005)
    assert peak < 5 * data.nbytes


def test_harmonic_detection_respects_presence_and_nyquist():
    """Harmonic detection finds real harmonics and stops before Nyquist."""
    rng = np.random.default_rng(42)
    sfreq = 500.0
    times = np.arange(5000) / sfreq
    data = rng.normal(0, 0.1, (4, len(times)))
    data += 10.0 * np.sin(2 * np.pi * 50 * times)
    data += 8.0 * np.sin(2 * np.pi * 100 * times)

    harmonics = detect_harmonics(data, sfreq, fundamental=50.0, max_harmonics=3)
    none = detect_harmonics(
        rng.normal(0, 1, (4, 5000)), sfreq, fundamental=50.0, max_harmonics=3
    )
    near_nyquist = detect_harmonics(
        rng.normal(0, 1, (4, 1024)),
        250.0,
        fundamental=60.0,
        max_harmonics=5,
    )

    assert any(np.isclose(harmonics, 100.0))
    assert detect_harmonics(data * 1e-12, sfreq, 50.0, max_harmonics=3) == harmonics
    assert none == []
    assert all(harmonic < 125.0 for harmonic in near_nyquist)


def test_spectral_qa_returns_ok_for_insufficient_data():
    """Spectral QA does not reject a segment with too little data."""
    data = np.random.default_rng(42).standard_normal((4, 50))

    assert check_spectral_qa(data, 100.0, target_freq=50.0) == "ok"


@pytest.mark.parametrize("line_freq", [50.0, 50.06, 50.1, 50.125])
def test_spectral_qa_finds_a_line_between_two_bins(line_freq):
    """A remaining line is reported wherever it falls between the 0.25 Hz bins."""
    rng = np.random.default_rng(0)
    sfreq = 250.0
    times = np.arange(int(60 * sfreq)) / sfreq
    data = rng.standard_normal((4, len(times)))
    data += np.sin(2 * np.pi * line_freq * times)

    assert check_spectral_qa(data, sfreq, line_freq) == "weak"


def test_artifact_presence_ignores_chance_peaks():
    """Peaks below 1 dB in a flat spectrum are not taken for a line."""
    sfreq = 250.0
    times = np.arange(int(120 * sfreq)) / sfreq
    found = []
    for seed in range(40):
        noise = np.random.default_rng(seed).standard_normal((32, len(times)))
        found.append(check_artifact_presence(noise, sfreq, 50.0))
        line = 0.1 * np.sin(2 * np.pi * 50.0 * times)
        assert check_artifact_presence(noise + line, sfreq, 50.0)
    assert not any(found)


def test_adaptive_segments_cover_recording_and_report_line_targets():
    """Adaptive chunks tile the recording and expose ZapLine diagnostics."""
    data, sfreq = _nonstationary_line_data()
    zap = ZapLine(
        sfreq=sfreq,
        line_freq=50.0,
        adaptive=True,
        adaptive_params={"min_chunk_len": 20.0},
    )

    cleaned = zap.fit_transform(data)
    results = zap.segment_results_
    assert len(results) > 1
    assert results[0]["start"] == 0
    assert results[-1]["end"] == data.shape[1]
    assert all(
        left["end"] == right["start"] for left, right in zip(results, results[1:])
    )
    assert all(
        "fine_freq" in result and "artifact_present" in result for result in results
    )
    assert all(48.0 <= result["fine_freq"] <= 52.0 for result in results)
    assert zap.adaptive_results_["line_freq"] == 50.0
    assert cleaned.shape == data.shape


def test_adaptive_progress_reports_one_frequency_event_for_many_segments():
    """A single target frequency emits one outer event over all segments."""
    data, sfreq = _nonstationary_line_data()
    zap = ZapLine(
        sfreq=sfreq,
        line_freq=50.0,
        adaptive=True,
        adaptive_params={"min_chunk_len": 20.0},
    )
    events = []

    zap.fit_transform(data, callback=events.append)

    assert len(zap.segment_results_) > 1
    assert [(event.current, event.total, event.metric) for event in events] == [
        (1, 1, 50.0)
    ]


def test_adaptive_progress_reports_harmonic_frequency_events():
    """Frequency progress includes each ZapLine harmonic target."""
    sfreq = 500.0
    times = np.arange(5000) / sfreq
    data = np.random.default_rng(0).standard_normal((4, len(times))) * 0.1
    data += 3.0 * np.sin(2 * np.pi * 50.0 * times)
    data += 1.5 * np.sin(2 * np.pi * 100.0 * times)
    zap = ZapLine(
        sfreq=sfreq,
        line_freq=50.0,
        adaptive=True,
        adaptive_params={
            "process_harmonics": True,
            "max_harmonics": 2,
            "min_chunk_len": 10.0,
        },
    )
    events = []

    with patch("mne_denoise.zapline.core.detect_harmonics", return_value=[100.0]):
        cleaned = zap.fit_transform(data, callback=events.append)

    assert [(event.current, event.total, event.metric) for event in events] == [
        (1, 2, 50.0),
        (2, 2, 100.0),
    ]
    assert _power_at(cleaned, 50.0, sfreq) < _power_at(data, 50.0, sfreq) * 0.5
    assert _power_at(cleaned, 100.0, sfreq) < _power_at(data, 100.0, sfreq) * 0.5


def test_adaptive_crossfade_smooths_segment_boundaries():
    """Crossfade reduces discontinuities between adaptive segment outputs."""
    data, sfreq = _nonstationary_line_data()
    params = {"min_chunk_len": 20.0}

    hard = ZapLine(
        sfreq=sfreq, line_freq=50.0, adaptive=True, adaptive_params=params
    ).fit_transform(data)
    faded = ZapLine(
        sfreq=sfreq,
        line_freq=50.0,
        adaptive=True,
        crossfade=1.0,
        adaptive_params=params,
    ).fit_transform(data)

    assert faded.shape == data.shape
    assert np.max(np.abs(np.diff(faded, axis=1))) <= np.max(
        np.abs(np.diff(hard, axis=1))
    )


def test_adaptive_target_frequency_resets_after_success_and_interruption():
    """The per-frequency marker is cleared after normal and interrupted runs."""
    data, sfreq = _nonstationary_line_data(duration=40.0)
    kwargs = {
        "sfreq": sfreq,
        "line_freq": 50.0,
        "adaptive": True,
        "adaptive_params": {"min_chunk_len": 10.0},
    }

    completed = ZapLine(**kwargs)
    completed.fit_transform(data)
    assert completed._target_freq_ is None

    interrupted = ZapLine(**kwargs)

    def callback(_event):
        raise RuntimeError("ZapLine callback failed")

    with pytest.raises(RuntimeError):
        interrupted.fit_transform(data, callback=callback)
    assert interrupted._target_freq_ is None


def test_adaptive_warns_on_sfreq_mismatch():
    """Adaptive MNE input warns when its sampling rate differs from init."""
    sfreq_init, sfreq_data = 500.0, 250.0
    n_times = int(20 * sfreq_data)
    times = np.arange(n_times) / sfreq_data
    data = np.random.default_rng(0).standard_normal((4, n_times)) * 0.3
    data += np.sin(2 * np.pi * 50.0 * times) * 3.0
    raw = mne.io.RawArray(data, mne.create_info(4, sfreq_data, "eeg"), verbose=False)
    zap = ZapLine(
        sfreq=sfreq_init,
        line_freq=50.0,
        adaptive=True,
        adaptive_params={"min_chunk_len": 5.0},
    )

    with pytest.warns(UserWarning, match="differs from init sfreq"):
        zap.fit_transform(raw)


def test_adaptive_no_detected_frequencies_is_passthrough():
    """When no line frequency is detected, adaptive mode is a no-op."""
    data = np.random.default_rng(0).standard_normal((4, 5000)) * 0.1
    zap = ZapLine(sfreq=250.0, line_freq=None, adaptive=True)

    with patch("mne_denoise.zapline.core.find_noise_freqs", return_value=[]):
        cleaned = zap.fit_transform(data)

    assert_allclose(cleaned, data)
    assert zap.n_removed_ == 0


def _mixed_sensor_line_raw(sfreq=250.0, duration=30.0, seed=0):
    """Raw with mixed sensor units and shared line noise."""
    rng = np.random.default_rng(seed)
    n_times = int(duration * sfreq)
    times = np.arange(n_times) / sfreq
    ch_types = ["mag"] * 4 + ["grad"] * 4 + ["eeg"] * 4
    scales = np.array([1e-12] * 4 + [1e-11] * 4 + [1e-5] * 4)
    mixing = rng.standard_normal(len(ch_types))
    line = np.sin(2 * np.pi * 50.0 * times)
    data = (
        np.outer(mixing, line) * 3.0 + rng.standard_normal((len(ch_types), n_times))
    ) * scales[:, None]
    info = mne.create_info([f"C{i}" for i in range(len(ch_types))], sfreq, ch_types)
    return mne.io.RawArray(data, info, verbose=False)


def test_adaptive_whitening_returns_sensor_space():
    """Adaptive whitening cleans mixed units and reconstructs sensor units."""
    raw = _mixed_sensor_line_raw()
    zap = ZapLine(
        sfreq=raw.info["sfreq"],
        line_freq=50.0,
        adaptive=True,
        whiten=True,
        adaptive_params={"min_chunk_len": 10.0},
    )

    cleaned = zap.fit_transform(raw)
    data = raw.get_data()

    assert cleaned.get_data().shape == data.shape
    for picks in (slice(0, 4), slice(4, 8), slice(8, 12)):
        ratio = np.std(cleaned.get_data()[picks]) / np.std(data[picks])
        assert 0.1 < ratio < 10.0
    assert zap.adaptive_results_["removed"].shape == data.shape


def test_adaptive_keeps_estimator_settings_with_a_minimum_component_count():
    """Segments honor settings such as n_harmonics when min_remove applies."""
    rng = np.random.default_rng(0)
    sfreq = 500.0
    times = np.arange(int(90 * sfreq)) / sfreq
    data = rng.standard_normal((16, times.size))
    data += np.outer(rng.standard_normal(16), 5 * np.sin(2 * np.pi * 50 * times))
    data += np.outer(rng.standard_normal(16), 5 * np.sin(2 * np.pi * 100 * times + 1))

    cleaned = ZapLine(
        sfreq=sfreq,
        line_freq=50.0,
        n_harmonics=1,
        adaptive=True,
        adaptive_params={"n_remove_params": {"min_remove": 3}},
    ).fit_transform(data)

    assert _power_at(cleaned, 50.0, sfreq) < 0.01 * _power_at(data, 50.0, sfreq)
    assert _power_at(cleaned, 100.0, sfreq) > 0.9 * _power_at(data, 100.0, sfreq)


@pytest.mark.parametrize("n_channels, seed", [(8, 12), (10, 23)])
def test_adaptive_removes_every_source_with_few_channels(n_channels, seed):
    """A slight dip after three components does not bring one source back."""
    rng = np.random.default_rng(seed)
    sfreq = 200.0
    times = np.arange(int(60 * sfreq)) / sfreq
    clean = rng.standard_normal((n_channels, len(times)))
    phases = rng.uniform(0, 2 * np.pi, (3, 1))
    depth = 0.3 * np.sin(2 * np.pi * rng.uniform(0.02, 0.1, (3, 1)) * times)
    sources = np.sin(2 * np.pi * 50.0 * times + phases) * (1 + depth)
    line = 2 * rng.standard_normal((n_channels, 3)) @ sources

    cleaned = ZapLine(sfreq=sfreq, line_freq=50.0, adaptive=True).fit_transform(
        clean + line
    )

    assert _power_at(cleaned, 50.0, sfreq) < 2 * _power_at(clean, 50.0, sfreq)


def test_adaptive_accepts_noise_covariance():
    """Whitening with a noise covariance works per segment."""
    raw = _mixed_sensor_line_raw()
    cov = mne.compute_raw_covariance(raw, verbose="ERROR")
    zap = ZapLine(
        sfreq=raw.info["sfreq"],
        line_freq=50.0,
        adaptive=True,
        whiten=True,
        noise_cov=cov,
        adaptive_params={"min_chunk_len": 10.0},
    )

    cleaned = zap.fit_transform(raw).get_data()

    sfreq = raw.info["sfreq"]
    assert _power_at(cleaned, 50.0, sfreq) < 0.1 * _power_at(
        raw.get_data(), 50.0, sfreq
    )

    # The covariance is used: one segment gives the result of standard mode. Without
    # a rank, DSS would give the same result for every covariance.
    params = {"sfreq": sfreq, "line_freq": 50.0, "whiten": True, "rank": 4}
    one_segment = FixedWindowSegmenter(sfreq, 100.0)
    results = {}
    for name, noise_cov in (("given", cov), ("changed", cov.copy())):
        noise_cov["data"][:4, :4] *= 1.0 if name == "given" else 100.0
        standard = ZapLine(**params, noise_cov=noise_cov).fit_transform(raw)
        adaptive = ZapLine(
            **params, noise_cov=noise_cov, adaptive=True, segmenter=one_segment
        ).fit_transform(raw)
        for sensors in (slice(0, 4), slice(4, 8), slice(8, 12)):
            expected = standard.get_data()[sensors]
            # the refined line frequency differs a little from 50 Hz
            assert_allclose(
                adaptive.get_data()[sensors], expected, atol=0.01 * expected.std()
            )
        results[name] = standard.get_data()
    difference = np.std(results["given"] - results["changed"], axis=1)
    assert np.max(difference / np.std(results["given"], axis=1)) > 0.02


def test_adaptive_uses_the_given_segmenter():
    """A user-supplied segmenter sets the segments."""
    data, sfreq = _nonstationary_line_data()
    zap = ZapLine(
        sfreq=sfreq,
        line_freq=50.0,
        adaptive=True,
        segmenter=FixedWindowSegmenter(sfreq, window_len=20.0),
    )
    zap.fit_transform(data)

    starts = [chunk["start"] / sfreq for chunk in zap.adaptive_results_["chunk_info"]]
    assert starts == [0.0, 20.0, 40.0]


@pytest.mark.parametrize("min_chunk_len", [10.0, 30.0])
def test_adaptive_accepts_a_flat_part(min_chunk_len):
    """A part of the recording without any signal is returned as it is."""
    rng = np.random.default_rng(0)
    sfreq = 250.0
    clean = rng.standard_normal((8, int(120 * sfreq)))
    line = np.sin(2 * np.pi * 50.0 * np.arange(clean.shape[1]) / sfreq)
    line = np.outer(rng.standard_normal(8), 2 * line)
    clean[:, 15000:] = line[:, 15000:] = 0

    cleaned = ZapLine(
        sfreq=sfreq,
        line_freq=50.0,
        adaptive=True,
        adaptive_params={"min_chunk_len": min_chunk_len},
    ).fit_transform(clean + line)

    assert np.max(np.abs(cleaned[:, 15300:])) < 1e-9
    assert np.std(cleaned - clean) < 0.3 * np.std(line)


@pytest.mark.parametrize("sfreq, line_freq", [(125.0, 60.0), (110.0, 50.0)])
def test_adaptive_works_close_to_nyquist(sfreq, line_freq):
    """A line less than 3 Hz below the Nyquist frequency can be removed."""
    rng = np.random.default_rng(0)
    clean = rng.standard_normal((8, int(60 * sfreq)))
    line = np.sin(2 * np.pi * line_freq * np.arange(clean.shape[1]) / sfreq)
    line = np.outer(rng.standard_normal(8), 2 * line)
    cleaned = ZapLine(sfreq=sfreq, line_freq=line_freq, adaptive=True).fit_transform(
        clean + line
    )
    assert np.std(cleaned - clean) < 0.2 * np.std(line)


def test_adaptive_leaves_clean_data_unchanged():
    """White noise is returned as it is, for short and for long recordings."""
    for seed in range(5):
        for n_times in (20, 1000, 12000):
            data = np.random.default_rng(seed).standard_normal((8, n_times))
            model = ZapLine(sfreq=250.0, line_freq=50.0, adaptive=True)
            np.testing.assert_array_equal(model.fit_transform(data), data)


def test_adaptive_warns_about_unknown_parameter_names():
    """A misspelled name is reported instead of being ignored silently."""
    data = np.random.default_rng(0).standard_normal((4, 2000))
    params = {"min_chunk": 10.0, "qa_params": {"maxsigma": 3.0}}
    with pytest.warns(UserWarning, match="unknown adaptive_params") as record:
        ZapLine(
            sfreq=250.0, line_freq=50.0, adaptive=True, adaptive_params=params
        ).fit_transform(data)
    assert len(record) == 2


def test_line_checks_accept_a_spectrum_in_place_of_data():
    """One spectrum serves several checks and gives the same answers as the data."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    data = rng.standard_normal((6, 5000))
    data[0] += np.sin(2 * np.pi * 50.0 * np.arange(5000) / sfreq)
    freqs, psd = signal.welch(data, sfreq, nperseg=1000)

    for targets in ([50.0], [25.0, 50.0, 75.0, 100.0]):  # few and many bins
        spectrum = _spectrum(data, sfreq, targets)
        expected = psd[:, np.isin(freqs, spectrum.freqs)]
        assert_allclose(np.mean(np.abs(spectrum.coefs) ** 2, axis=0), expected)
        assert check_channel_lines(spectrum, sfreq, targets)
        assert check_channel_lines(data, sfreq, targets)
        assert_allclose(
            line_departure(spectrum, sfreq, 50.0), line_departure(data, sfreq, 50.0)
        )


def test_adaptive_treats_epochs_separately_in_every_segment():
    """Epochs with random line phases are cleaned alike in one and in more segments."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    times = np.arange(125) / sfreq
    phases = rng.uniform(0, 2 * np.pi, (240, 1))
    source = np.sin(2 * np.pi * 50.0 * times + phases)
    line = source[:, np.newaxis] * 3 * rng.standard_normal((8, 1))
    clean = rng.standard_normal((240, 8, 125))
    # borders of segments that are not borders of epochs
    for window in (120.0, 50.3, 20.1):
        cleaned = ZapLine(
            sfreq=sfreq,
            line_freq=50.0,
            adaptive=True,
            segmenter=FixedWindowSegmenter(sfreq, window),
        ).fit_transform(clean + line)
        assert np.std(cleaned - clean) < 0.12 * np.std(line)


def test_spectral_qa_accepts_peaks_that_occur_by_chance():
    """The check asks for more components only when there is a visible line."""
    rng = np.random.default_rng(0)
    times = np.arange(2500) / 250
    for _ in range(200):
        # one source on all channels, so that the channel mean is not steadier
        data = np.outer(rng.standard_normal(4), rng.standard_normal(2500))
        assert check_spectral_qa(data, 250.0, 50.0) != "weak"
    data += 0.5 * np.sin(2 * np.pi * 50 * times)
    assert check_spectral_qa(data, 250.0, 50.0) == "weak"


def test_hybrid_cleanup_accepts_very_short_fragments():
    """A few samples at the border of a segment do not stop the cleaning."""
    data = np.random.default_rng(0).standard_normal((3, 12))
    assert apply_hybrid_cleanup(data, sfreq=250.0, freq=50.0).shape == data.shape
    assert apply_cleanline_notch(data, sfreq=250.0, freq=50.0).shape == data.shape


def _epochs_with_opposite_phases():
    """Return clean epochs and a line whose sign changes from epoch to epoch."""
    sfreq = 200.0
    clean = np.random.default_rng(0).standard_normal((120, 8, 200))
    source = np.sin(2 * np.pi * 50.0 * np.arange(200) / sfreq + 0.5)
    signs = (-1.0) ** np.arange(120)[:, np.newaxis, np.newaxis]
    return clean, 2 * signs * source, sfreq


def test_adaptive_finds_the_line_frequency_in_separate_epochs():
    """Line phases that differ between epochs do not hide the frequency."""
    clean, line, sfreq = _epochs_with_opposite_phases()
    model = ZapLine(sfreq=sfreq, line_freq=None, adaptive=True)
    cleaned = model.fit_transform(clean + line)
    assert model.adaptive_results_["line_freqs"] == (50.0,)
    assert np.std(cleaned - clean) < 0.3 * np.std(line)


def test_adaptive_cleans_every_frequency_once():
    """A harmonic of one frequency that was found itself is not cleaned twice."""
    sfreq = 250.0
    times = np.arange(int(60 * sfreq)) / sfreq
    data = np.random.default_rng(0).standard_normal((8, len(times)))
    data += 2 * np.sin(2 * np.pi * 30 * times) + 2 * np.sin(2 * np.pi * 60 * times)
    params = {"process_harmonics": True, "max_harmonics": 2}
    model = ZapLine(sfreq=sfreq, line_freq=None, adaptive=True, adaptive_params=params)
    model.fit_transform(data)
    assert_allclose(model.adaptive_results_["line_freqs"], (30.0, 60.0), atol=0.1)


@pytest.mark.parametrize("min_remove", [1, 3, 5])
def test_adaptive_removes_at_least_the_requested_number(min_remove):
    """The minimum also holds after a segment was found to be cleaned too much."""
    data, sfreq = _nonstationary_line_data(n_ch=6)
    params = {"n_remove_params": {"min_remove": min_remove}}
    model = ZapLine(sfreq=sfreq, line_freq=50.0, adaptive=True, adaptive_params=params)
    model.fit_transform(data)
    assert all(seg["n_selected"] >= min_remove for seg in model.segment_results_)


def test_adaptive_removes_a_source_that_is_left_on_one_channel():
    """The cap on the count does not leave a line on a single channel."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    times = np.arange(int(60 * sfreq)) / sfreq
    clean = rng.standard_normal((16, len(times)))
    line = np.zeros_like(clean)
    line += np.outer(rng.standard_normal(16), 3 * np.sin(2 * np.pi * 50 * times))
    line[3] += 2 * np.cos(2 * np.pi * 50 * times) * (1 + 0.5 * np.sin(times))
    # a cap of one component
    params = {"n_remove_params": {"max_prop": 0.07}}
    model = ZapLine(sfreq=sfreq, line_freq=50.0, adaptive=True, adaptive_params=params)
    cleaned = model.fit_transform(clean + line)
    assert not check_channel_lines(cleaned, sfreq, [50.0])
    assert {seg["qa_status"] for seg in model.segment_results_} <= {"ok", "strong"}


def test_adaptive_forgets_the_results_of_an_earlier_fit():
    """Another fit with fewer channels and no line starts from nothing."""
    data, sfreq = _nonstationary_line_data(n_ch=8)
    clean = np.random.default_rng(1).standard_normal((3, data.shape[1]))
    model = ZapLine(sfreq=sfreq, line_freq=50.0, adaptive=True)
    model.fit_transform(data)
    assert model.n_removed_ >= 1
    np.testing.assert_array_equal(model.fit_transform(clean), clean)
    assert model.n_removed_ == 0

    model.set_params(adaptive=False).fit(data)
    assert model.adaptive_results_ is None
    assert model.segment_results_ is None


def test_channel_check_ignores_peaks_below_one_db():
    """A tiny peak in a long recording is significant, but not worth a component."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    data = rng.standard_normal((1, int(7200 * sfreq)))
    line = np.sin(2 * np.pi * 50.0 * np.arange(data.shape[1]) / sfreq)
    # about 0.6 dB in the bins of 0.25 Hz
    assert check_channel_lines(data + 0.03 * line, sfreq, [50.0], min_peak=0.0)
    assert not check_channel_lines(data + 0.03 * line, sfreq, [50.0])
    assert check_channel_lines(data + 0.05 * line, sfreq, [50.0])


def test_presence_ignores_peaks_below_one_db():
    """With many channels and a long recording, tiny peaks become significant."""
    sfreq = 250.0
    data = np.random.default_rng(0).standard_normal((32, int(600 * sfreq)))
    line = np.sin(2 * np.pi * 50.0 * np.arange(data.shape[1]) / sfreq)
    assert not check_artifact_presence(data + 0.03 * line, sfreq, 50.0)
    assert check_spectral_qa(data + 0.03 * line, sfreq, 50.0) == "ok"
    assert check_artifact_presence(data + 0.06 * line, sfreq, 50.0)
    assert check_spectral_qa(data + 0.06 * line, sfreq, 50.0) == "weak"


@pytest.mark.parametrize("shape", [(8, 400), (4, 1000), (64, 2000)])
def test_line_checks_rarely_find_a_line_by_chance(shape):
    """alpha is an upper limit for false detections, also with few windows."""
    rng = np.random.default_rng(0)
    in_mean, on_channels = [], []
    for _ in range(300):
        spectrum = _spectrum(rng.standard_normal(shape), 200.0, [25.0, 50.0, 75.0])
        in_mean.append(check_artifact_presence(spectrum, 200.0, 50.0, alpha=0.05))
        on_channels.append(
            check_channel_lines(
                spectrum, 200.0, [25.0, 50.0, 75.0], alpha=0.05, min_peak=0.0
            )
        )
    assert np.mean(in_mean) < 0.08
    assert np.mean(on_channels) < 0.08


def test_presence_uses_that_many_channels_make_the_mean_steady():
    """A short recording with many channels shows a line of a few dB."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    line = 0.065 * np.sin(2 * np.pi * 50.0 * np.arange(2500) / sfreq)
    many, few = [], []
    for _ in range(30):
        data = rng.standard_normal((64, 2500)) + line
        many.append(check_artifact_presence(data, sfreq, 50.0))
        few.append(check_artifact_presence(data[:1], sfreq, 50.0))
    assert np.mean(many) > 0.9
    assert np.mean(few) < 0.2


def test_presence_finds_a_line_in_many_short_epochs():
    """With few frequency bins, the number of epochs shows how steady a peak is."""
    sfreq = 200.0
    rng = np.random.default_rng(0)
    line = 0.3 * np.sin(2 * np.pi * 50.0 * np.arange(50) / sfreq + 0.5)
    for _ in range(20):
        data = rng.standard_normal((200, 4, 50))
        assert not check_artifact_presence(data, sfreq, 50.0)
        assert check_artifact_presence(data + line, sfreq, 50.0)


def _line_with_many_sources():
    """Return clean data and a line with twelve sources."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    times = np.arange(int(60 * sfreq)) / sfreq
    clean = rng.standard_normal((32, len(times)))
    depth = 0.5 * np.sin(2 * np.pi * np.outer(0.05 + 0.03 * np.arange(12), times))
    phases = rng.uniform(0, 2 * np.pi, (12, 1))
    sources = np.sin(2 * np.pi * 50.0 * times + phases) * (1 + depth)
    return clean, 3 * rng.standard_normal((32, 12)) @ sources, sfreq


def test_adaptive_limits_the_components_and_uses_the_notch_for_the_rest():
    """max_prop bounds the count, and hybrid_fallback removes the line that is left."""
    clean, line, sfreq = _line_with_many_sources()
    power = {}
    for hybrid in (False, True):
        params = {"n_remove_params": {"max_prop": 0.1}, "hybrid_fallback": hybrid}
        model = ZapLine(
            sfreq=sfreq, line_freq=50.0, adaptive=True, adaptive_params=params
        )
        cleaned = model.fit_transform(clean + line)
        for segment in model.segment_results_:
            assert 3 <= segment["n_selected"] < 12
            assert segment["qa_status"] == "weak"
        power[hybrid] = _power_at(cleaned, 50.0, sfreq)
    assert power[True] < 0.7 * power[False]


def test_adaptive_uses_the_refined_line_frequency():
    """Each segment is cleaned at the frequency found within 0.05 Hz."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    times = np.arange(int(60 * sfreq)) / sfreq
    clean = rng.standard_normal((16, len(times)))
    line = np.outer(rng.standard_normal(16), 20 * np.sin(2 * np.pi * 50.04 * times))
    model = ZapLine(
        sfreq=sfreq,
        line_freq=50.0,
        adaptive=True,
        segmenter=FixedWindowSegmenter(sfreq, 60.0),
    )
    cleaned = model.fit_transform(clean + line)
    fine_freq = model.segment_results_[0]["fine_freq"]
    assert abs(fine_freq - 50.04) < 0.011
    expected = ZapLine(sfreq=sfreq, line_freq=fine_freq).fit_transform(clean + line)
    assert_allclose(cleaned, expected, atol=1e-9)


def test_adaptive_uses_the_notch_only_where_a_line_is_left():
    """hybrid_fallback changes nothing when the components remove the line."""
    data, sfreq = _nonstationary_line_data(n_ch=8)
    cleaned = [
        ZapLine(
            sfreq=sfreq,
            line_freq=50.0,
            adaptive=True,
            adaptive_params={"hybrid_fallback": hybrid},
        ).fit_transform(data)
        for hybrid in (False, True)
    ]
    assert_allclose(cleaned[1], cleaned[0])


def test_adaptive_keeps_the_count_with_the_flattest_spectrum():
    """If no count passes the check, the best one is used and not the last one."""
    data, sfreq = _nonstationary_line_data(n_ch=8)
    with (
        patch("mne_denoise.zapline.core.check_spectral_qa", return_value="weak"),
        patch(
            "mne_denoise.zapline.core.line_departure",
            side_effect=[3.0, 1.0, 2.0, 5.0, 4.0],
        ),
    ):
        model = ZapLine(
            sfreq=sfreq,
            line_freq=50.0,
            adaptive=True,
            segmenter=FixedWindowSegmenter(sfreq, 60.0),
        )
        model.fit_transform(data)
    assert model.segment_results_[0]["n_selected"] == 2


@pytest.mark.parametrize("n_bins", [4, 126])
def test_window_coefs_have_the_scale_of_welch(n_bins):
    """Their mean power is the Welch PSD, also at 0 Hz and at the Nyquist frequency."""
    data = np.random.default_rng(0).standard_normal((3, 1125)) + 1
    _, psd = signal.welch(data, 250.0, nperseg=250)
    bins = np.linspace(0, 125, n_bins).astype(int)
    coefs = np.array(list(_window_coefs(data, 250.0, 250, 250, bins)))
    assert_allclose(np.mean(np.abs(coefs) ** 2, axis=0), psd[:, bins], atol=1e-12)


def test_adaptive_line_bandwidth_ignores_segments_without_a_line():
    """The band follows the segments that were cleaned."""
    sfreq = 200.0
    times = np.arange(int(60 * sfreq)) / sfreq
    data = np.random.default_rng(0).standard_normal((8, len(times)))
    data[:, times < 30] += 5 * np.sin(2 * np.pi * 50.03 * times[times < 30])
    model = ZapLine(
        sfreq=sfreq,
        line_freq=50.0,
        n_harmonics=1,
        adaptive=True,
        line_bandwidth=0.001,
        segmenter=FixedWindowSegmenter(sfreq, 30.0),
    )
    model.fit_transform(data)
    first, second = model.segment_results_
    assert first["n_selected"] == 1
    assert second["n_selected"] == 0
    spectrum = np.abs(np.fft.rfft(model.adaptive_results_["removed"]))
    freqs = np.fft.rfftfreq(len(times), 1 / sfreq)
    changed = freqs[spectrum.max(axis=0) > 1e-6 * spectrum.max()]
    assert np.all(np.abs(changed - first["fine_freq"]) < 0.02)


@pytest.mark.parametrize(
    "hybrid_fallback, rate, is_left",
    [
        (False, 0.01, True),
        (True, 0.01, False),  # the notch removes the rest
        (True, 0.03, True),  # the line is wider than the notch
    ],
)
def test_adaptive_warns_when_its_tries_leave_a_line(hybrid_fallback, rate, is_left):
    """Five tries from one component on do not reach eight sources."""
    sfreq = 250.0
    rng = np.random.default_rng(3)
    times = np.arange(7500) / sfreq
    phases = rng.uniform(0, 2 * np.pi, (8, 1))
    changes = 2 * np.pi * np.outer(rate * (1.7 + np.arange(8)), times)
    line = np.sin(2 * np.pi * 50.0 * times + phases) * (1 + 0.5 * np.sin(changes))
    data = rng.standard_normal((16, 7500)) + 5 * rng.standard_normal((16, 8)) @ line
    model = ZapLine(
        sfreq=sfreq,
        line_freq=50.0,
        adaptive=True,
        adaptive_params={
            "n_remove_params": {"max_prop": 0.01},
            "hybrid_fallback": hybrid_fallback,
        },
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_transform(data)
    assert model.n_removed_ < 8
    messages = [str(entry.message) for entry in caught]
    left = [message for message in messages if "remains visible in 1 of 1" in message]
    assert bool(left) == is_left
    assert not (hybrid_fallback and any("hybrid_fallback" in text for text in left))
    # the decomposition could remove more, which is not reported
    assert not any("ZapLine removes" in message for message in messages)


def test_adaptive_without_a_line_has_no_components():
    """The attributes for the plots are empty, not missing."""
    clean = np.random.default_rng(1).standard_normal((4, 5000))
    model = ZapLine(sfreq=250.0, line_freq=50.0, adaptive=True, whiten=False)
    model.fit_transform(clean)
    assert model.patterns_.shape == (4, 0)
    assert model.eigenvalues_.shape == (0,)


def test_channel_check_ignores_short_loud_bursts():
    """A few loud windows are fewer draws than the length of the data suggests."""
    sfreq = 250.0
    found = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        data = rng.standard_normal((16, int(120 * sfreq)))
        starts = rng.integers(0, data.shape[1] - 500, 8)
        for channel, start in enumerate(starts):
            data[channel, start : start + 500] *= 20
        found += check_channel_lines(data, sfreq, [50.0, 100.0])
    assert found <= 1


@pytest.mark.parametrize(
    "peak, rise, sharpness, is_line",
    [
        (0.9, 0.0, 0.9, False),  # too small
        (10.0, 0.5, 0.0, True),  # broad, but without slopes
        (10.0, 2.0, 0.0, False),  # slopes like those of a rhythm
        (10.0, 2.0, 0.9, False),
        (10.0, 2.0, 1.1, True),  # a sharp peak on a rhythm
        (21.0, 5.0, 0.0, True),  # stronger than rhythms are
    ],
)
def test_line_evidence_tells_a_line_from_a_rhythm(peak, rise, sharpness, is_line):
    """The peak has to stand out and to be narrow in one of three ways."""
    evidence = _LineEvidence(
        peak=peak,
        sharpness=sharpness,
        rise=rise,
        variability=0.1,
        chance=0.5,
        chance_beside=0.5,
        around=np.zeros(1),
        freqs=np.zeros(1),
    )
    assert evidence.is_line() == is_line


def test_steady_noise_keeps_its_number_of_windows():
    """Only bursts lower the number, not the chance variation of the power."""
    data = np.random.default_rng(0).standard_normal((32, 60000))
    spectrum = _spectrum(data, 250.0, [50.0])
    n_windows = _band_psd(spectrum, 250.0, 50.0)[-1]
    assert np.mean(n_windows) > 0.97 * spectrum.n_windows

    data[:, 30000:30500] *= 20
    n_windows = _band_psd(_spectrum(data, 250.0, [50.0]), 250.0, 50.0)[-1]
    assert np.max(n_windows) < 6


def test_spectral_check_finds_a_dip_in_a_rhythm():
    """Removing the center of a rhythm down to its surroundings is too much."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((8, 30000))
    freqs = np.fft.rfftfreq(30000, 1 / sfreq)
    shape = 3 * np.exp(-0.5 * ((freqs - 50) / 1.5) ** 2)
    rhythm = np.fft.rfft(rng.standard_normal((8, 30000))) * shape
    whole = noise + np.fft.irfft(rhythm)
    rhythm[:, np.abs(freqs - 50) < 0.4] *= 0.3
    cut = noise + np.fft.irfft(rhythm)
    assert check_spectral_qa(whole, sfreq, 50.0) == "ok"
    assert check_spectral_qa(cut, sfreq, 50.0) == "strong"


def test_spectral_check_can_accept_a_line():
    """max_prop_above is the accepted proportion of bins with a line."""
    data, sfreq = _nonstationary_line_data()
    assert check_spectral_qa(data, sfreq, 50.0) == "weak"
    assert check_spectral_qa(data, sfreq, 50.0, max_prop_above=1.0) == "ok"


def test_adaptive_warns_when_the_notch_is_left_out():
    """In short epochs the notch would remove too much, so the line stays."""
    sfreq = 240.0
    rng = np.random.default_rng(0)
    times = np.arange(60) / sfreq
    phases = rng.uniform(0, 2 * np.pi, (100, 6, 1))
    line = rng.standard_normal((100, 6, 1)) * np.sin(2 * np.pi * 60 * times + phases)
    data = rng.standard_normal((100, 6, 60)) + 10 * line
    model = ZapLine(
        sfreq=sfreq,
        line_freq=60.0,
        rank=2,
        adaptive=True,
        adaptive_params={"hybrid_fallback": True},
    )
    with pytest.warns(UserWarning, match="remains visible in"):
        model.fit_transform(data)


def test_adaptive_warns_about_a_strong_harmonic_it_leaves():
    """The channel-mean check at the fundamental does not see this line."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    times = np.arange(15000) / sfreq
    data = rng.standard_normal((8, 15000))
    data[0] += 20 * np.sin(2 * np.pi * 100 * times)
    data[1] += 20 * np.cos(2 * np.pi * 100 * times)
    model = ZapLine(sfreq=sfreq, line_freq=50.0, rank=1, adaptive=True)
    with pytest.warns(UserWarning, match="remains visible in 1 of 1"):
        model.fit_transform(data)


def test_frequency_search_uses_the_end_of_the_data():
    """The last window ends with the data, whatever their length."""
    sfreq = 256.0
    data = np.random.default_rng(0).standard_normal((4, 1535)) * 1e-3
    times = np.arange(1535) / sfreq
    data[:, 1024:] += np.sin(2 * np.pi * 50 * times[1024:])
    assert np.allclose(find_noise_freqs(data, sfreq), 50.0, atol=0.3)
    data[:, 1024:] += np.sin(2 * np.pi * 100 * times[1024:])
    assert detect_harmonics(data, sfreq, 50.0) == [100.0]


def test_frequency_search_uses_the_welch_spectrum():
    """Where Welch windows fit the data, the search spectrum is the same."""
    sfreq = 250.0
    data = np.random.default_rng(0).standard_normal((3, 2, 2 * 1024))
    expected = signal.welch(data, sfreq, nperseg=1024, nfft=1024)[1].mean(axis=0)
    freqs, log_psd, _ = _search_spectrum(data, sfreq, 6.0)
    np.testing.assert_allclose(log_psd, 10 * np.log10(expected).mean(axis=0))
    short = signal.welch(data[..., :300], sfreq, nperseg=300, nfft=1024)[1]
    log_psd = _search_spectrum(data[..., :300], sfreq, 6.0)[1]
    np.testing.assert_allclose(log_psd, 10 * np.log10(short.mean(axis=0)).mean(axis=0))


def test_a_burst_on_most_channels_makes_their_mean_uncertain():
    """Channels with one common burst are as uncertain as a single window."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((100, 10, 1000))
    steady = _line_evidence(data, 250.0, 50.0)
    data[50, :9] += 300 * rng.standard_normal(1000)
    burst = _line_evidence(data, 250.0, 50.0)
    assert steady.chance < 2 < 8 < burst.chance


def test_channel_check_skips_data_that_are_too_short():
    """Ten samples have no frequencies just beside the line."""
    data = np.random.default_rng(0).standard_normal((4, 10))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not check_channel_lines(data, 200.0, [50.0])


def test_line_share_tells_a_line_from_other_activity():
    """Noise and rhythms have about the same power beside the line frequency."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    times = np.arange(15000) / sfreq
    freqs = np.fft.rfftfreq(15000, 1 / sfreq)
    data = rng.standard_normal((4, 15000))
    data[1] += np.sin(2 * np.pi * 50 * times)
    shape = 5 * np.exp(-0.5 * ((freqs - 50) / 3) ** 2)
    data[2] += np.fft.irfft(np.fft.rfft(rng.standard_normal(15000)) * shape)
    data[3] = data[2] + 0.3 * np.sin(2 * np.pi * 100 * times)
    share = line_share(data, sfreq, [50.0, 100.0])
    assert share[1] > 0.95
    assert np.all(share[[0, 2, 3]] < 0.5)
    assert np.all(line_share(data[:, :8], sfreq, [50.0]) == 0)  # too short to tell


def test_fine_peak_of_a_long_segment_needs_no_long_fft():
    """The frequency grid gets finer with the length, the windows do not."""
    sfreq = 250.0
    times = np.arange(int(700 * sfreq)) / sfreq
    data = np.sin(2 * np.pi * 50.03 * times)[np.newaxis]
    with patch("mne_denoise.zapline.adaptive.np.fft.rfft") as fft:
        assert find_fine_peak(data, sfreq, 50.0) == pytest.approx(50.03, abs=0.005)
    fft.assert_not_called()
