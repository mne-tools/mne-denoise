"""ZapLine line-noise removal."""

from __future__ import annotations

import warnings

import numpy as np

from .._data import (
    continuous_to_epochs,
    epochs_to_continuous,
    extract_data_from_mne,
    reconstruct_mne_object,
)
from .._filtering import line_band_mask
from .._logging import logger, verbose
from .._spatial import apply_spatial_transform
from .._validation import check_positive_integer, check_positive_real

# Inherit from DSS
from ..dss._whitening import (
    map_spatial_matrices_to_sensor_space,
)
from ..dss.denoisers.spectral import LineNoiseBias
from ..dss.linear import DSS, _as_smoother
from ..dss.segmentation import CovarianceSegmenter
from ..dss.selection import auto_select_components_robust
from ..progress import _emit_progress, _ProgressCallback, _validate_callback
from .adaptive import (
    _line_evidence,
    _spectrum,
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

_ADAPTIVE_PARAMS = (
    "fmin",
    "fmax",
    "process_harmonics",
    "max_harmonics",
    "min_chunk_len",
    "hybrid_fallback",
    "n_remove_params",
    "qa_params",
)
_N_REMOVE_PARAMS = ("sigma", "min_remove", "max_prop")
_QA_PARAMS = (
    "max_sigma",
    "min_sigma",
    "max_prop_above_upper",
    "max_prop_below_lower",
    "freq_detect_mult_fine",
)


class ZapLine(DSS):
    r"""DSS-based line-noise removal estimator.

    ZapLine fits spatial filters for a line frequency and removes selected
    components. Adaptive mode performs the ZapLine-plus frequency, segmentation, and
    per-segment processing path.

    Parameters
    ----------
    sfreq : float
        Sampling frequency in Hz.
    line_freq : float or None, default=60.0
        Fundamental line frequency in Hz. Required in standard mode; None enables
        detection in adaptive mode.
    n_select : int or {"auto"}, default="auto"
        Number of DSS components to remove, or automatic selection. Automatic
        selection removes nothing without a visible line, and otherwise the fewest
        components that leave no clearly visible line. Adaptive mode always selects
        automatically.
    n_harmonics : int or None, default=None
        Number of harmonics; None uses harmonics below Nyquist.
    nfft : int or None, default=None
        Length in samples of the blocks in which the line-noise bias measures the
        line; ``None`` uses 2 s. Longer blocks separate a weak, steady line better
        from the activity around it.
    nkeep : int or None, default=None
        Number of dimensions retained before DSS.
    rank : int or None, default=None
        Whitening rank.
    reg : float, default=1e-9
        DSS covariance regularization.
    threshold : float, default=3.0
        Outlier threshold on the DSS scores. Together with the knee, it limits how
        many components automatic selection removes for harmonics and for lines on
        single channels.
    knee_rel_floor : float, default=0.01
        Relative score floor for knee selection.
    knee_min_ratio : float, default=3.0
        Minimum score ratio for knee selection.
    adaptive : bool, default=False
        Use adaptive ZapLine-plus processing.
    adaptive_params : dict or None, default=None
        Parameters for adaptive frequency detection and segment processing: ``fmin``,
        ``fmax``, ``process_harmonics``, ``max_harmonics``, ``min_chunk_len``,
        ``hybrid_fallback``, ``n_remove_params``, and ``qa_params``. The user guide
        lists their meaning and defaults.
    segmenter : object or None, default=None
        Segmenter used in adaptive mode.
    crossfade : float, default=0.0
        Boundary crossfade duration in seconds in adaptive mode.
    whiten : bool, default=False
        Pre-whiten supported MNE data channels before processing.
    noise_cov : mne.Covariance or None, default=None
        Noise covariance used when whiten=True.
    line_bandwidth : float or None, default=None
        Half-width in Hz of the band around each targeted harmonic within which
        the removed components are subtracted. None subtracts them entirely.
    verbose : bool, str, int, or None, default=None
        Logging level.

    Attributes
    ----------
    filters_, patterns_, eigenvalues_
        Fitted DSS filters, patterns, and eigenvalues.
    n_removed_ : int
        Number of removed components. In adaptive mode, the sum over all segments
        and frequencies.
    n_harmonics_ : int or None
        Number of harmonics used by the bias.
    adaptive_results_ : dict or None
        Diagnostics from adaptive processing.
    segment_results_ : list of dict or None
        Results of each segment for the last frequency in adaptive mode.

    See Also
    --------
    mne_denoise.spectrum_interpolation.SpectrumInterpolation
        Spectral-amplitude interpolation around line frequencies.
    mne_denoise.dss.DSS
        General DSS estimator underlying standard ZapLine decomposition.

    Notes
    -----
    Standard fit followed by transform uses a fitted operator. Adaptive mode requires
    fit_transform because fitting and cleaning are performed per segment.
    The adaptive workflow follows the ZapLine and ZapLine-plus methods
    :footcite:p:`decheveigne2020_zapline,klug_kloosterman2022_zapline_plus`.

    References
    ----------
    .. footbibliography::

    Examples
    --------
    >>> import numpy as np
    >>> from mne_denoise.zapline import ZapLine
    >>> rng = np.random.default_rng(0)
    >>> data = rng.standard_normal((8, 2000))
    >>> model = ZapLine(sfreq=1000.0, line_freq=50.0, n_select="auto")
    >>> clean = model.fit_transform(data)
    """

    def __init__(
        self,
        sfreq: float,
        line_freq: float | None = 60.0,
        n_select: int | str = "auto",
        n_harmonics: int | None = None,
        nfft: int | None = None,
        nkeep: int | None = None,
        rank: int | None = None,
        reg: float = 1e-9,
        threshold: float = 3.0,
        knee_rel_floor: float = 0.01,
        knee_min_ratio: float = 3.0,
        adaptive: bool = False,
        adaptive_params: dict | None = None,
        segmenter=None,
        crossfade: float = 0.0,
        whiten: bool = False,
        noise_cov=None,
        line_bandwidth: float | None = None,
        verbose: bool | str | int | None = None,
    ):
        self.sfreq = float(sfreq)
        self.line_freq = float(line_freq) if line_freq is not None else None
        self.n_harmonics = n_harmonics
        self.nfft = nfft
        self.nkeep = nkeep
        self.threshold = threshold
        self.knee_rel_floor = knee_rel_floor
        self.knee_min_ratio = knee_min_ratio
        self.line_bandwidth = line_bandwidth
        self.adaptive_params = {} if adaptive_params is None else adaptive_params
        self.verbose = verbose

        self._set_bias()

        # Initialize DSS parent with our bias
        super().__init__(
            bias=self.bias,
            n_components=None,
            rank=rank,
            reg=reg,
            normalize_input=False,
            adaptive=adaptive,
            segmenter=segmenter,
            crossfade=crossfade,
            max_prop_remove=0.2,
            min_select=1,
            component_action="subtract",
            n_select=n_select,
            selection_threshold=threshold,
            knee_rel_floor=knee_rel_floor,
            knee_min_ratio=knee_min_ratio,
            whiten=whiten,
            noise_cov=noise_cov,
            verbose=verbose,
        )

        self.n_removed_ = None
        self._epoch_starts = None
        self._line_visible = None  # whether the data show a line
        self._line_left = None  # whether every count of components leaves it
        self._broad_peak = None  # whether they show a broad peak instead
        self._target_freq_ = None
        self.adaptive_results_ = None
        self._artifact_mixing_ = None
        self._mne_ch_names_ = None
        self._whitening_info_ = None

    def _set_bias(self):
        """Build the line-noise bias from the parameters, which can change."""
        self.bias = None
        self.n_harmonics_ = None
        valid = np.isfinite(self.sfreq) and self.sfreq > 0
        if valid and self.line_freq is not None and self.line_freq > 0:
            self.bias = LineNoiseBias(
                freq=self.line_freq,
                sfreq=self.sfreq,
                method="fft",
                n_harmonics=self.n_harmonics,
                nfft=self.nfft,
                overlap=0.5,
            )
            self.n_harmonics_ = self.bias.n_harmonics

    @verbose
    def fit(
        self,
        X,
        y=None,
        *,
        verbose: bool | str | int | None = None,
    ):
        """Fit standard-mode ZapLine filters.

        Parameters
        ----------
        X : Raw, Epochs, Evoked, or ndarray
            Data used to fit the filters.
        y : None, default=None
            Ignored for scikit-learn compatibility.
        verbose : bool, str, int, or None, default=None
            Logging level.

        Returns
        -------
        ZapLine
            The fitted estimator.

        Raises
        ------
        RuntimeError
            If adaptive=True; use fit_transform instead.
        """
        if self.adaptive:
            raise RuntimeError(
                "Adaptive mode requires simultaneous fit and transform (local chunks). "
                "Use fit_transform() instead."
            )
        self._check_params()
        self._reset()

        data, extracted_sfreq, _, orig_inst, _, ch_names = extract_data_from_mne(
            X,
            auto_pick="data" if self.whiten else True,
        )
        self._check_data(data)
        data = self._join_epochs(data)
        self._mne_ch_names_ = ch_names
        self._whitening_info_ = orig_inst.info if orig_inst is not None else None

        # Validate sfreq consistency
        if extracted_sfreq is not None and not np.isclose(extracted_sfreq, self.sfreq):
            warnings.warn(
                f"Input data sfreq ({extracted_sfreq}) differs from init sfreq ({self.sfreq}). "
                "Using init sfreq. Please verify your data or init parameters.",
                stacklevel=2,
            )

        # Confirm line_freq is set
        if self.line_freq is None:
            raise ValueError("line_freq required for standard fit().")

        # Run core fitting logic
        self._fit_dss(data)
        self._warn_about(
            [
                {
                    "n_removed": self.n_removed_,
                    "n_components": len(self._full_filters_),
                    "line_left": self._line_left,
                    "broad_peak": self._broad_peak,
                }
            ]
        )

        logger.info(
            "ZapLine: mode=standard, frequency=%.3g Hz, harmonics=%d, "
            "removed=%d component(s) of %d.",
            self.line_freq,
            self.n_harmonics_ or 0,
            self.n_removed_ or 0,
            len(self.eigenvalues_) if self.eigenvalues_ is not None else 0,
        )

        return self

    @verbose
    def transform(
        self,
        X,
        *,
        verbose: bool | str | int | None = None,
    ):
        """Apply fitted standard-mode ZapLine filters.

        Parameters
        ----------
        X : Raw, Epochs, Evoked, or ndarray
            Data with the fitted channel layout.
        verbose : bool, str, int, or None, default=None
            Logging level.

        Returns
        -------
        same type as X
            Cleaned data.

        Raises
        ------
        RuntimeError
            If adaptive=True or the estimator is not fitted.
        """
        if self.adaptive:
            raise RuntimeError(
                "Adaptive mode requires simultaneous fit and transform (local chunks). "
                "Use fit_transform() instead."
            )

        # Check if fitted
        if self.filters_ is None:
            raise RuntimeError("Not fitted")

        data, extracted_sfreq, mne_type, orig_inst, picks, _ = extract_data_from_mne(
            X,
            ch_names=getattr(self, "_mne_ch_names_", None),
            auto_pick=not self.whiten,
        )

        # Validate sfreq consistency
        if extracted_sfreq is not None and not np.isclose(extracted_sfreq, self.sfreq):
            warnings.warn(
                f"Input data sfreq ({extracted_sfreq}) differs from init sfreq ({self.sfreq}). "
                "Using init sfreq.",
                stacklevel=2,
            )

        self._check_data(data)
        n_channels = self.filters_.shape[1]
        if data.shape[-2] != n_channels:
            raise ValueError(
                f"ZapLine was fitted on {n_channels} channels, but the data have "
                f"{data.shape[-2]}"
            )

        # Standard Transform
        cleaned = continuous_to_epochs(
            self._apply_standard_cleaning(self._join_epochs(data)), data.shape
        )

        return reconstruct_mne_object(cleaned, orig_inst, mne_type, picks=picks)

    @verbose
    def fit_transform(
        self,
        X,
        y=None,
        *,
        callback=None,
        verbose: bool | str | int | None = None,
        **fit_params,
    ):
        """Fit and transform with standard or adaptive ZapLine.

        Parameters
        ----------
        X : Raw, Epochs, Evoked, or ndarray
            Data to clean.
        y : None, default=None
            Ignored for scikit-learn compatibility.
        callback : callable or None, default=None
            Synchronous progress callback in adaptive mode.
        verbose : bool, str, int, or None, default=None
            Logging level.
        **fit_params : dict
            Additional parameters passed to the standard DSS fit_transform path.

        Returns
        -------
        same type as X
            Cleaned data with the input layout.
        """
        callback = _validate_callback(callback)
        if not self.adaptive:
            return super().fit_transform(X, y=y, callback=callback, **fit_params)
        self._check_params()
        self._reset()

        data, extracted_sfreq, mne_type, orig_inst, picks, ch_names = (
            extract_data_from_mne(
                X,
                auto_pick="data" if self.whiten else True,
            )
        )
        self._check_data(data)
        self._mne_ch_names_ = ch_names
        self._whitening_info_ = orig_inst.info if orig_inst is not None else None

        if extracted_sfreq is not None and not np.isclose(extracted_sfreq, self.sfreq):
            warnings.warn(
                f"Input data sfreq ({extracted_sfreq}) differs from init sfreq ({self.sfreq}). "
                "Using init sfreq.",
                stacklevel=2,
            )

        # Adaptive logic (ZapLine-plus)
        if data.ndim == 3:
            n_ep, n_ch, n_t = data.shape
        data_cont = self._join_epochs(data)

        if self.whiten:
            data_work = self._prewhiten_sensor_data(
                data_cont,
                info=self._whitening_info_,
                ch_names=ch_names,
            )
        else:
            data_work = data_cont

        res = self._run_adaptive(data_work, callback=callback)
        self.n_removed_ = res["n_removed"]
        if self.patterns_ is None:  # no segment has a line
            self.eigenvalues_ = np.zeros(0)
            self.patterns_ = np.zeros((len(data_cont), 0))
        if self.whiten:
            removed = apply_spatial_transform(self._dewhitener_, res["removed"])
            cleaned = data_cont - removed
            self.patterns_ = apply_spatial_transform(self._dewhitener_, self.patterns_)
            res["cleaned"] = cleaned
            res["removed"] = removed
        else:
            cleaned = res["cleaned"]
        self.adaptive_results_ = res

        if data.ndim == 3:
            cleaned = continuous_to_epochs(cleaned, (n_ep, n_ch, n_t))

        line_freqs = res.get("line_freqs", ())
        logger.info(
            "ZapLine: mode=adaptive, frequencies=%s Hz, %d segment pass(es), "
            "removed=%d component pass(es).",
            tuple(float(freq) for freq in line_freqs),
            len(res.get("chunk_info", ())),
            res.get("n_removed", 0),
        )

        return reconstruct_mne_object(cleaned, orig_inst, mne_type, picks=picks)

    def _fit_dss(self, data: np.ndarray, spectrum=None):
        """Fit DSS filters to residual data and choose removals."""
        if self.whiten:
            data_work = self._prewhiten_sensor_data(
                data,
                info=self._whitening_info_,
                ch_names=self._mne_ch_names_,
            )
        else:
            data_work = data

        # 1. Smoothing residual
        data_residual = self._get_residual(data_work, warn=True)

        # 2. Call DSS fit on Residual
        if self.bias is None:
            self.filters_ = np.zeros((0, data.shape[0]))
            self.patterns_ = np.zeros((data.shape[0], 0))
            self._artifact_mixing_ = np.zeros((data.shape[0], 0))
            self.eigenvalues_ = np.array([])
            self.n_removed_ = 0
            return

        rank = self.rank
        if self.nkeep is not None:
            self.rank = self.nkeep
        try:
            super()._fit_numpy(data_residual)
        finally:
            self.rank = rank
        self.mixing_ = self.patterns_

        # Keep full DSS solution before truncating to removed components.
        full_filters = self.filters_.copy()
        full_mixing = self.mixing_.copy()
        qa_filters = full_filters
        qa_mixing = full_mixing
        if self.whiten:
            full_filters, full_mixing = map_spatial_matrices_to_sensor_space(
                full_filters,
                full_mixing,
                whitener=self._whitener_,
                dewhitener=self._dewhitener_,
            )
        self.mixing_ = full_mixing
        self._full_filters_, self._full_mixing_ = full_filters, full_mixing
        self._qa_filters_, self._qa_mixing_ = qa_filters, qa_mixing
        if self._effective_n_select() == "auto":
            if spectrum is None:
                spectrum = self._line_spectrum(data_work)
            self._line_visible = any(self._visible_lines(spectrum))
            self._broad_peak = not self._line_visible and self._has_broad_peak(spectrum)
        self._select_components(data_residual, spectrum)

    def _line_spectrum(self, data: np.ndarray):
        """Return the spectrum around the harmonics in which a line can be visible.

        Each epoch has its own spectrum. Joined epochs would give a finer frequency
        resolution, but the steps between them can look like a line or hide one.
        """
        targets = np.append(self.bias._harmonic_freqs, self.line_freq)
        return _spectrum(self._epochs(data), self.sfreq, targets)

    def _visible_lines(self, spectrum, mean_alpha=0.001) -> tuple[bool, bool]:
        """Look for the fundamental in the channel mean, for any harmonic per channel."""
        in_mean = check_artifact_presence(
            spectrum, self.sfreq, self.line_freq, alpha=mean_alpha
        )
        on_channels = check_channel_lines(
            spectrum, self.sfreq, self.bias._harmonic_freqs
        )
        return in_mean, on_channels

    def _has_strong_line(self, spectrum) -> bool:
        """Look for a peak of 10 dB or more on any channel and at any harmonic."""
        return check_channel_lines(
            spectrum, self.sfreq, self.bias._harmonic_freqs, min_peak=10.0
        )

    def _has_broad_peak(self, spectrum) -> bool:
        """Look for a peak of 3 dB or more that is too broad to count as a line."""
        evidence = _line_evidence(spectrum, self.sfreq, self.line_freq)
        return (
            evidence is not None
            and evidence.stands_out()
            and evidence.peak >= 3.0
            and not evidence.is_line()
        )

    def _warn_about(self, segments: list[dict]):
        """Warn if an automatic result needs a look by the user."""
        if self._effective_n_select() != "auto" and not self.adaptive:
            return
        manual = " and adaptive=False" if self.adaptive else ""
        n_left = sum(segment["line_left"] for segment in segments)
        if n_left and self.adaptive:
            notch = (self.adaptive_params or {}).get("hybrid_fallback", False)
            warnings.warn(
                f"Line noise remains visible in {n_left} of {len(segments)} "
                "segment(s). Consider adaptive=False, or in adaptive_params a higher "
                f"max_prop under n_remove_params{'' if notch else ' or '}"
                f"{'' if notch else 'hybrid_fallback=True'}.",
                stacklevel=3,
            )
        elif n_left:
            warnings.warn(
                "Line noise remains visible for every number of removed components. "
                "Consider setting n_select manually or using another method.",
                stacklevel=3,
            )
        n_removed, n_components = max(
            ((segment["n_removed"], segment["n_components"]) for segment in segments),
            key=lambda pair: pair[0] / max(pair[1], 1),
            default=(0, 0),
        )
        # with line_bandwidth, the other activity of these components is kept
        if n_removed > n_components / 2 and self.line_bandwidth is None:
            warnings.warn(
                f"ZapLine removes {n_removed} of {n_components} component(s). Only the "
                "smooth part of the data is kept from these, so much other activity is "
                "lost too. The line has many sources for this number of channels: "
                f"consider a small n_select{manual} or a method for single channels, "
                "such as SpectrumInterpolation.",
                stacklevel=3,
            )
        if any(segment["broad_peak"] for segment in segments):
            warnings.warn(
                "ZapLine keeps a broad peak at the line frequency. It can be a brain "
                "rhythm, or a line whose strength or frequency changes quickly. If it "
                "is line noise, set n_select to the number of components to remove"
                f"{manual}.",
                stacklevel=3,
            )

    def auto_select(self, threshold: float | None = None) -> int:
        """Return the number of components to remove.

        With ``n_select="auto"``, this is zero if the spectrum shows no line,
        because the largest of many scores is often an outlier by chance. Fitting
        then checks this count against the spectrum, so ``n_removed_`` can differ.

        Scores that are zero up to rounding are left out. Each FFT block gives the
        line-noise bias at most two dimensions per harmonic, so on short data with
        many channels only the first scores can differ from zero. The fall to zero
        marks this rank, not the number of line components.
        """
        if self.eigenvalues_ is None or self._effective_n_select() != "auto":
            return super().auto_select(threshold)
        return self._count_line_components(
            self.selection_threshold if threshold is None else threshold
        )

    def _effective_n_select(self) -> int | str:
        """Resolve the component count: ``None`` means automatic selection."""
        return "auto" if self.n_select is None else super()._effective_n_select()

    def _count_line_components(self, sigma: float) -> int:
        """Return the automatic count for an outlier threshold."""
        if self._line_visible is False:
            return 0
        scores = np.asarray(self.eigenvalues_)
        return auto_select_components_robust(
            scores[scores > np.max(scores, initial=0.0) * 1e-10],
            sigma=sigma,
            knee_rel_floor=self.knee_rel_floor,
            knee_min_ratio=self.knee_min_ratio,
        )

    def _select_components(self, data_residual=None, spectrum=None):
        """Choose and keep the removed components of the fitted decomposition."""
        # 4. Resolve the component count. An explicit count is used as it is; the
        # automatic count from the scores is checked against the spectrum.
        self.n_removed_ = self.auto_select()
        self._line_left = False
        if self._effective_n_select() == "auto":
            n_by_score = self.n_removed_
            if self._line_visible:
                self.n_removed_ = self._find_min_components_for_line_suppression(
                    spectrum,
                    data_residual,
                    self._qa_filters_,
                    self._qa_mixing_,
                    n_by_score=n_by_score,
                )
            logger.debug(
                "ZapLine auto-selected %d/%d components, %d by their scores "
                "(eigenvalues: max=%.3g, min=%.3g)",
                self.n_removed_,
                len(self.eigenvalues_),
                n_by_score,
                float(self.eigenvalues_[0]),
                float(self.eigenvalues_[-1]),
            )

        # 5. Truncate to line-dominated DSS components.
        # Use DSS mixing from the full decomposition to reconstruct artifacts.
        n_channels = self._full_mixing_.shape[0]
        if self.n_removed_ > 0:
            self.filters_ = self._full_filters_[: self.n_removed_]
            self._artifact_mixing_ = self._full_mixing_[:, : self.n_removed_]
            self.patterns_ = self._artifact_mixing_
        else:
            self.filters_ = np.zeros((0, n_channels))
            self.patterns_ = np.zeros((n_channels, 0))
            self._artifact_mixing_ = np.zeros((n_channels, 0))

    def _reselect(self, n_select: int):
        """Select another number of components without refitting the DSS."""
        self.n_select = n_select
        self._select_components()

    def _find_min_components_for_line_suppression(
        self,
        spectrum,
        data_residual: np.ndarray,
        filters: np.ndarray,
        mixing: np.ndarray,
        n_by_score: int = 0,
    ) -> int:
        """Find the smallest number of components that leaves no visible line.

        The fundamental must be gone from the channel-mean spectrum, and peaks of
        10 dB or more from every channel and harmonic, whatever the scores say. For
        smaller peaks on single channels, a component often costs more than the
        line: they only add components up to the number the scores suggest.

        A score can also be high because of a brain rhythm around the line. The
        suggested number therefore ends with the last component whose power at the
        harmonics is mostly line. Up to there a line is likely, so less evidence for
        it in the channel mean is enough: in short data, chance could explain much of
        what is left.
        """
        harmonics = self.bias._harmonic_freqs
        # The coefficients of the cleaned data replace those of the data. Most often
        # one or two components are enough, so those of the sources come in batches.
        batch = 4
        if n_by_score > 0:
            suggested = self._line_spectrum(filters[:n_by_score] @ data_residual)
            is_line = line_share(suggested, self.sfreq, harmonics) > 0.5
            n_by_score = int(np.max(np.flatnonzero(is_line) + 1, initial=0))
        for n_selected in range(1, len(filters) + 1):
            row = (n_selected - 1) % batch
            if row == 0:
                rows = slice(n_selected - 1, n_selected - 1 + batch)
                sources = self._line_spectrum(filters[rows] @ data_residual).coefs
            spectrum.coefs[:] -= mixing[:, [n_selected - 1]] @ sources[:, [row]]
            in_mean, on_channels = self._visible_lines(
                spectrum, mean_alpha=0.05 if n_selected < n_by_score else 0.001
            )
            strong = on_channels
            if on_channels and n_selected >= n_by_score:
                strong = self._has_strong_line(spectrum)
            if not in_mean and not strong:
                if on_channels:
                    logger.info(
                        "ZapLine: a weak line is still visible on single channels or "
                        "at a harmonic. Their scores suggest no more than %d "
                        "component(s).",
                        n_selected,
                    )
                break
        else:
            n_selected = max(n_by_score, 1)
            self._line_left = True
        return n_selected

    def _apply_standard_cleaning(self, data: np.ndarray) -> np.ndarray:
        """Apply cleaning with fitted DSS filters."""
        if self.n_removed_ <= 0:
            return data.copy()

        return data - self._artifact_mixing_ @ self._artifact_sources(data)

    def _artifact_sources(self, data: np.ndarray) -> np.ndarray:
        """Return the time courses of the removed components in joined data."""
        # The smoother is linear and per channel: smooth the sources, not the data
        return self._line_part(
            self._get_residual(self.filters_ @ data), self.bias._harmonic_freqs
        )

    def _reset(self):
        """Forget the results of an earlier fit, which may have had another mode."""
        for name in (
            "filters_",
            "patterns_",
            "mixing_",
            "eigenvalues_",
            "explained_variance_",
            "n_selected_",
            "segment_results_",
            "n_removed_",
            "adaptive_results_",
            "_artifact_mixing_",
            "_full_filters_",
            "_full_mixing_",
            "_qa_filters_",
            "_qa_mixing_",
            "_line_visible",
            "_line_left",
            "_broad_peak",
        ):
            setattr(self, name, None)

    def _check_params(self):
        """Check the parameters and apply those changed since initialization.

        Raises an error for settings that cannot work, before any computation.
        """
        check_positive_real(self.sfreq, name="sfreq")
        self._check_line_bandwidth()
        if self.line_freq is not None:
            check_positive_real(self.line_freq, name="line_freq")
            if self.line_freq >= self.sfreq / 2:
                raise ValueError(
                    f"line_freq ({self.line_freq:g} Hz) must be below the Nyquist "
                    f"frequency ({self.sfreq / 2:g} Hz)"
                )
        if self.n_harmonics is not None:
            check_positive_integer(self.n_harmonics, name="n_harmonics")
        if self.nfft is not None:
            check_positive_integer(self.nfft, name="nfft")
            if self.line_freq is not None:
                self._check_nfft(self.line_freq)
        if isinstance(self.n_select, bool):
            raise TypeError("n_select must be an int or 'auto', not a bool")
        n_select = self._effective_n_select()
        if n_select != "auto" and n_select < 0:
            raise ValueError(f"n_select must not be negative, got {n_select}")
        if not (np.isfinite(self.crossfade) and self.crossfade >= 0):
            raise ValueError("crossfade must be a finite number of at least 0")
        adaptive_params = self.adaptive_params or {}
        for given, known in (
            (adaptive_params, _ADAPTIVE_PARAMS),
            (adaptive_params.get("n_remove_params", {}), _N_REMOVE_PARAMS),
            (adaptive_params.get("qa_params", {}), _QA_PARAMS),
        ):
            unknown = sorted(set(given) - set(known))
            if unknown:
                warnings.warn(
                    f"Ignoring unknown adaptive_params {unknown}. "
                    f"Known names here are {sorted(known)}.",
                    stacklevel=3,
                )
        self._set_bias()
        self.selection_threshold = self.threshold

    def _check_nfft(self, line_freq: float):
        """Raise an error for blocks shorter than one period of the line."""
        if self.nfft is not None and self.nfft < self.sfreq / line_freq:
            raise ValueError("nfft must cover at least one period of the line")

    @staticmethod
    def _check_data(data: np.ndarray):
        """Raise an error for data that cannot be cleaned."""
        if data.size == 0:
            raise ValueError("ZapLine needs at least one channel and one sample.")
        if np.iscomplexobj(data):
            raise TypeError("ZapLine needs real data, not complex numbers.")
        if not np.isfinite(data).all():
            raise ValueError("ZapLine needs data without NaN or infinite values.")

    def _check_line_bandwidth(self) -> float | None:
        """Return line_bandwidth as a float after validation, or None."""
        if self.line_bandwidth is None:
            return None
        return check_positive_real(self.line_bandwidth, name="line_bandwidth")

    def _line_part(self, signal: np.ndarray, harmonics: np.ndarray) -> np.ndarray:
        """Zero the Fourier bins of each epoch outside the bands around harmonics."""
        half_width = self._check_line_bandwidth()
        if half_width is None:
            return signal
        from scipy.fft import irfft, rfft, rfftfreq

        def restrict(epoch):
            n_times = epoch.shape[-1]
            freqs = rfftfreq(n_times, d=1.0 / self.sfreq)
            spectrum = rfft(epoch, axis=-1)
            spectrum[..., ~line_band_mask(freqs, harmonics, half_width)] = 0
            return irfft(spectrum, n=n_times, axis=-1)

        return self._by_epoch(restrict, signal)

    def _get_residual(self, data: np.ndarray, warn: bool = False) -> np.ndarray:
        """Return data minus its line-period mean, or zeros without a line."""
        if self.line_freq is None or self.line_freq == 0:
            return np.zeros_like(data)
        residual = self._smooth(data, warn=warn)
        np.subtract(data, residual, out=residual)
        return residual

    def _smooth(self, data: np.ndarray, warn: bool = False) -> np.ndarray:
        """Return the mean of data over one line period around each sample."""
        period = self.sfreq / self.line_freq
        if warn and abs(period - round(period)) / period > 0.05:
            warnings.warn(
                f"sfreq/line_freq = {period:.2f} is not close to an integer. "
                f"Using fractional-period smoothing for accuracy.",
                UserWarning,
                stacklevel=2,
            )
        return self._by_epoch(lambda epoch: self._period_mean(epoch, period), data)

    @staticmethod
    def _period_mean(data: np.ndarray, period: float) -> np.ndarray:
        """Apply a centred boxcar of ``period`` samples, whole or fractional.

        A fractional boxcar is applied in the frequency domain as the Dirichlet
        kernel ``sin(pi f T) / (T sin(pi f))``, where ``T`` is the period in samples
        and ``f`` the frequency in cycles per sample. It is exactly zero at every
        multiple of the line frequency below Nyquist. A sampled kernel
        ``[1 ... 1 frac] / T`` only approximates these zeros: at 200 Hz and 60 Hz
        it passes the line at -23 dB, which the smooth branch then keeps uncleaned.

        NoiseTools averages over the preceding period instead. This delays the
        smooth part by ``(T - 1) / 2`` samples, so that the residual, and with it
        what ZapLine can remove, also contains slow activity.
        """
        from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

        n_times = data.shape[-1]
        if period <= 1:
            # Degenerate case (should not occur for valid line frequencies).
            return data.copy()
        # double precision, because running sums of long data lose small signals
        offset = np.mean(data, axis=-1, keepdims=True, dtype=float)
        if period >= n_times:
            return np.repeat(offset, n_times, axis=-1)

        # Extend both ends with samples from a whole number of line periods further
        # inside, so that the line continues in phase. Mirrored ends break its phase
        # and leave it in the smooth part near the edges.
        cycles = np.arange(1, max(2, min(25, int(n_times / period)) + 1))
        shifts = np.rint(cycles * period)
        mismatch = np.abs(shifts - cycles * period) / period
        in_phase = np.flatnonzero(mismatch <= 0.01)
        shift = int(shifts[in_phase[0] if len(in_phase) else np.argmin(mismatch)])
        n_pad = int(np.ceil(4 * period))
        before = np.arange(-n_pad, 0) % shift
        after = n_times - shift + np.arange(n_pad) % shift

        if float(period).is_integer():
            half = int(period) // 2

            def boxcar(padded):
                total = np.cumsum(padded, axis=-1)
                average = total[:, n_pad + half :][:, :n_times].copy()
                average -= total[:, n_pad - half - 1 :][:, :n_times]
                if period % 2 == 0:
                    # No even boxcar is centred on a sample: average the closest two.
                    average += total[:, n_pad + half - 1 :][:, :n_times]
                    average -= total[:, n_pad - half :][:, :n_times]
                    average /= 2
                return average / period

        else:
            n_fft = next_fast_len(n_times + 2 * n_pad, real=True)
            freqs = rfftfreq(n_fft)
            kernel = np.sinc(freqs * period) / np.sinc(freqs)

            def boxcar(padded):
                spectrum = rfft(padded, n=n_fft)
                spectrum *= kernel
                return irfft(spectrum, n=n_fft)[:, n_pad : n_pad + n_times]

        smoothed = np.empty(data.shape)
        # a few channels at a time, to keep the padded copies small
        n_rows = max(1, 2**20 // n_times)
        for start in range(0, len(data), n_rows):
            rows = slice(start, start + n_rows)
            centred = data[rows] - offset[rows]
            padded = np.hstack([centred[:, before], centred, centred[:, after]])
            smoothed[rows] = boxcar(padded) + offset[rows]
        return smoothed

    def _join_epochs(self, data: np.ndarray) -> np.ndarray:
        """Return channel-first data and remember where epochs begin."""
        self._epoch_starts = None
        if data.ndim == 3:
            self._epoch_starts = np.arange(1, len(data)) * data.shape[-1]
        return epochs_to_continuous(data)

    def _by_epoch(self, func, data: np.ndarray) -> np.ndarray:
        """Apply func to each epoch of joined data, which may not be contiguous."""
        if self._epoch_starts is None:
            return func(data)
        epochs = np.split(data, self._epoch_starts, axis=1)
        return np.concatenate([func(epoch) for epoch in epochs], axis=1)

    def _epochs(self, data: np.ndarray, starts: np.ndarray | None = None) -> np.ndarray:
        """Return the whole epochs of joined data for spectral checks.

        The shape is (n_epochs, n_channels, n_times). A segment may begin or end
        within an epoch; these parts are left out if it also holds a whole epoch.
        """
        starts = self._epoch_starts if starts is None else starts
        if starts is None:
            return data
        borders = np.r_[0, starts, data.shape[1]]
        lengths = np.diff(borders)
        whole = np.flatnonzero(lengths == lengths.max())
        first = borders[whole[0]]
        joined = data[:, first : first + len(whole) * lengths.max()]
        return joined.reshape(len(data), len(whole), -1).transpose(1, 0, 2)

    def _apply_bias(self, X: np.ndarray) -> np.ndarray:
        """Apply the line-noise bias to each epoch."""
        return self._by_epoch(super()._apply_bias, X)

    # =========================================================================
    # Adaptive Mode (ZapLine-plus) Methods
    # =========================================================================

    def _run_adaptive(
        self,
        data: np.ndarray,
        *,
        callback: _ProgressCallback | None = None,
    ) -> dict:
        """Run the adaptive ZapLine processing path."""
        n_channels, n_times = data.shape
        params = dict(self.adaptive_params or {})

        # Extract params with defaults
        fmin = params.get("fmin", 17.0)
        fmax = params.get("fmax", 99.0)
        process_harmonics = params.get("process_harmonics", False)
        max_harmonics = params.get("max_harmonics")
        min_chunk_len = params.get("min_chunk_len", 30.0)

        # 1. Automatic frequency detection
        epochs = self._epochs(data)
        if self.line_freq is None:
            logger.debug("ZapLine adaptive frequency detection started.")
            line_freqs = find_noise_freqs(epochs, self.sfreq, fmin=fmin, fmax=fmax)
            logger.debug("ZapLine adaptive frequencies detected: %s.", line_freqs)
        else:
            line_freqs = [float(self.line_freq)]

        # Quick exit if nothing to clean
        if not line_freqs:
            return {
                "cleaned": data.copy(),
                "removed": np.zeros_like(data),
                "n_removed": 0,
                "line_freq": 0.0,
                "line_freqs": (),
                "chunk_info": [],
            }

        current_data = data.copy()
        all_chunk_metadata, checks = [], []

        # Collect all target frequencies
        all_freqs_to_process = []
        for lfreq in line_freqs:
            candidates = [lfreq]
            if process_harmonics:
                candidates += detect_harmonics(epochs, self.sfreq, lfreq, max_harmonics)
            for freq in candidates:
                # a harmonic can also be among the detected frequencies
                if all(abs(freq - other) > 0.5 for other in all_freqs_to_process):
                    self._check_nfft(freq)
                    all_freqs_to_process.append(freq)

        self._smoother = _as_smoother(self.smooth)

        try:
            for freq_idx, target_freq in enumerate(all_freqs_to_process):
                self._target_freq_ = target_freq
                segmenter = self.segmenter
                if segmenter is None:
                    segmenter = CovarianceSegmenter(
                        sfreq=self.sfreq,
                        min_chunk_len=min_chunk_len,
                        bandpass=(
                            max(target_freq - 3, target_freq / 2),
                            min(target_freq + 3, (target_freq + self.sfreq / 2) / 2),
                        ),
                    )
                current_data = self._run_segmented(
                    current_data,
                    self.sfreq,
                    segmenter=segmenter,
                    callback=None,
                )
                logger.debug(
                    "ZapLine adaptive frequency pass %.3g Hz completed over %d "
                    "segment(s).",
                    target_freq,
                    len(self.segment_results_ or ()),
                )

                for seg in self.segment_results_ or []:
                    names = ("n_components", "line_left", "broad_peak")
                    checks.append(
                        {
                            "n_removed": seg["n_selected"],
                            **{k: seg.pop(k) for k in names},
                        }
                    )
                    all_chunk_metadata.append(
                        {
                            "frequency": target_freq,
                            "fine_freq": seg.get("fine_freq"),
                            "start": seg["start"],
                            "end": seg["end"],
                            "n_removed": seg["n_selected"],
                            "artifact_present": seg.get("artifact_present"),
                            "qa_status": seg.get("qa_status"),
                        }
                    )
                    # Representative attributes for plotting
                    if seg.get("eigenvalues") is not None:
                        self.eigenvalues_ = seg["eigenvalues"]
                    if seg.get("patterns") is not None:
                        self.patterns_ = seg["patterns"]
                _emit_progress(
                    callback,
                    method="zapline",
                    stage="frequency",
                    current=freq_idx + 1,
                    total=len(all_freqs_to_process),
                    component=None,
                    metric=float(target_freq),
                )
        finally:
            self._target_freq_ = None

        self._warn_about(checks)

        # Segments select and subtract whole components; restricting their sum
        # to the line bands over the whole recording keeps segment boundaries
        # and the segments' spectral checks out of the result.
        removed = data - current_data
        cleaned_chunks = [chunk for chunk in all_chunk_metadata if chunk["n_removed"]]
        if self.line_bandwidth is not None and cleaned_chunks:
            harmonics = np.concatenate(
                [
                    LineNoiseBias(
                        freq=chunk["fine_freq"],
                        sfreq=self.sfreq,
                        n_harmonics=self.n_harmonics,
                    )._harmonic_freqs
                    for chunk in cleaned_chunks
                ]
            )
            removed = self._line_part(removed, harmonics)
            current_data = data - removed

        return {
            "cleaned": current_data,
            "removed": removed,
            "n_removed": sum(c.get("n_removed", 0) for c in all_chunk_metadata),
            "line_freq": line_freqs[0] if line_freqs else 0,
            "line_freqs": tuple(float(freq) for freq in all_freqs_to_process),
            "chunk_info": all_chunk_metadata,
        }

    def _process_segment(self, chunk: np.ndarray, start: int = 0) -> dict:
        """Clean the segment that begins at ``start`` with the spectral-QA retry loop."""
        params = self.adaptive_params or {}
        n_remove_params = params.get("n_remove_params", {})
        qa_params = params.get("qa_params", {})
        hybrid_fallback = params.get("hybrid_fallback", False)

        sigma_init = n_remove_params.get("sigma", self.selection_threshold)
        min_remove = n_remove_params.get("min_remove", self.min_select)
        max_prop_remove = n_remove_params.get("max_prop", self.max_prop_remove)

        target_freq = self._target_freq_ or self.line_freq
        if target_freq is None:
            raise RuntimeError(
                "ZapLine needs a target frequency to clean a segment. Pass "
                "line_freq=..., or use adaptive=True to detect it."
            )

        max_sigma = qa_params.get("max_sigma", 4.0)
        min_sigma = qa_params.get("min_sigma", 2.5)
        # New QA parameters
        max_prop_above = qa_params.get("max_prop_above_upper", 0.005)
        max_prop_below = qa_params.get("max_prop_below_lower", 0.005)
        freq_detect_mult = qa_params.get("freq_detect_mult_fine", 2.0)

        n_channels, n_times = chunk.shape
        epoch_starts = self._epoch_starts
        if epoch_starts is not None:
            inside = (epoch_starts > start) & (epoch_starts < start + n_times)
            epoch_starts = epoch_starts[inside] - start
        fine_freq = find_fine_peak(
            self._epochs(chunk, epoch_starts), self.sfreq, target_freq
        )
        # ZapLine for this chunk. Deriving it from get_params() carries every
        # setting (rank, reg, whiten, nfft, ...) rather than silently dropping
        # whatever this call site forgot to list.
        est = type(self)(
            **{
                **self.get_params(),
                "line_freq": fine_freq,
                "n_select": "auto",
                "threshold": sigma_init,
                "adaptive": False,
                "crossfade": 0.0,
                "line_bandwidth": None,
                # the segment comes from data that are whitened already
                "whiten": False,
                "noise_cov": None,
                "verbose": "WARNING",
            }
        )

        # Adaptive ZapLine owns the segment-level aggregate report; hide the
        # nested DSS fit from the user-facing INFO stream. The decomposition does
        # not depend on the selection, so the retries only re-select components.
        # A segment without a line, which may be flat, needs no decomposition.
        est._epoch_starts = epoch_starts
        spectrum = est._line_spectrum(chunk)
        present = any(est._visible_lines(spectrum))
        broad_peak = not present and est._has_broad_peak(spectrum)
        if present:
            est._fit_dss(chunk, spectrum)
        logger.debug(
            "ZapLine segment: target=%.3g Hz, fine=%.3g Hz, artifact_present=%s.",
            target_freq,
            fine_freq,
            present,
        )

        def select(count):
            """Remove ``count`` components and rate the result."""
            if count != est.n_removed_:
                est._reselect(count)
            cleaned = est._apply_standard_cleaning(chunk)
            cleaned_spectrum = est._line_spectrum(cleaned)
            status = check_spectral_qa(
                cleaned_spectrum,
                self.sfreq,
                fine_freq,
                max_prop_above=max_prop_above,
                max_prop_below=max_prop_below,
                freq_detect_mult=freq_detect_mult,
            )
            departure = line_departure(cleaned_spectrum, self.sfreq, fine_freq)
            # as in standard mode, lines on single channels add components
            on_channels = est._visible_lines(cleaned_spectrum)[1]
            if status == "ok" and count < automatic_count and on_channels:
                status, departure = "weak", np.inf
            logger.debug(
                "ZapLine segment: fine=%.3g Hz, sigma=%.3g, selected=%d, status=%s.",
                fine_freq,
                current_sigma,
                count,
                status,
            )
            return cleaned, status, departure

        current_sigma = sigma_init
        res_n_removed, res_cleaned, status = 0, chunk.copy(), "ok"
        if present:
            # Start from the automatic count, at most max_prop_remove of the channels.
            # While the line is left ("weak") or too much is gone ("strong"), change
            # the threshold, and the count by at least one. Stop at the first count
            # that is "ok" or once one count is too weak and another too strong.
            most = len(est._full_filters_)
            cap = max(int(n_channels * max_prop_remove), min_remove)
            automatic_count = est.n_removed_
            count = min(max(min(automatic_count, cap), min_remove), most)
            tried = {}
            for _retry in range(5):
                tried[count] = select(count)
                status = tried[count][1]
                if status == "ok" or len({entry[1] for entry in tried.values()}) == 2:
                    break
                if status == "weak":
                    current_sigma = max(current_sigma - 0.25, min_sigma)
                    automatic = min(est._count_line_components(current_sigma), cap)
                    count = min(max(count + 1, automatic), most)
                else:
                    current_sigma = min(current_sigma + 0.25, max_sigma)
                    automatic = est._count_line_components(current_sigma)
                    count = min(max(min(count - 1, automatic), min_remove), most)
                if count in tried:
                    break
            # Without an "ok" count, keep the one with the flattest spectrum.
            res_n_removed = min(
                tried, key=lambda n: (tried[n][1] != "ok", tried[n][2], n)
            )
            res_cleaned, status, _ = tried[res_n_removed]
            if est.n_removed_ != res_n_removed:
                est._reselect(res_n_removed)

        line_left = status == "weak"
        if hybrid_fallback and line_left:
            est._epoch_starts = epoch_starts
            res_cleaned = est._by_epoch(
                lambda epoch: apply_hybrid_cleanup(epoch, self.sfreq, fine_freq),
                res_cleaned,
            )
            # the notch is left out where it would remove too much
            line_left = any(est._visible_lines(est._line_spectrum(res_cleaned)))
        elif present and not line_left:
            # as in standard mode, all components together may not reach every line
            line_left = est._has_strong_line(est._line_spectrum(res_cleaned))

        return {
            "cleaned": res_cleaned,
            "n_selected": res_n_removed,
            "eigenvalues": getattr(est, "eigenvalues_", None),
            "patterns": getattr(est, "patterns_", None),
            "filters": getattr(est, "filters_", None),
            # ZapLine-specific diagnostics, carried into segment_results_
            "fine_freq": fine_freq,
            "artifact_present": present,
            "qa_status": status,
            "n_components": len(est._full_filters_) if present else n_channels,
            "line_left": line_left,
            "broad_peak": broad_peak,
        }
