"""Spectral bias functions for DSS."""

from __future__ import annotations

import numpy as np
from scipy import signal

from ..._filtering import design_butter_sos
from ..._validation import check_positive_integer, check_positive_real
from .base import LinearDenoiser


class BandpassBias(LinearDenoiser):
    """Bandpass-filter bias for DSS.

    Parameters
    ----------
    freq_band : tuple of float
        Lower and upper passband edges in Hz.
    sfreq : float
        Sampling frequency in Hz.
    order : int, default=4
        Butterworth filter order.
    method : {"butter"}, default="butter"
        Filter design method. Only the Butterworth design is implemented.
    """

    def __init__(
        self,
        freq_band: tuple[float, float],
        sfreq: float,
        *,
        order: int = 4,
        method: str = "butter",
    ) -> None:
        self.freq_band = freq_band
        self.sfreq = sfreq
        self.order = order
        self.method = method

        # Pre-compute filter coefficients
        self._b: np.ndarray | None = None
        self._a: np.ndarray | None = None
        self._sos: np.ndarray | None = None
        self._design_filter()

    def _design_filter(self) -> None:
        """Design the bandpass filter."""
        low, high = self.freq_band
        nyq = self.sfreq / 2

        if low <= 0:
            raise ValueError(f"Low frequency must be > 0, got {low}")
        if high >= nyq:
            raise ValueError(f"High frequency ({high}) must be < Nyquist ({nyq})")

        if self.method == "butter":
            # Use second-order sections for stability
            self._sos = design_butter_sos(self.order, [low, high], "band", self.sfreq)
        else:
            raise ValueError(f"Unknown filter method: {self.method}")

    def apply(self, data: np.ndarray) -> np.ndarray:
        """Apply the bandpass bias.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_times) or (n_channels, n_times, n_epochs)
            Channel-first data.

        Returns
        -------
        ndarray
            Bandpass-filtered data with the input shape.
        """
        if data.ndim not in (2, 3):
            raise ValueError(f"Data must be 2D or 3D, got {data.ndim}D")
        # sosfiltfilt filters along `axis` independently of the other axes,
        # so a 3D (n_channels, n_times, n_epochs) array needs no per-epoch loop.
        return signal.sosfiltfilt(self._sos, data, axis=1)


class LineNoiseBias(LinearDenoiser):
    """Line-frequency bias using IIR or FFT selection.

    Parameters
    ----------
    freq : float
        Fundamental line frequency in Hz.
    sfreq : float
        Sampling frequency in Hz.
    method : {"fft", "iir"}, default="fft"
        Project blocks of data on the line frequencies, or use a narrow IIR bandpass.
    n_harmonics : int or None, default=None
        Number of harmonics in FFT mode; ``None`` includes valid harmonics below
        Nyquist.
    bandwidth : float, default=1.0
        IIR bandpass width in Hz.
    order : int, default=4
        IIR bandpass order.
    nfft : int or None, default=None
        Block length in samples; ``None`` uses blocks of 2 s. Longer blocks follow
        changes in the strength of the line less well, and shorter blocks also
        contain brain activity at frequencies near the line.
    overlap : float, default=0.5
        Overlap of consecutive blocks as a fraction of ``nfft``, from 0 to
        below 1.

    Notes
    -----
    FFT mode cuts the data into overlapping blocks of length ``nfft``, applies a
    Hann window, keeps the Fourier coefficient at each harmonic, and adds the
    blocks up again. Windowing and overlap follow NoiseTools (``nt_bias_fft``),
    which sums the covariance over the blocks instead of adding up the blocks.
    Without a window, strong activity away from the line leaks into the result.

    The coefficients are those at the exact line frequencies. NoiseTools takes the
    FFT bins closest to them, and loses part of the line when it lies between two
    bins. DSS then mixes brain activity into the components of a strong line. The
    first and last half block are attenuated, because their blocks reach beyond the
    data. Three-dimensional channel-first input is processed epoch by epoch. IIR
    mode uses :class:`BandpassBias` around the fundamental frequency.
    """

    def __init__(
        self,
        freq: float,
        sfreq: float,
        *,
        method: str = "fft",
        n_harmonics: int | None = None,
        bandwidth: float = 1.0,
        order: int = 4,
        nfft: int | None = None,
        overlap: float = 0.5,
    ) -> None:
        check_positive_real(freq, name="freq")
        check_positive_real(sfreq, name="sfreq")
        if nfft is not None:
            check_positive_integer(nfft, name="nfft")
        self.freq = freq
        self.sfreq = sfreq
        self.method = method
        self.n_harmonics = n_harmonics
        self.bandwidth = bandwidth
        self.order = order
        self.nfft = nfft
        self.overlap = overlap
        self._matrices = None  # those of the last block length, for many epochs

        if method == "iir":
            low = freq - bandwidth / 2
            high = freq + bandwidth / 2
            self._bandpass = BandpassBias(
                freq_band=(low, high), sfreq=sfreq, order=order
            )
        elif method == "fft":
            # FFT setup logic
            nyquist = sfreq / 2
            if n_harmonics is None:
                self.n_harmonics = int(np.floor(nyquist / freq))
            else:
                max_harmonics = int(np.floor(nyquist / freq))
                self.n_harmonics = min(n_harmonics, max_harmonics)

            self._harmonic_freqs = np.array(
                [freq * (h + 1) for h in range(self.n_harmonics)]
            )
            self._harmonic_freqs = self._harmonic_freqs[self._harmonic_freqs < nyquist]
            self.n_harmonics = len(self._harmonic_freqs)
        else:
            raise ValueError(f"Unknown method '{method}', must be 'fft' or 'iir'.")
        if not 0 <= overlap < 1:
            raise ValueError(f"overlap must be from 0 to below 1, got {overlap}.")

    def apply(self, data: np.ndarray) -> np.ndarray:
        """Apply the configured line-frequency bias.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_times) or (n_channels, n_times, n_epochs)
            Channel-first data.

        Returns
        -------
        ndarray
            Selected line-frequency content with the input shape.
        """
        if self.method == "iir":
            return self._bandpass.apply(data)
        elif self.method == "fft":
            return self._apply_fft(data)
        return data

    def _apply_fft(self, data: np.ndarray) -> np.ndarray:
        """Apply FFT-based harmonic bias."""
        if data.ndim == 3:
            n_channels, n_times, n_epochs = data.shape
            biased = np.zeros(data.shape)
            for ep in range(n_epochs):
                biased[:, :, ep] = self._apply_fft_2d(data[:, :, ep])
            return biased
        elif data.ndim == 2:
            return self._apply_fft_2d(data)
        else:
            raise ValueError(f"Data must be 2D or 3D, got {data.ndim}D")

    def _projection(self, nfft: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the matrices from a block to its harmonics and back."""
        if self._matrices is None or len(self._matrices[0]) != nfft:
            window = signal.get_window("hann", nfft)
            phase = 2 * np.pi * np.outer(self._harmonic_freqs, np.arange(nfft))
            phase /= self.sfreq
            waves = np.stack([np.cos(phase), np.sin(phase)], axis=1)
            # Weighted least squares per harmonic. Sine and cosine are orthogonal
            # within a block, except close to the Nyquist frequency.
            gram = (waves * window) @ waves.transpose(0, 2, 1)
            synthesis = np.linalg.pinv(gram, rcond=1e-6, hermitian=True) @ waves
            self._matrices = (
                (waves * window).reshape(-1, nfft).T,
                synthesis.reshape(-1, nfft),
            )
        return self._matrices

    def _apply_fft_2d(self, data: np.ndarray) -> np.ndarray:
        """Keep the harmonics of overlapping Hann-windowed blocks."""
        n_times = data.shape[1]
        nfft = int(round(2 * self.sfreq)) if self.nfft is None else self.nfft
        nfft = min(int(nfft), n_times)
        step = max(1, int(round(nfft * (1 - self.overlap))))
        analysis, synthesis = self._projection(nfft)

        # Blocks reach beyond both ends, so that the first and last samples are not
        # covered by fewer blocks than the others.
        biased = np.zeros(data.shape)
        n_blocks = np.zeros(n_times)
        for start in range(step - nfft, n_times, step):
            inside = slice(max(start, 0), min(start + nfft, n_times))
            part = slice(inside.start - start, inside.stop - start)
            biased[:, inside] += (data[:, inside] @ analysis[part]) @ synthesis[:, part]
            n_blocks[inside] += 1
        biased /= n_blocks
        return biased
