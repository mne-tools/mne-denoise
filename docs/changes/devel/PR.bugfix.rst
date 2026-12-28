Changed how ``ZapLine`` separates the line from other activity, which removes less of the
signal. Its smoother is now centred, and the line is measured at its exact frequency in
overlapping Hann-windowed blocks. The default ``nfft`` of ``ZapLine`` and ``LineNoiseBias``
is now 2 s instead of 1024 samples. Epochs are smoothed and measured one by one, and the
edges of the data are treated like the rest.
Revised ``n_select="auto"`` of ``ZapLine``. It now checks the spectrum for a narrow peak
at the line frequency before it removes anything, and then removes the fewest components
that leave no visible line. Recordings without a line, brain rhythms more than about 3 Hz
wide around the line frequency, and short recordings with many channels lose components much
less often. In epochs shorter than 1 s such rhythms still look like a line. Lines that are
more than about 1 Hz wide or, if weak, 0.3 Hz or more from ``line_freq`` can now be left in,
the former with a warning. When every channel has its own line, more components are removed
than before. New warnings tell when a line stays visible or most components are removed.
Fixed ``ZapLine`` for parameters changed with ``set_params``, for a second fit with other
data, and for NumPy integers. Impossible settings such as a ``line_freq`` at or above the
Nyquist frequency, NaN, and unknown ``adaptive_params`` now give an error or a warning.
Fixed adaptive ``ZapLine`` for few channels, flat or short segments, lines close to the
Nyquist frequency, separate epochs, ``noise_cov``, ``segmenter``, and ``min_remove``.
Fixed the ``ZapLine`` preview of ``plot_component_selector`` for epochs and with
``line_bandwidth``.
