Fixed ``ZapLine`` ignoring parameters changed with ``set_params``, and ``ZapLine`` and ``DSS`` ignoring
a NumPy-integer ``rank`` or ``nkeep``; ``ZapLine`` now rejects a ``line_freq`` at or above ``sfreq / 2``.
