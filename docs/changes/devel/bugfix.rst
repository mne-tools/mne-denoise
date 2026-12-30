Fixed ``FixedWindowSegmenter`` looping forever when ``window_len`` is shorter than one
sample: it now raises a ``ValueError``.
