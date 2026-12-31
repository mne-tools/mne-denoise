Fixed ``ASR`` and its variants changing clean epoch ends. Continuous results can change near the end,
around ``AdaptiveASR`` segment and chunk boundaries, and throughout the recording with ``method="riemannian"``.
