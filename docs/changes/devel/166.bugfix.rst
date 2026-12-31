Fixed ASR (all variants) returning values about 1e14 times too large when it rejected a
component. This happened with more than 25 channels and OpenBLAS 0.3.34, which comes with
recent NumPy versions.
