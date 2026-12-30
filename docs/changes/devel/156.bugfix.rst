Fixed ``IterativeDSS`` and ``iterative_dss`` with ``method="deflation"`` and ``beta``: the
second and later components could fall back onto one already found and still be
reported as converged.
