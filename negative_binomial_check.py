"""
Deprecated entry point — use ``distribution_estimation`` instead.

Poisson vs negative binomial for daily closure counts now lives in
``distribution_estimation.run_closure_count_comparison`` and
``distribution_estimation.fit_negbinom_counts_mle``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

from distribution_estimation import (
    fit_negbinom_counts_mle,
    fit_poisson_count_mle,
    negbinom_mom_params,
    run_closure_count_comparison,
)

# Back-compat names (old script API)
fit_poisson_counts_mle = fit_poisson_count_mle
negbinom_mom_init = negbinom_mom_params


def run(csv_path: Path | None = None) -> None:
    warnings.warn(
        "negative_binomial_check.run() is deprecated; use "
        "distribution_estimation.run_closure_count_comparison() or run `python distribution_estimation.py`.",
        DeprecationWarning,
        stacklevel=2,
    )
    run_closure_count_comparison(csv_path)


if __name__ == "__main__":
    warnings.warn(
        "Run `python distribution_estimation.py` for the full pipeline; this file is a thin wrapper.",
        DeprecationWarning,
        stacklevel=2,
    )
    run_closure_count_comparison()
