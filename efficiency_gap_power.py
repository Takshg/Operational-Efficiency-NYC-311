from __future__ import annotations


"""
Efficiency-gap inference: two-sample pooled z-test for on-time proportions and Monte Carlo power.

This module is separate from ``distribution_estimation`` so the report can cite a single place
for §4D-style “detect an efficiency gap of a chosen magnitude” without mixing it into the
main pipeline.

Setup: Two independent groups (e.g. borough A vs B, or high-load vs low-load days). Let
``p1``, ``p2`` be true probabilities of on-time closure (``Y_i = 1``). The pooled
two-proportion z-test uses ``H0: p1 = p2`` (two-sided by default).

Power: Under fixed alternatives ``(p1, p2)``, simulate ``Binomial(n_i, p_i)`` counts and
empirically estimate ``P(reject H0)``. Report Monte Carlo power only at realistic sample
sizes chosen for study design; full-cohort sizes are not used as a power summary.

Run: ``python efficiency_gap_power.py``
"""

"""
Outputs:
=== Efficiency gap: pooled two-proportion z-test (sketch) ===

H0: p1 = p2 for on-time rates; two-sided normal-based p-value.

Small sample data (n=100 each):
  p̂1 = 0.45, p̂2 = 0.60,  z = -2.124,  p = 0.0337

=== Power simulation (Monte Carlo, Binomial counts) ===

Grid: n1=n2 ∈ {100, 500, 1000}; Δ ∈ {0, 0.02, 0.05, 0.10}; α=0.05; 8000 sims/cell.

Baseline p2 = cohort pooled on-time rate if CSV exists, else 0.85.
"""



from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from distribution_estimation import (
    add_on_time_indicator,
    add_time_to_close,
    daily_counts_by_closed_date,
    default_csv_path,
    load_cohort_csv,
    proportion_moments_summary,
    two_proportion_wald_ci,
    two_proportion_z_test_twosided,
)


def pooled_two_proportion_z_twosided_from_counts(
    y1: int,
    n1: int,
    y2: int,
    n2: int,
) -> tuple[float, float]:
    """
    Pooled two-proportion z-test from sufficient statistics only (fast for power loops).

    H0: p1 = p2. Returns (z_statistic, two-sided approximate normal p-value).
    """
    if n1 <= 0 or n2 <= 0:
        return float("nan"), float("nan")
    if not (0 <= y1 <= n1 and 0 <= y2 <= n2):
        raise ValueError("counts must satisfy 0 <= y <= n")
    p1_hat = y1 / n1
    p2_hat = y2 / n2
    p_pool = (y1 + y2) / (n1 + n2)
    if p_pool <= 0 or p_pool >= 1:
        return float("nan"), float("nan")
    se = float(np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    if se == 0:
        return float("nan"), float("nan")
    z = (p1_hat - p2_hat) / se
    pval = float(2.0 * stats.norm.sf(abs(z)))
    return float(z), pval


def reject_h0_twosided_from_counts(
    y1: int,
    n1: int,
    y2: int,
    n2: int,
    *,
    alpha: float = 0.05,
) -> bool:
    """Reject H0: p1 = p2 if two-sided p-value < alpha (normal approximation)."""
    _, pval = pooled_two_proportion_z_twosided_from_counts(y1, n1, y2, n2)
    if not np.isfinite(pval):
        return False
    return pval < alpha


@dataclass(frozen=True)
class EfficiencyGapTestResult:
    """Observed two-sample on-time comparison (arrays of 0/1)."""

    n1: int
    n2: int
    y_count1: int
    y_count2: int
    p_hat1: float
    p_hat2: float
    diff_hat: float
    z_statistic: float
    p_value_twosided: float
    wald_ci_diff_lo: float
    wald_ci_diff_hi: float
    reject_h0_twosided: bool


def efficiency_gap_hypothesis_test(
    y1: np.ndarray,
    y2: np.ndarray,
    *,
    alpha: float = 0.05,
) -> EfficiencyGapTestResult:
    """
    Full test summary using the same definitions as ``distribution_estimation`` (Wald CI +
    pooled z-test on 0/1 vectors).
    """
    s1 = proportion_moments_summary(y1)
    s2 = proportion_moments_summary(y2)
    z, pval = two_proportion_z_test_twosided(y1, y2)
    lo, hi = two_proportion_wald_ci(y1, y2, alpha=alpha)
    return EfficiencyGapTestResult(
        n1=s1.n,
        n2=s2.n,
        y_count1=s1.y_count,
        y_count2=s2.y_count,
        p_hat1=s1.p_hat,
        p_hat2=s2.p_hat,
        diff_hat=s1.p_hat - s2.p_hat,
        z_statistic=z,
        p_value_twosided=pval,
        wald_ci_diff_lo=lo,
        wald_ci_diff_hi=hi,
        reject_h0_twosided=pval < alpha if np.isfinite(pval) else False,
    )


def power_two_proportion_z_twosided(
    p1: float,
    p2: float,
    n1: int,
    n2: int,
    *,
    alpha: float = 0.05,
    n_sims: int = 10_000,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Monte Carlo power of the pooled two-sided z-test at sample sizes ``n1``, ``n2`` when the
    true on-time probabilities are ``p1`` and ``p2``.

    Vectorized: ``y1 ~ Binomial(n1, p1)``, ``y2 ~ Binomial(n2, p2)`` for each replicate;
    reject if two-sided normal p-value ``< alpha``.
    """
    if rng is None:
        rng = np.random.default_rng()
    p1 = float(np.clip(p1, 1e-12, 1.0 - 1e-12))
    p2 = float(np.clip(p2, 1e-12, 1.0 - 1e-12))
    y1 = rng.binomial(n1, p1, size=n_sims)
    y2 = rng.binomial(n2, p2, size=n_sims)
    p1_hat = y1 / n1
    p2_hat = y2 / n2
    p_pool = (y1 + y2) / (n1 + n2)
    # avoid log(0) in edge cases
    p_pool = np.clip(p_pool, 1e-15, 1.0 - 1e-15)
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    z = np.where(se > 0, (p1_hat - p2_hat) / se, 0.0)
    pvals = 2.0 * stats.norm.sf(np.abs(z))
    return float(np.mean(pvals < alpha))


def power_for_gap_vs_baseline(
    p_baseline: float,
    delta: float,
    n1: int,
    n2: int,
    *,
    alpha: float = 0.05,
    n_sims: int = 10_000,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Convenience: set ``p2 = p_baseline`` and ``p1 = p_baseline + delta`` (clipped to (0, 1)).

    Positive ``delta`` means group 1 is more on-time than group 2 on average.
    """
    p2 = float(np.clip(p_baseline, 1e-12, 1.0 - 1e-12))
    p1 = float(np.clip(p_baseline + delta, 1e-12, 1.0 - 1e-12))
    return power_two_proportion_z_twosided(
        p1, p2, n1, n2, alpha=alpha, n_sims=n_sims, rng=rng
    )


def rq2_load_split_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Build (y_high_load, y_low_load) on-time indicators using the same median split as
    ``print_rq2_median_load_on_time`` in ``distribution_estimation``.
    """
    daily = daily_counts_by_closed_date(df)
    med = float(daily.median())
    day_count = df["Closed Date"].dt.normalize().map(daily)
    high = day_count > med
    base = df["nonnegative_duration"].fillna(False) & df["on_time"].notna() & day_count.notna()
    y_hi = df.loc[base & high, "on_time"].astype(float).to_numpy()
    y_lo = df.loc[base & ~high, "on_time"].astype(float).to_numpy()
    if y_hi.size == 0 or y_lo.size == 0:
        return None
    return y_hi, y_lo


def print_observed_rq2_load_split_test(
    csv_path: Path | None = None,
    *,
    alpha: float = 0.05,
) -> None:
    """
    Load cohort, run RQ2-style median load split, print the observed pooled z-test and Wald CI.

    Does not run Monte Carlo power at the actual group sizes. Use
    ``power_for_gap_vs_baseline`` at realistic n for design-style power (see ``_main``).
    """
    path = csv_path or default_csv_path()
    if not path.exists():
        print(f"No CSV at {path}; skip observed RQ2 summary.")
        return
    df = load_cohort_csv(path)
    df = add_on_time_indicator(add_time_to_close(df))
    pair = rq2_load_split_arrays(df)
    if pair is None:
        print("RQ2 split failed (empty group).")
        return
    y_hi, y_lo = pair
    res = efficiency_gap_hypothesis_test(y_hi, y_lo, alpha=alpha)
    print("=== Observed RQ2 (median load split, on-time): hypothesis test only ===\n")
    print(f"  n_high = {res.n1:,},  n_low = {res.n2:,}")
    print(f"  p̂_high = {res.p_hat1:.4f},  p̂_low = {res.p_hat2:.4f},  diff = {res.diff_hat:+.4f}")
    print(f"  z = {res.z_statistic:.3f},  two-sided p ≈ {res.p_value_twosided:.3e}")
    print(
        f"  Wald {100 * (1 - alpha):.0f}% CI (p_high − p_low): "
        f"[{res.wald_ci_diff_lo:.4f}, {res.wald_ci_diff_hi:.4f}]"
    )
    print(
        "\n  (Design power uses realistic n via power_for_gap_vs_baseline; see this script's grid "
        "or Analysis_Report §6.)"
    )


def _main() -> None:
    rng = np.random.default_rng(401)
    alpha = 0.05

    print("=== Efficiency gap: pooled two-proportion z-test (sketch) ===\n")
    print("H0: p1 = p2 for on-time rates; two-sided normal-based p-value.\n")

    # Small example: small samples
    y_a = np.array([1.0] * 45 + [0.0] * 55)
    y_b = np.array([1.0] * 60 + [0.0] * 40)
    toy = efficiency_gap_hypothesis_test(y_a, y_b, alpha=alpha)
    print("Small sample data (n=100 each):")
    print(f"  p̂1 = {toy.p_hat1:.2f}, p̂2 = {toy.p_hat2:.2f},  z = {toy.z_statistic:.3f},  p = {toy.p_value_twosided:.4f}\n")

    print("=== Power simulation (Monte Carlo, Binomial counts) ===\n")
    print("Grid: n1=n2 ∈ {100, 500, 1000}; Δ ∈ {0, 0.02, 0.05, 0.10}; α=0.05; 8000 sims/cell.\n")
    print("Baseline p2 = cohort pooled on-time rate if CSV exists, else 0.85.\n")

    csv = default_csv_path()
    if csv.exists():
        df = load_cohort_csv(csv)
        df = add_on_time_indicator(add_time_to_close(df))
        v = df["nonnegative_duration"].fillna(False) & df["on_time"].notna()
        p2_baseline = float(df.loc[v, "on_time"].astype(float).mean())
    else:
        p2_baseline = 0.85
    print(f"  Baseline p2 = {p2_baseline:.4f}\n")

    n_list = (100, 500, 1000)
    deltas_pw = (0.0, 0.02, 0.05, 0.10)
    hdr = "  ".join(f"Δ={d:.2f}" for d in deltas_pw)
    print(f"{'n1=n2':>8}  {hdr}")
    for n in n_list:
        parts = []
        for d in deltas_pw:
            pw = power_for_gap_vs_baseline(
                p2_baseline, d, n, n, alpha=alpha, n_sims=8000, rng=rng
            )
            parts.append(f"{pw:.3f}")
        print(f"{n:>8}  " + "  ".join(parts))
    print("\n  Δ = 0 column is empirical Type I rate under H0 (should be near α).\n")

    if csv.exists():
        print_observed_rq2_load_split_test(csv_path=csv, alpha=alpha)
    else:
        print(f"(No data file at {csv}; skipping observed RQ2 summary.)")


if __name__ == "__main__":
    _main()
