"""
LEGACY (frozen for STAT 401 report reproduction).

Poisson-first daily-count workflow. Superseded by ``distribution_estimation`` (negative
binomial primary for overdispersed closure-day counts). 

Notation:
- Poisson rate λ: (MLE/MoM λ̂ = x̄).
- Gamma(α, λ) rate form; SciPy ``gamma(a=α, scale=1/λ)``.
- Proportions: Wald CI, Z statistic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

# ---------------------------------------------------------------------------
# Repo  defaults (mirror EDA.ipynb)
# ---------------------------------------------------------------------------

USECOLS = [
    "Unique Key",
    "Created Date",
    "Closed Date",
    "Agency",
    "Agency Name",
    "Problem (formerly Complaint Type)",
    "Borough",
    "Status",
    "Due Date",
]

PARSE_DATES = ["Created Date", "Closed Date"]
STUDY_CLOSED_START = pd.Timestamp("2025-10-01")
STUDY_CLOSED_END = pd.Timestamp("2025-12-12 23:59:59")
DEFAULT_TAU_DAYS = 7.0


def repo_root() -> Path:
    root = Path.cwd()
    if not (root / "data").is_dir():
        cand = root.parent
        if (cand / "data").is_dir():
            return cand
    return root


def default_csv_path() -> Path:
    data_dir = repo_root() / "data"
    pattern = "311_Service_Requests_from_2020_to_Present_*.csv"
    matches = sorted(data_dir.glob(pattern))
    if matches:
        return matches[-1]
    return data_dir / "311_Service_Requests_from_2020_to_Present_20260407.csv"


# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------


def load_cohort_csv(
    csv_path: Path | None = None,
    closed_start: pd.Timestamp = STUDY_CLOSED_START,
    closed_end: pd.Timestamp = STUDY_CLOSED_END,
) -> pd.DataFrame:
    path = csv_path or default_csv_path()
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df_raw = pd.read_csv(
        path,
        usecols=USECOLS,
        parse_dates=list(PARSE_DATES),
        low_memory=False,
    )
    df_raw["Due Date"] = pd.to_datetime(df_raw["Due Date"], errors="coerce")
    df = df_raw[
        df_raw["Closed Date"].notna()
        & (df_raw["Closed Date"] >= closed_start)
        & (df_raw["Closed Date"] <= closed_end)
    ].copy()
    return df


def add_time_to_close(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["has_closure"] = out["Closed Date"].notna()
    delta = out["Closed Date"] - out["Created Date"]
    out["time_to_close_hours"] = delta.dt.total_seconds() / 3600.0
    out["time_to_close_days"] = out["time_to_close_hours"] / 24.0
    valid = out["has_closure"] & out["time_to_close_hours"].notna()
    nonneg = valid & (out["time_to_close_hours"] >= 0)
    out["nonnegative_duration"] = nonneg
    return out


def add_on_time_indicator(df: pd.DataFrame, tau_days: float = DEFAULT_TAU_DAYS) -> pd.DataFrame:
    out = df.copy()
    if "nonnegative_duration" not in out.columns:
        out = add_time_to_close(out)
    nonneg = out["nonnegative_duration"].fillna(False)
    out["on_time"] = np.where(
        nonneg,
        (out["time_to_close_days"] <= tau_days).astype(float),
        np.nan,
    )
    return out


def daily_counts_by_closed_date(df: pd.DataFrame) -> pd.Series:
    """Daily closure counts X_t (one count per calendar closed day)."""
    closed = df["Closed Date"].dt.normalize()
    return closed.groupby(closed, sort=True).size()


# ---------------------------------------------------------------------------
# Poisson
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoissonFitResult:
    n_days: int
    lambda_hat: float
    mean_daily: float
    var_daily: float
    variance_mean_ratio: float
    lambda_hat_variance_moment: float | None

    @property
    def fisher_information_lambda(self) -> float:
        """Per-observation Fisher information I(λ) = 1/λ ."""
        return 1.0 / self.lambda_hat if self.lambda_hat > 0 else float("nan")

    def cramer_rao_variance_bound_mean(self) -> float:
        """Var(x_bar) ≥ λ/n; equality for Poisson x_bar."""
        if self.lambda_hat <= 0:
            return float("nan")
        return self.lambda_hat / self.n_days


def fit_poisson_counts(counts: np.ndarray) -> PoissonFitResult:
    x = np.asarray(counts, dtype=float).ravel()
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        raise ValueError("counts must be non-empty")
    mean = float(x.mean())
    var = float(x.var(ddof=0))
    vmr = var / mean if mean > 0 else float("nan")
    mu2 = float(np.mean(x**2))
    lam_star = mu2 - mean**2 if np.isfinite(mu2) else float("nan")
    lam_star_out = lam_star if np.isfinite(lam_star) and lam_star >= 0 else None
    return PoissonFitResult(
        n_days=n,
        lambda_hat=mean,
        mean_daily=mean,
        var_daily=var,
        variance_mean_ratio=vmr,
        lambda_hat_variance_moment=lam_star_out,
    )


def poisson_fisher_information(lambda_: float) -> float:
    if lambda_ <= 0:
        return float("nan")
    return 1.0 / lambda_


def poisson_cramer_rao_variance_bound(n: int, lambda_: float) -> float:
    if n <= 0 or lambda_ <= 0:
        return float("nan")
    return 1.0 / (n * poisson_fisher_information(lambda_))


def poisson_lambda_wald_ci_from_sum(
    count_sum: float,
    n_periods: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """
    Large-sample Wald CI for λ using only (sum, n): λ̂ = sum/n, SE = sqrt(λ̂/n).

    For Poisson i.i.d. daily counts, T = sum X_i is sufficient for λ (Fisher–Neyman),
    this CI depends on data only through (sum, n).
    """
    n = int(n_periods)
    if n <= 0:
        raise ValueError("n_periods must be positive")
    lam_hat = float(count_sum) / n
    if lam_hat < 0:
        raise ValueError("count_sum implies negative rate")
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(lam_hat / n) if lam_hat > 0 else 0.0
    return lam_hat - z * se, lam_hat + z * se


def poisson_lambda_wald_ci_from_counts(
    counts: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Same interval as poisson_lambda_wald_ci_from_sum(sum(counts), len(counts))."""
    x = np.asarray(counts, dtype=float).ravel()
    x = x[np.isfinite(x)]
    s = float(x.sum())
    n = int(x.size)
    return poisson_lambda_wald_ci_from_sum(s, n, alpha=alpha)


# ---------------------------------------------------------------------------
# Gamma(α, λ) rate form 
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GammaFitResult:
    alpha: float
    lambda_rate: float
    mean: float
    log_likelihood: float
    method: Literal["mom", "mle"]


def _gamma_log_lik_rate(x: np.ndarray, alpha: float, lambda_rate: float) -> float:
    """Log-likelihood for i.i.d. Gamma(α, λ) with rate λ (Lec10)."""
    x = np.asarray(x, dtype=float)
    x = x[x > 0]
    n = x.size
    if n == 0 or alpha <= 0 or lambda_rate <= 0:
        return float("-inf")
    return float(
        -n * special.gammaln(alpha)
        + n * alpha * np.log(lambda_rate)
        + (alpha - 1.0) * np.sum(np.log(x))
        - lambda_rate * np.sum(x)
    )


def fit_gamma_mom(x: np.ndarray) -> GammaFitResult:
    """
    Method of moments,
    σ̂² = (1/n) Σ(X_i - X̄)²,  λ̂ = X̄/σ̂²,  α̂ = X̄²/σ̂².
    """
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0)]
    n = arr.size
    if n < 2:
        raise ValueError("need at least two positive observations for Gamma MoM")
    xbar = float(arr.mean())
    sig2 = float(((arr - xbar) ** 2).mean())
    if sig2 <= 0:
        raise ValueError("sample variance is zero; MoM undefined")
    lam = xbar / sig2
    alpha = xbar**2 / sig2
    ll = _gamma_log_lik_rate(arr, alpha, lam)
    return GammaFitResult(
        alpha=alpha,
        lambda_rate=lam,
        mean=alpha / lam,
        log_likelihood=ll,
        method="mom",
    )


def _gamma_mle_profile_root_equation(alpha: float, xbar: float, mean_log_x: float) -> float:
    """
    0 = -nψ(α) + n log(λ) + Σ log x_i with λ = α/x̄
    ⇒ ψ(α) = log(α) - log(x̄) + (1/n)Σ log x_i.
    Root of f(α) = ψ(α) - log(α) + log(x̄) - mean_log_x.
    """
    if alpha <= 0:
        return float("nan")
    return float(special.digamma(alpha) - np.log(alpha) + np.log(xbar) - mean_log_x)


def fit_gamma_mle(x: np.ndarray) -> GammaFitResult:
    """
    MLE: λ̂ = α̂ / x̄; α̂ solves ψ(α) = log(α) - log(x̄) + mean(log x).
    """
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0)]
    n = arr.size
    if n < 1:
        raise ValueError("need at least one positive observation")
    xbar = float(arr.mean())
    mean_log_x = float(np.mean(np.log(arr)))
    if xbar <= 0:
        raise ValueError("invalid sample mean")

    def f(a: float) -> float:
        return _gamma_mle_profile_root_equation(a, xbar, mean_log_x)

    lo, hi = 1e-6, 1e6
    try:
        v_lo, v_hi = f(lo), f(hi)
        if not (np.isfinite(v_lo) and np.isfinite(v_hi)) or v_lo * v_hi > 0:
            mom = fit_gamma_mom(arr)
            lo = max(1e-6, 0.5 * mom.alpha)
            hi = max(lo * 2, 2.0 * mom.alpha, 1.0)
            v_lo, v_hi = f(lo), f(hi)
            if v_lo * v_hi > 0:
                hi = min(1e6, max(hi, 10 * mom.alpha))
                v_hi = f(hi)
        alpha_hat = float(optimize.brentq(f, lo, hi, maxiter=500))
    except ValueError:
        alpha_hat = float(optimize.root_scalar(f, bracket=(1e-4, 1e5), method="brentq").root)

    lambda_hat = alpha_hat / xbar
    ll = _gamma_log_lik_rate(arr, alpha_hat, lambda_hat)
    return GammaFitResult(
        alpha=alpha_hat,
        lambda_rate=lambda_hat,
        mean=alpha_hat / lambda_hat,
        log_likelihood=ll,
        method="mle",
    )


# ---------------------------------------------------------------------------
# Bernoulli / proportions 
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProportionSummary:
    n: int
    y_count: int
    p_hat: float
    var_p_hat_plugin: float


def proportion_moments_summary(y: np.ndarray) -> ProportionSummary:
    arr = np.asarray(y, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        raise ValueError("y must be non-empty")
    y_count = int(np.sum(arr != 0))
    p_hat = y_count / n
    var_plugin = p_hat * (1.0 - p_hat) / n
    return ProportionSummary(
        n=n,
        y_count=y_count,
        p_hat=p_hat,
        var_p_hat_plugin=var_plugin,
    )


def proportion_wald_ci(y: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """p̂ ± z_{α/2} sqrt(p̂(1-p̂)/n)."""
    s = proportion_moments_summary(y)
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(s.var_p_hat_plugin) if s.var_p_hat_plugin > 0 else 0.0
    return s.p_hat - z * se, s.p_hat + z * se


def proportion_z_statistic(y_count: int, n: int, p0: float) -> float:
    """ Z = (Y/n - p0) / sqrt(p0(1-p0)/n) under H0."""
    if n <= 0 or not (0 < p0 < 1):
        return float("nan")
    se = np.sqrt(p0 * (1.0 - p0) / n)
    if se == 0:
        return float("nan")
    return (y_count / n - p0) / se


def two_proportion_wald_ci(
    y1: np.ndarray,
    y2: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """(p̂1 - p̂2) ± z sqrt(p̂1(1-p̂1)/n1 + p̂2(1-p̂2)/n2)."""
    s1 = proportion_moments_summary(y1)
    s2 = proportion_moments_summary(y2)
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(s1.var_p_hat_plugin + s2.var_p_hat_plugin)
    diff = s1.p_hat - s2.p_hat
    return diff - z * se, diff + z * se


# ---------------------------------------------------------------------------
# Monte Carlo 
# ---------------------------------------------------------------------------


def monte_carlo_gamma_estimators(
    alpha: float,
    lambda_rate: float,
    n: int,
    n_reps: int,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """
    Draw Gamma(α, λ) with rate λ; each rep: MoM and MLE (profile).
    Returns arrays and empirical bias / var / MSE for α and λ.
    """
    if rng is None:
        rng = np.random.default_rng()
    scale = 1.0 / lambda_rate
    alpha_mom = np.empty(n_reps)
    lam_mom = np.empty(n_reps)
    alpha_mle = np.empty(n_reps)
    lam_mle = np.empty(n_reps)
    for i in range(n_reps):
        x = rng.gamma(shape=alpha, scale=scale, size=n)
        try:
            gm = fit_gamma_mom(x)
            alpha_mom[i] = gm.alpha
            lam_mom[i] = gm.lambda_rate
        except ValueError:
            alpha_mom[i] = np.nan
            lam_mom[i] = np.nan
        try:
            gml = fit_gamma_mle(x)
            alpha_mle[i] = gml.alpha
            lam_mle[i] = gml.lambda_rate
        except ValueError:
            alpha_mle[i] = np.nan
            lam_mle[i] = np.nan

    def _summ(name: str, est: np.ndarray, truth: float) -> dict[str, float]:
        e = est[np.isfinite(est)]
        if e.size == 0:
            return {"bias": float("nan"), "var": float("nan"), "mse": float("nan")}
        bias = float(np.mean(e) - truth)
        var = float(np.var(e, ddof=1)) if e.size > 1 else 0.0
        mse = float(np.mean((e - truth) ** 2))
        return {"bias": bias, "var": var, "mse": mse}

    return {
        "alpha_mom": alpha_mom,
        "lambda_mom": lam_mom,
        "alpha_mle": alpha_mle,
        "lambda_mle": lam_mle,
        "summary_alpha_mom": _summ("alpha_mom", alpha_mom, alpha),
        "summary_lambda_mom": _summ("lambda_mom", lam_mom, lambda_rate),
        "summary_alpha_mle": _summ("alpha_mle", alpha_mle, alpha),
        "summary_lambda_mle": _summ("lambda_mle", lam_mle, lambda_rate),
    }


def monte_carlo_poisson_lambda_bar(
    lambda_true: float,
    n_days: int,
    n_reps: int,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Empirical variance of x̄ vs Cramér–Rao bound λ/n ."""
    if rng is None:
        rng = np.random.default_rng()
    means = np.empty(n_reps)
    for i in range(n_reps):
        x = rng.poisson(lam=lambda_true, size=n_days)
        means[i] = x.mean()
    emp_var = float(np.var(means, ddof=1)) if n_reps > 1 else 0.0
    cr_bound = poisson_cramer_rao_variance_bound(n_days, lambda_true)
    return {
        "empirical_var_mean": emp_var,
        "cramer_rao_bound": cr_bound,
        "ratio_empirical_over_cr": emp_var / cr_bound if cr_bound > 0 else float("nan"),
    }


def simulate_proportion_test_power(
    p_alt: float,
    p0: float,
    n: int,
    alpha: float = 0.05,
    side: Literal["two", "greater", "less"] = "two",
    n_sims: int = 10_000,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Fix rejection rule from H0, estimate P(reject | p = p_alt).
    Z = (Y/n - p0) / sqrt(p0(1-p0)/n).
    """
    if rng is None:
        rng = np.random.default_rng()
    if side == "two":
        z_crit = stats.norm.ppf(1 - alpha / 2)
    elif side == "greater":
        z_crit = stats.norm.ppf(1 - alpha)
    else:
        z_crit = stats.norm.ppf(alpha)

    reject = 0
    for _ in range(n_sims):
        y_count = int(rng.binomial(n, p_alt))
        z = proportion_z_statistic(y_count, n, p0)
        if not np.isfinite(z):
            continue
        if side == "two" and abs(z) > z_crit:
            reject += 1
        elif side == "greater" and z > z_crit:
            reject += 1
        elif side == "less" and z < z_crit:
            reject += 1
    return reject / n_sims


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------


def _main() -> None:
    rng = np.random.default_rng(401)
    csv = default_csv_path()
    print("=== NYC 311 distribution_estimation.py (STAT 401) ===\n")

    if csv.exists():
        print(f"Loading cohort from {csv} ...")
        df = load_cohort_csv(csv)
        df = add_on_time_indicator(add_time_to_close(df), tau_days=DEFAULT_TAU_DAYS)
        daily = daily_counts_by_closed_date(df)
        pois = fit_poisson_counts(daily.values)
        print("\n--- Poisson (daily counts by Closed Date) ---")
        print(f"  n_days = {pois.n_days}")
        print(f"  lambda_hat (mean) = {pois.lambda_hat:.4f}")
        print(f"  variance/mean = {pois.variance_mean_ratio:.4f}")
        if pois.lambda_hat_variance_moment is not None:
            print(f"  lambda_hat (var-moment) = {pois.lambda_hat_variance_moment:.4f}")
        lo, hi = poisson_lambda_wald_ci_from_counts(daily.values)
        lo2, hi2 = poisson_lambda_wald_ci_from_sum(daily.sum(), len(daily))
        print(f"  Wald CI for lambda (from counts)  : [{lo:.4f}, {hi:.4f}]")
        print(f"  Wald CI for lambda (sum,n only) : [{lo2:.4f}, {hi2:.4f}]")

        ttc = df.loc[df["nonnegative_duration"], "time_to_close_days"].astype(float).values
        print("\n--- Gamma time-to-close (days, positive) ---")
        print(f"  n = {ttc.size:,}")
        try:
            gm = fit_gamma_mom(ttc)
            print(f"  MoM: alpha = {gm.alpha:.4f}, lambda (rate) = {gm.lambda_rate:.6f}, mean = {gm.mean:.4f}")
        except ValueError as e:
            print(f"  MoM failed: {e}")
        try:
            gml = fit_gamma_mle(ttc)
            print(
                f"  MLE: alpha = {gml.alpha:.4f}, lambda (rate) = {gml.lambda_rate:.6f}, "
                f"mean = {gml.mean:.4f}, logLik = {gml.log_likelihood:.2f}"
            )
        except ValueError as e:
            print(f"  MLE failed: {e}")

        y = df.loc[df["nonnegative_duration"], "on_time"].dropna().values
        print("\n--- On-time (tau = 7 days) ---")
        ps = proportion_moments_summary(y)
        print(f"  n = {ps.n}, y = {ps.y_count}, p_hat = {ps.p_hat:.4f}")
        wlo, whi = proportion_wald_ci(y)
        print(f"  Wald 95% CI for p: [{wlo:.4f}, {whi:.4f}]")
    else:
        print(f"CSV not found at {csv}; skipping data diagnostics.\n")

    print("\n--- Monte Carlo (small demo, seed=401) ---")
    alpha_s, lam_s = 3.0, 0.5
    mc_g = monte_carlo_gamma_estimators(alpha_s, lam_s, n=200, n_reps=2000, rng=rng)
    print(f"  Gamma truth alpha={alpha_s}, lambda={lam_s}, n=200, reps=2000")
    print(f"  MoM alpha: bias={mc_g['summary_alpha_mom']['bias']:.4f}, MSE={mc_g['summary_alpha_mom']['mse']:.4f}")
    print(f"  MLE alpha: bias={mc_g['summary_alpha_mle']['bias']:.4f}, MSE={mc_g['summary_alpha_mle']['mse']:.4f}")

    mc_p = monte_carlo_poisson_lambda_bar(10.0, n_days=73, n_reps=5000, rng=rng)
    print(f"  Poisson lambda=10, n_days=73: empirical Var(x̄)={mc_p['empirical_var_mean']:.6f}, CR={mc_p['cramer_rao_bound']:.6f}")

    pow_two = simulate_proportion_test_power(
        p_alt=0.55, p0=0.5, n=500, alpha=0.05, side="two", n_sims=5000, rng=rng
    )
    print(f"  Power (two-sided Z, p_alt=0.55, p0=0.5, n=500, sims=5000): {pow_two:.3f}")


if __name__ == "__main__":
    _main()
