"""
Distribution fitting and simulation for NYC 311 operational efficiency (STAT 401).

Daily closure counts ``X_t``: a working marginal negative binomial (SciPy
``nbinom``) captures overdispersion (variance ≫ mean; Poisson pins variance to the mean).
Days are not modeled as a full temporal process (weekday structure, autocorrelation,
etc.); i.i.d. NB is a convenient dispersion model, not a claim that counts are
generated as NB draws from an independent daily process. Poisson stays as a baseline
rate and for sufficiency/Wald notes.

Time-to-close ``T_i`` (days, ``> 0``): Gamma and lognormal are both fitted (software
MLE); ``plot_ttc_gamma_lognormal_diagnostics`` overlays them for a plain-language look at the
heavy right tail. Lognormal tends to give a more reasonable visual description of that
tail than Gamma here—not a formal model-selection claim. Gamma MoM/MLE remains for MoM vs
MLE exercises. On-time indicators: Bernoulli inference (Wald CI, two-sample CI, Z test).
Two-sample design power for on-time gaps: ``efficiency_gap_power.py``. Optional
``simulate_proportion_test_power`` (one-sample) is available but not run from ``__main__``.

Legacy Poisson-first code (frozen) lives in ``distribution_estimation_legacy.py`` for
report reproduction.

SciPy ``stats.nbinom(n, p)``: counts failures before ``n`` successes with P(success)=``p``;
E[X]=n(1-p)/p, Var[X]=n(1-p)/p², Var/E = 1/p.
"""

from __future__ import annotations

"""
--- Daily counts (Closed Date): overdispersion + NB ---
  n_days = 73,  mean = 10475.90,  var = 2857086.14,  var/mean = 272.729
  NB MLE: n = 38.5527, p = 0.003667, mean = 10476.0778
  Poisson MLE λ̂ = 10475.9041 (var would equal mean under Poisson)

--- Poisson diagnostics (sufficiency / not generative truth) ---
  variance/mean = 272.7293
  Poisson Wald CI λ (counts): [10452.4250, 10499.3833]
  Poisson Wald CI λ (sum,n):  [10452.4250, 10499.3833]

--- Time-to-close (days > 0): Gamma vs lognormal ---
  n = 764,584
  Gamma MoM: alpha = 0.0268, lambda (rate) = 0.002614, mean = 10.2704
  Gamma MLE: alpha = 0.2198, lambda (rate) = 0.021402, mean = 10.2704
  Lognormal MLE: mu_log = -0.9694, sigma_log = 2.6269, mean = 11.9537

--- On-time (tau = 7 days) ---
  n = 764584, y = 655224, p_hat = 0.8570
  Wald 95% CI for p: [0.8562, 0.8578]

--- RQ1: on-time rate, two largest boroughs (by n) ---
  BROOKLYN: n = 219,415,  p̂ = 0.8461
  BRONX: n = 199,221,  p̂ = 0.8789
  Wald 95% CI for p̂(BROOKLYN) − p̂(BRONX): [-0.0349, -0.0307]
  Two-proportion z-test (H0: p1 = p2): z = -30.683,  two-sided p ≈ 9.48e-207

--- RQ2: on-time rate, high- vs low-load closure days (median split of X_t) ---
  Median daily closure count = 10721.0; high = strictly above, low = at or below.
  High-load days: n = 425,806,  p̂ = 0.8417,  median TTC (days) = 0.4174
  Low-load days:  n = 338,778,  p̂ = 0.8762,  median TTC (days) = 0.1655
  Wald 95% CI for p̂_high − p̂_low: [-0.0360, -0.0329]
  Two-proportion z-test (H0: p_high = p_low): z = -42.744,  two-sided p ≈ 0.00e+00
  Note: descriptive association only (mix of agencies/days); not causal.

--- Monte Carlo (seed=401) ---
  [1] Synthetic Gamma: MoM vs MLE for alpha (alpha=3, rate=0.5, n=200, 2000 reps):
        MoM alpha MSE=0.1273, MLE MSE=0.0894
  Poisson sim empirical Var(x̄), λ=10, 73 days, 5000 reps: 0.140249
  [3] NB vs Poisson on simulated NB counts (n=25,p=0.2, 73 d, 500 reps): NB preferred in 100.0% of 499 OK reps
"""

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

# ---------------------------------------------------------------------------
# Repo defaults (mirror EDA.ipynb)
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
# Poisson vs negative binomial (daily counts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoissonCountMLE:
    """Poisson MLE for daily counts (λ̂ = sample mean)."""

    lambda_mle: float
    log_likelihood: float
    n_obs: int


@dataclass(frozen=True)
class NegBinomialFitResult:
    """Negative binomial MLE + MoM (SciPy n, p); primary model for overdispersed counts."""

    n_obs: int
    n_mle: float
    p_mle: float
    log_likelihood: float
    n_mom: float
    p_mom: float

    @property
    def mean_mle(self) -> float:
        return self.n_mle * (1.0 - self.p_mle) / self.p_mle

    @property
    def var_mle(self) -> float:
        return self.n_mle * (1.0 - self.p_mle) / (self.p_mle**2)

    @property
    def mean_mom(self) -> float:
        return self.n_mom * (1.0 - self.p_mom) / self.p_mom

    @property
    def var_mom(self) -> float:
        return self.n_mom * (1.0 - self.p_mom) / (self.p_mom**2)


def poisson_count_log_likelihood(counts: np.ndarray, lam: float | None = None) -> float:
    x = np.asarray(counts, dtype=float).ravel()
    x = x[np.isfinite(x)]
    lam = float(lam if lam is not None else x.mean())
    return float(np.sum(stats.poisson.logpmf(x.astype(int), lam)))


def fit_poisson_count_mle(counts: np.ndarray) -> PoissonCountMLE:
    x = np.asarray(counts, dtype=float).ravel()
    x = x[np.isfinite(x)]
    n = int(x.size)
    lam = float(x.mean())
    ll = poisson_count_log_likelihood(x, lam)
    return PoissonCountMLE(
        lambda_mle=lam,
        log_likelihood=ll,
        n_obs=n,
    )


def negbinom_mom_params(x: np.ndarray) -> tuple[float, float]:
    """MoM for SciPy (n, p); requires Var(X) > E[X]."""
    m = float(np.mean(x))
    v = float(np.var(x, ddof=0))
    if v <= m:
        raise ValueError("Var(X) <= E[X]: NB MoM not identified (Poisson limit).")
    p = m / v
    n = m * p / (1.0 - p)
    return max(n, 1e-6), float(np.clip(p, 1e-6, 1.0 - 1e-6))


def fit_negbinom_counts_mle(counts: np.ndarray) -> NegBinomialFitResult:
    x = np.asarray(counts, dtype=float).ravel()
    x = x[np.isfinite(x)].astype(int)
    n_obs = int(x.size)
    if n_obs == 0:
        raise ValueError("counts must be non-empty")
    n_mom, p_mom = negbinom_mom_params(x.astype(float))

    def neg_ll(theta: np.ndarray) -> float:
        nn, pp = float(theta[0]), float(theta[1])
        if nn <= 0 or pp <= 0 or pp >= 1:
            return 1e300
        return float(-np.sum(stats.nbinom.logpmf(x, nn, pp)))

    res = optimize.minimize(
        neg_ll,
        x0=np.array([n_mom, p_mom]),
        method="L-BFGS-B",
        bounds=[(1e-4, 1e6), (1e-6, 1.0 - 1e-6)],
    )
    if not res.success:
        raise RuntimeError(f"NB MLE failed: {res.message}")
    n_hat, p_hat = float(res.x[0]), float(res.x[1])
    ll = float(np.sum(stats.nbinom.logpmf(x, n_hat, p_hat)))
    return NegBinomialFitResult(
        n_obs=n_obs,
        n_mle=n_hat,
        p_mle=p_hat,
        log_likelihood=ll,
        n_mom=n_mom,
        p_mom=p_mom,
    )


# ---------------------------------------------------------------------------
# Poisson (sufficiency — not primary generative model for these counts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoissonFitResult:
    n_days: int
    lambda_hat: float
    mean_daily: float
    var_daily: float
    variance_mean_ratio: float
    lambda_hat_variance_moment: float | None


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


def poisson_lambda_wald_ci_from_sum(
    count_sum: float,
    n_periods: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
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


def _gamma_mle_alpha_equation(alpha: float, xbar: float, mean_log_x: float) -> float:
    if alpha <= 0:
        return float("nan")
    return float(special.digamma(alpha) - np.log(alpha) + np.log(xbar) - mean_log_x)


def fit_gamma_mle(x: np.ndarray) -> GammaFitResult:
    """Gamma parameters estimated by MLE (implementation left to the code, not the report)."""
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
        return _gamma_mle_alpha_equation(a, xbar, mean_log_x)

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
# Lognormal time-to-close (log(X) ~ Normal); upper-tail comparison vs Gamma
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LognormalFitResult:
    """Two-parameter lognormal on positive support: log(X) ~ N(mu_log, sigma_log^2)."""

    mu_log: float
    sigma_log: float
    mean: float
    log_likelihood: float

    @property
    def variance(self) -> float:
        s2 = self.sigma_log**2
        return float(np.exp(2 * self.mu_log + s2) * (np.exp(s2) - 1.0))


def fit_lognormal_mle(x: np.ndarray) -> LognormalFitResult:
    """Lognormal parameters estimated by maximum likelihood (MLE)."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0)]
    n = arr.size
    if n < 2:
        raise ValueError("need at least two positive observations for lognormal MLE")
    logx = np.log(arr)
    mu = float(logx.mean())
    sigma = float(np.sqrt(np.mean((logx - mu) ** 2)))
    if sigma <= 0:
        raise ValueError("log-duration has zero variance")
    ll = float(np.sum(stats.lognorm.logpdf(arr, s=sigma, scale=np.exp(mu))))
    mean = float(np.exp(mu + 0.5 * sigma**2))
    return LognormalFitResult(mu_log=mu, sigma_log=sigma, mean=mean, log_likelihood=ll)


def plot_ttc_gamma_lognormal_diagnostics(
    ttc_days: np.ndarray,
    *,
    gamma_mle: GammaFitResult | None = None,
    lognorm_mle: LognormalFitResult | None = None,
    max_points_qq: int = 12_000,
    rng: np.random.Generator | None = None,
):
    """
    Descriptive overlays: histograms with Gamma and lognormal fitted curves, plus QQ panels for
    a side-by-side look at the tail. Returns the matplotlib figure.

    Matplotlib is imported inside this function so importing ``distribution_estimation`` does
    not require matplotlib unless plots are requested.
    """
    import matplotlib.pyplot as plt

    if rng is None:
        rng = np.random.default_rng()
    arr = np.asarray(ttc_days, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size < 10:
        raise ValueError("need at least 10 positive TTC values for plots")
    if gamma_mle is None:
        gamma_mle = fit_gamma_mle(arr)
    if lognorm_mle is None:
        lognorm_mle = fit_lognormal_mle(arr)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    ax_hist_log = axes[0, 0]
    ax_hist_raw = axes[0, 1]
    ax_qq_g = axes[1, 0]
    ax_qq_ln = axes[1, 1]

    # --- Histogram on log10(1+x) with density overlay ---
    z = np.log10(arr + 1.0)
    counts_z, edges_z, _ = ax_hist_log.hist(
        z, bins=80, density=True, color="#6d597a", alpha=0.45, label="Data"
    )
    centers_z = 0.5 * (edges_z[:-1] + edges_z[1:])
    grid_z = np.linspace(z.min(), min(z.max(), np.quantile(z, 0.9995)), 400)
    grid_x = 10.0**grid_z - 1.0
    dg = stats.gamma.pdf(grid_x, gamma_mle.alpha, scale=1.0 / gamma_mle.lambda_rate)
    dln = stats.lognorm.pdf(grid_x, lognorm_mle.sigma_log, scale=np.exp(lognorm_mle.mu_log))
    # Jacobian: dx/dz = (x+1) ln 10
    jacobian = (grid_x + 1.0) * np.log(10.0)
    dens_g = dg * jacobian
    dens_ln = dln * jacobian
    ax_hist_log.plot(grid_z, dens_g, color="#c1121f", lw=2, label="Gamma MLE")
    ax_hist_log.plot(grid_z, dens_ln, color="#2a9d8f", lw=2, label="Lognormal MLE")
    ax_hist_log.set_xlabel("log10(1 + days)")
    ax_hist_log.set_ylabel("Density")
    ax_hist_log.set_title("Histogram + fitted densities (log10(1+x) scale)")
    # Most mass sits near z≈0 → one bar dominates y-scale; zoom y using the right-hand bins only.
    n_skip_z = max(5, int(0.10 * centers_z.size))
    n_skip_z = min(n_skip_z, centers_z.size - 1)
    z_floor = float(centers_z[n_skip_z])
    tail_z = centers_z >= z_floor
    tail_gz = grid_z >= z_floor
    parts: list[float] = []
    if np.any(tail_z):
        parts.append(float(np.nanmax(counts_z[tail_z])))
    if np.any(tail_gz):
        parts.append(float(np.nanmax(np.maximum(dens_g[tail_gz], dens_ln[tail_gz]))))
    if parts:
        ax_hist_log.set_ylim(0.0, max(parts) * 1.12)
    ax_hist_log.text(
        0.02,
        0.98,
        "y-axis trimmed: spike at log10(1+x)≈0 is huge",
        transform=ax_hist_log.transAxes,
        fontsize=7,
        va="top",
        ha="left",
        alpha=0.85,
    )
    ax_hist_log.legend(fontsize=8)

    # --- Raw-scale histogram (truncated for visibility) ---
    xmax = float(min(np.quantile(arr, 0.995), np.percentile(arr, 99.5)))
    xmax = max(xmax, 1.0)
    counts_x, edges_x, _ = ax_hist_raw.hist(
        arr,
        bins=60,
        range=(0, xmax),
        density=True,
        color="#6d597a",
        alpha=0.45,
        label="Data",
    )
    centers_x = 0.5 * (edges_x[:-1] + edges_x[1:])
    gx = np.linspace(1e-6, xmax, 500)
    pdf_g = stats.gamma.pdf(gx, gamma_mle.alpha, scale=1.0 / gamma_mle.lambda_rate)
    pdf_ln = stats.lognorm.pdf(gx, lognorm_mle.sigma_log, scale=np.exp(lognorm_mle.mu_log))
    ax_hist_raw.plot(gx, pdf_g, color="#c1121f", lw=2, label="Gamma")
    ax_hist_raw.plot(gx, pdf_ln, color="#2a9d8f", lw=2, label="Lognormal")
    ax_hist_raw.set_xlabel("Time-to-close (days)")
    ax_hist_raw.set_ylabel("Density")
    ax_hist_raw.set_title(f"Density on raw scale (0 – {xmax:.0f} d, ~99.5%ile)")
    # Equal-width bins: almost all near-zero mass sits in the first bin → skip it (and one
    # neighbor) when setting y-limits so the rest of the axis is usable.
    n_skip_x = min(2, centers_x.size - 1)
    x_floor = float(edges_x[n_skip_x + 1])
    tail_x = centers_x >= x_floor
    tail_gx = gx >= x_floor
    parts_x: list[float] = []
    if np.any(tail_x):
        parts_x.append(float(np.nanmax(counts_x[tail_x])))
    if np.any(tail_gx):
        parts_x.append(float(np.nanmax(np.maximum(pdf_g[tail_gx], pdf_ln[tail_gx]))))
    if parts_x:
        ax_hist_raw.set_ylim(0.0, max(parts_x) * 1.12)
    ax_hist_raw.text(
        0.02,
        0.98,
        "y-axis trimmed: near-zero pile-up dominates raw density",
        transform=ax_hist_raw.transAxes,
        fontsize=7,
        va="top",
        ha="left",
        alpha=0.85,
    )
    ax_hist_raw.legend(fontsize=8)

    # --- QQ plots (subsample for speed) ---
    n = arr.size
    if n > max_points_qq:
        sub = rng.choice(arr, size=max_points_qq, replace=False)
    else:
        sub = arr.copy()
    xs = np.sort(sub)
    m = xs.size
    p = (np.arange(1, m + 1) - 0.5) / m
    t_g = stats.gamma.ppf(p, gamma_mle.alpha, scale=1.0 / gamma_mle.lambda_rate)
    t_ln = stats.lognorm.ppf(p, lognorm_mle.sigma_log, scale=np.exp(lognorm_mle.mu_log))

    ax_qq_g.scatter(t_g, xs, s=8, alpha=0.35, c="#c1121f", edgecolors="none")
    lim = max(np.nanmax(t_g), np.nanmax(xs)) * 1.02
    ax_qq_g.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.6)
    ax_qq_g.set_xlabel("Gamma theoretical quantile (days)")
    ax_qq_g.set_ylabel("Sample quantile (days)")
    ax_qq_g.set_title("QQ: Gamma MLE")
    ax_qq_g.set_aspect("equal", adjustable="box")

    ax_qq_ln.scatter(t_ln, xs, s=8, alpha=0.35, c="#2a9d8f", edgecolors="none")
    lim2 = max(np.nanmax(t_ln), np.nanmax(xs)) * 1.02
    ax_qq_ln.plot([0, lim2], [0, lim2], "k--", lw=1, alpha=0.6)
    ax_qq_ln.set_xlabel("Lognormal theoretical quantile (days)")
    ax_qq_ln.set_ylabel("Sample quantile (days)")
    ax_qq_ln.set_title("QQ: Lognormal MLE")
    ax_qq_ln.set_aspect("equal", adjustable="box")

    fig.suptitle(
        "Time-to-close: Gamma and lognormal fits (descriptive overlays)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    return fig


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
    s = proportion_moments_summary(y)
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(s.var_p_hat_plugin) if s.var_p_hat_plugin > 0 else 0.0
    return s.p_hat - z * se, s.p_hat + z * se


def proportion_z_statistic(y_count: int, n: int, p0: float) -> float:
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
    s1 = proportion_moments_summary(y1)
    s2 = proportion_moments_summary(y2)
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(s1.var_p_hat_plugin + s2.var_p_hat_plugin)
    diff = s1.p_hat - s2.p_hat
    return diff - z * se, diff + z * se


def two_proportion_z_test_twosided(y1: np.ndarray, y2: np.ndarray) -> tuple[float, float]:
    """
    Pooled two-proportion z-test, H0: p1 = p2. Returns (z_statistic, two-sided p-value).
    """
    s1 = proportion_moments_summary(y1)
    s2 = proportion_moments_summary(y2)
    n1, n2 = s1.n, s2.n
    if n1 <= 0 or n2 <= 0:
        return float("nan"), float("nan")
    p_pool = (s1.y_count + s2.y_count) / (n1 + n2)
    if p_pool <= 0 or p_pool >= 1:
        return float("nan"), float("nan")
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se == 0:
        return float("nan"), float("nan")
    z = (s1.p_hat - s2.p_hat) / se
    pval = float(2.0 * stats.norm.sf(abs(z)))
    return float(z), pval


# ---------------------------------------------------------------------------
# RQ1 / RQ2 (proposal hooks)
# ---------------------------------------------------------------------------


def print_rq1_top_two_boroughs_on_time(
    df: pd.DataFrame,
    *,
    alpha: float = 0.05,
) -> None:
    """
    RQ1: compare on-time rate (τ in ``on_time`` column) between the two boroughs with the
    largest valid sample sizes.
    """
    base = df["nonnegative_duration"].fillna(False) & df["on_time"].notna() & df["Borough"].notna()
    sub = df.loc[base]
    counts = sub.groupby("Borough", dropna=False).size().sort_values(ascending=False)
    if counts.size < 2:
        print("\n--- RQ1 (borough on-time): insufficient strata ---")
        return
    b1, b2 = counts.index[0], counts.index[1]
    y1 = sub.loc[sub["Borough"] == b1, "on_time"].astype(float).to_numpy()
    y2 = sub.loc[sub["Borough"] == b2, "on_time"].astype(float).to_numpy()
    s1, s2 = proportion_moments_summary(y1), proportion_moments_summary(y2)
    lo, hi = two_proportion_wald_ci(y1, y2, alpha=alpha)
    z, pval = two_proportion_z_test_twosided(y1, y2)
    print("\n--- RQ1: on-time rate, two largest boroughs (by n) ---")
    print(f"  {b1}: n = {s1.n:,},  p̂ = {s1.p_hat:.4f}")
    print(f"  {b2}: n = {s2.n:,},  p̂ = {s2.p_hat:.4f}")
    print(f"  Wald {100 * (1 - alpha):.0f}% CI for p̂({b1}) − p̂({b2}): [{lo:.4f}, {hi:.4f}]")
    pv = f"{pval:.2e}" if pval < 1e-4 else f"{pval:.4g}"
    print(f"  Two-proportion z-test (H0: p1 = p2): z = {z:.3f},  two-sided p ≈ {pv}")


def print_rq2_median_load_on_time(
    df: pd.DataFrame,
    *,
    alpha: float = 0.05,
) -> None:
    """
    RQ2: split closure calendar days at the median daily closure count; compare on-time
    rates for tickets closed on high-load days (count > median) vs low-load (≤ median).
    """
    daily = daily_counts_by_closed_date(df)
    med = float(daily.median())
    day_count = df["Closed Date"].dt.normalize().map(daily)
    high = day_count > med
    base = df["nonnegative_duration"].fillna(False) & df["on_time"].notna() & day_count.notna()
    y_hi = df.loc[base & high, "on_time"].astype(float).to_numpy()
    y_lo = df.loc[base & ~high, "on_time"].astype(float).to_numpy()
    if y_hi.size == 0 or y_lo.size == 0:
        print("\n--- RQ2 (load vs on-time): empty high or low group ---")
        return
    s_hi, s_lo = proportion_moments_summary(y_hi), proportion_moments_summary(y_lo)
    lo, hi = two_proportion_wald_ci(y_hi, y_lo, alpha=alpha)
    z, pval = two_proportion_z_test_twosided(y_hi, y_lo)
    med_hi = float(
        df.loc[base & high, "time_to_close_days"].dropna().median()
    )
    med_lo = float(
        df.loc[base & ~high, "time_to_close_days"].dropna().median()
    )
    print("\n--- RQ2: on-time rate, high- vs low-load closure days (median split of X_t) ---")
    print(f"  Median daily closure count = {med:.1f}; high = strictly above, low = at or below.")
    print(f"  High-load days: n = {s_hi.n:,},  p̂ = {s_hi.p_hat:.4f},  median TTC (days) = {med_hi:.4f}")
    print(f"  Low-load days:  n = {s_lo.n:,},  p̂ = {s_lo.p_hat:.4f},  median TTC (days) = {med_lo:.4f}")
    print(f"  Wald {100 * (1 - alpha):.0f}% CI for p̂_high − p̂_low: [{lo:.4f}, {hi:.4f}]")
    pv = f"{pval:.2e}" if pval < 1e-4 else f"{pval:.4g}"
    print(f"  Two-proportion z-test (H0: p_high = p_low): z = {z:.3f},  two-sided p ≈ {pv}")
    print("  Note: descriptive association only (mix of agencies/days); not causal.")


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

    def _summ(est: np.ndarray, truth: float) -> dict[str, float]:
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
        "summary_alpha_mom": _summ(alpha_mom, alpha),
        "summary_lambda_mom": _summ(lam_mom, lambda_rate),
        "summary_alpha_mle": _summ(alpha_mle, alpha),
        "summary_lambda_mle": _summ(lam_mle, lambda_rate),
    }


def monte_carlo_poisson_lambda_bar(
    lambda_true: float,
    n_days: int,
    n_reps: int,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    if rng is None:
        rng = np.random.default_rng()
    means = np.empty(n_reps)
    for i in range(n_reps):
        x = rng.poisson(lam=lambda_true, size=n_days)
        means[i] = x.mean()
    emp_var = float(np.var(means, ddof=1)) if n_reps > 1 else 0.0
    return {"empirical_var_mean": emp_var}


def monte_carlo_nb_mean_vs_poisson_mle(
    n_true: float,
    p_true: float,
    n_days: int,
    n_reps: int,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """
    Simulate NB(n_true, p_true) daily counts; each rep fit Poisson and NB by MLE.
    Reps where NB MLE fails are skipped. Reports how often the NB fit is preferred over Poisson.
    """
    if rng is None:
        rng = np.random.default_rng()
    n_int = max(1, int(round(n_true)))
    wins_nb = 0
    ok = 0
    for _ in range(n_reps):
        x = rng.negative_binomial(n_int, p_true, size=n_days)
        p_fit = fit_poisson_count_mle(x)
        try:
            nb_fit = fit_negbinom_counts_mle(x)
        except (ValueError, RuntimeError):
            continue
        ok += 1
        if nb_fit.log_likelihood > p_fit.log_likelihood:
            wins_nb += 1
    return {
        "n_ok": ok,
        "n_reps": n_reps,
        "fraction_nb_preferred": wins_nb / ok if ok else float("nan"),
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
    Optional Monte Carlo power for a **one-sample** proportion test (not used in ``__main__``).

    For on-time **two-sample** design power, use ``efficiency_gap_power``.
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
# Standalone NB vs Poisson report (replaces old negative_binomial_check CLI)
# ---------------------------------------------------------------------------


def run_closure_count_comparison(csv_path: Path | None = None) -> None:
    path = csv_path or default_csv_path()
    if not path.exists():
        raise FileNotFoundError(f"No CSV at {path}")
    df = load_cohort_csv(path)
    daily = daily_counts_by_closed_date(df)
    x = daily.values.astype(int)
    m = float(x.mean())
    v = float(x.var(ddof=0))
    print("=== Closure-day counts: overdispersion and NB vs Poisson mean ===\n")
    print(f"  Data: {path.name}")
    print(f"  Days: {x.size},  mean = {m:.2f},  var = {v:.2f},  var/mean = {v/m:.3f}")
    print("  (Poisson requires var/mean ≈ 1; values ≫ 1 indicate overdispersion.)")
    p_fit = fit_poisson_count_mle(x)
    print(f"\n  Poisson MLE λ̂ = {p_fit.lambda_mle:.6f}  (implies variance = mean = λ̂)")
    try:
        nb = fit_negbinom_counts_mle(x)
    except (ValueError, RuntimeError) as e:
        print(f"\n  NB fit failed: {e}")
        return
    print("\n  NB MLE (SciPy n, p) — allows extra variance:")
    print(f"    n (shape) = {nb.n_mle:.4f},  p = {nb.p_mle:.6f}")
    print(f"    MoM start: n = {nb.n_mom:.4f},  p = {nb.p_mom:.6f}")
    print(f"    fitted mean = {nb.mean_mle:.4f},  var = {nb.var_mle:.2f},  var/mean = {nb.var_mle/nb.mean_mle:.3f}")
    print("\n  Note: i.i.d. across days assumed; weekday/autocorrelation not modeled.")


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------


def _main() -> None:
    rng = np.random.default_rng(401)
    csv = default_csv_path()
    print("=== NYC 311 distribution_estimation.py ===\n")

    if csv.exists():
        print(f"Loading cohort from {csv} ...")
        df = load_cohort_csv(csv)
        df = add_on_time_indicator(add_time_to_close(df), tau_days=DEFAULT_TAU_DAYS)
        daily = daily_counts_by_closed_date(df)
        x = daily.values.astype(int)

        print("\n--- Daily counts (Closed Date): overdispersion + NB ---")
        m, v = float(x.mean()), float(x.var(ddof=0))
        print(f"  n_days = {x.size},  mean = {m:.2f},  var = {v:.2f},  var/mean = {v/m:.3f}")
        p_mle = fit_poisson_count_mle(x)
        try:
            nb = fit_negbinom_counts_mle(x)
            print(f"  NB MLE: n = {nb.n_mle:.4f}, p = {nb.p_mle:.6f}, mean = {nb.mean_mle:.4f}")
            print(f"  Poisson MLE λ̂ = {p_mle.lambda_mle:.4f} (var would equal mean under Poisson)")
        except (ValueError, RuntimeError) as e:
            print(f"  NB fit error: {e}")

        print("\n--- Poisson diagnostics (sufficiency / not generative truth) ---")
        pois = fit_poisson_counts(x)
        print(f"  variance/mean = {pois.variance_mean_ratio:.4f}")
        lo, hi = poisson_lambda_wald_ci_from_counts(x)
        lo2, hi2 = poisson_lambda_wald_ci_from_sum(x.sum(), len(x))
        print(f"  Poisson Wald CI λ (counts): [{lo:.4f}, {hi:.4f}]")
        print(f"  Poisson Wald CI λ (sum,n):  [{lo2:.4f}, {hi2:.4f}]")

        ttc = df.loc[df["nonnegative_duration"], "time_to_close_days"].astype(float).values
        print("\n--- Time-to-close (days > 0): Gamma vs lognormal ---")
        print(f"  n = {ttc.size:,}")
        try:
            gm = fit_gamma_mom(ttc)
            print(f"  Gamma MoM: alpha = {gm.alpha:.4f}, lambda (rate) = {gm.lambda_rate:.6f}, mean = {gm.mean:.4f}")
        except ValueError as e:
            print(f"  Gamma MoM failed: {e}")
        try:
            gml = fit_gamma_mle(ttc)
            print(
                f"  Gamma MLE: alpha = {gml.alpha:.4f}, lambda (rate) = {gml.lambda_rate:.6f}, "
                f"mean = {gml.mean:.4f}"
            )
        except ValueError as e:
            print(f"  Gamma MLE failed: {e}")
            gml = None
        try:
            ln = fit_lognormal_mle(ttc)
            print(
                f"  Lognormal MLE: mu_log = {ln.mu_log:.4f}, sigma_log = {ln.sigma_log:.4f}, "
                f"mean = {ln.mean:.4f}"
            )
        except ValueError as e:
            print(f"  Lognormal MLE failed: {e}")
            ln = None
        y = df.loc[df["nonnegative_duration"], "on_time"].dropna().values
        print("\n--- On-time (tau = 7 days) ---")
        ps = proportion_moments_summary(y)
        print(f"  n = {ps.n}, y = {ps.y_count}, p_hat = {ps.p_hat:.4f}")
        wlo, whi = proportion_wald_ci(y)
        print(f"  Wald 95% CI for p: [{wlo:.4f}, {whi:.4f}]")

        print_rq1_top_two_boroughs_on_time(df)
        print_rq2_median_load_on_time(df)
    else:
        print(f"CSV not found at {csv}; skipping data diagnostics.\n")

    print("\n--- Monte Carlo (seed=401) ---")
    mc_g = monte_carlo_gamma_estimators(3.0, 0.5, n=200, n_reps=2000, rng=rng)
    print("  [1] Synthetic Gamma: MoM vs MLE for alpha (alpha=3, rate=0.5, n=200, 2000 reps):")
    print(f"        MoM alpha MSE={mc_g['summary_alpha_mom']['mse']:.4f}, MLE MSE={mc_g['summary_alpha_mle']['mse']:.4f}")
    mc_p = monte_carlo_poisson_lambda_bar(10.0, n_days=73, n_reps=5000, rng=rng)
    print(f"  Poisson sim empirical Var(x̄), λ=10, 73 days, 5000 reps: {mc_p['empirical_var_mean']:.6f}")
    # Moderate mean (~100/day) so NB MLE is numerically stable in every rep
    mc_nb = monte_carlo_nb_mean_vs_poisson_mle(25.0, 0.2, n_days=73, n_reps=500, rng=rng)
    n_ok = mc_nb["n_ok"]
    pct = 100.0 * mc_nb["fraction_nb_preferred"] if n_ok else float("nan")
    print(
        f"  [3] NB vs Poisson on simulated NB counts (n=25,p=0.2, 73 d, 500 reps): "
        f"NB preferred in {pct:.1f}% of {n_ok} OK reps"
    )


if __name__ == "__main__":
    _main()
