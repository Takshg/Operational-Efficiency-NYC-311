# NYC 311 operational efficiency (STAT 401)

This repository analyzes **NYC 311 service request** data for a **closure cohort**: tickets with **Closed Date** in a fixed window (default **2025-10-01** through **2025-12-12**, set in `distribution_estimation.py`). The focus is **operational efficiency**-how quickly requests close, how **on-time** performance relates to **borough** and **daily closure volume**, and simple **distribution / power** tools at an introductory inference level.

---

## What you need

- **Python 3.10+** (3.11+ recommended)
- **Data file**: place a NYC 311 export under `data/` matching  
`311_Service_Requests_from_2020_to_Present_*.csv`

### Install

```bash
cd /path/to/Operational-Efficiency-NYC-311
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The notebooks and scripts use **pandas**, **numpy**, **matplotlib**, and **scipy** (distributions, optimization, tests)-all listed in `requirements.txt`.

---

## How to run


| Entry point                             | Purpose                                                                                                                                                                                                                                     |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `**Analysis_Report.ipynb`**             | Main **report**: load cohort, plots, RQ1/RQ2, time-to-close overlays, **two-sample design power**. Run from the **project root** so `data/` resolves. Use **Run All** after swapping CSVs.                                                  |
| `**EDA.ipynb`**                         | Broader **exploratory** work                                                                                                                                                                                                                |
| `**python distribution_estimation.py`** | Prints **diagnostics** on the cohort (daily counts + NB, TTC fits, on-time, RQ1/RQ2 summaries) and a short **Monte Carlo** block (STAT 401 demos only: Gamma MoM vs MLE, Poisson `Var(x̄)` simulation, NB vs Poisson on synthetic NB data). |
| `**python efficiency_gap_power.py`**    | **Two-sample** pooled **z-test** sketch + **Monte Carlo power grid** at realistic **n** per arm (not full-cohort power).                                                                                                                    |
| `**python negative_binomial_check.py`** | Deprecated thin wrapper; prefer `distribution_estimation.run_closure_count_comparison()` or the main module CLI.                                                                                                                            |


**Kernel / imports:** Open Jupyter from the repo root, or ensure `PYTHONPATH` includes the project root so `import distribution_estimation` resolves.

---

## Repository layout


| Path                                | Role                                                                                                                                                                                                     |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `distribution_estimation.py`        | **Core library**: cohort load, daily counts, Poisson/NB/Gamma/lognormal fits, Bernoulli/on-time **Wald CIs** and **two-proportion z-tests**, RQ1/RQ2 helpers, TTC **descriptive** diagnostic plots.      |
| `efficiency_gap_power.py`           | **Design power** for on-time proportion gaps vs a cohort baseline at **n ∈ {100, 500, 1000}** per group.                                                                                                 |
| `Analysis_Report.ipynb`             | Narrative + figures aligned with the course write-up.                                                                                                                                                    |
| `EDA.ipynb`                         | Extra exploration.                                                                                                                                                                                       |
| `distribution_estimation_legacy.py` | **Frozen** older Poisson-first code for reference/reproduction-not the primary pipeline.                                                                                                                 |
| `data/`                             | Local CSV exports (not committed if large-add your own file).                                                                                                                                            |
| `outputs/`                          | **Exported artifacts** from the notebooks or write-up (e.g. saved **PNG/PDF** figures, compiled report). Create it if missing; add files here instead of cluttering the repo root. Safe to `.gitignore`. |


---

## Methods in plain language

### Cohort and metrics

- **Time-to-close** T_i (days, for rows with valid open/close).
- **On-time** (default **τ = 7** days): binary indicator Y_i = I(T_i \le \tau) among rows with nonnegative duration.
- **Daily closure counts** X_t: number of tickets with closure calendar day t (only days that appear in the extract).

### Daily counts (workload)

- **Poisson** implies variance ≈ mean; this dataset has **variance ≫ mean** (**overdispersion**).
- A **negative binomial** fit is used as a **marginal / working** dispersion model-not a full time-series model (no weekday or autocorrelation structure in the main story).

### Research questions (observational)

- **RQ1:** **On-time rate by borough**-pooled **two-proportion z-test** and **Wald CI** for p_1 - p_2 for the **two largest-n** boroughs (printed by the code). This is **descriptive stratification**, not a causal borough effect.
- **RQ2:** **Closure-day volume** (median split of X_t) vs on-time and median T_i. **Associational** only; do not claim load **caused** delays without a causal design.

### Time-to-close (Gamma vs lognormal)

- **Both** Gamma and lognormal are **fitted in software** (MLE). The report should emphasize **plots** and **plain-language** comparison of the **heavy right tail**.
- **Lognormal** often gives a **more reasonable visual description** of that tail than Gamma here. That is **not** formal model selection (no likelihood-ratio write-up in scope).
- **Do not** reproduce **Gamma MLE** internals (e.g. digamma/root-finding) in the write-up; they stay in code.

### Power

- **Two-sample design power** for detecting percentage-point gaps in on-time rates at **realistic sample sizes** is implemented in `efficiency_gap_power.py` and exercised in `Analysis_Report.ipynb` .
- Power at **full cohort n** is intentionally **not** reported as a substantive quantity (trivial detection with huge n).

---

## Interpretation guardrails

- Counts: **NB** is a convenient **marginal** fit, not proof of a true fit.
- TTC: **visual / descriptive** comparison of two standard families, not “the true distribution is lognormal.”
- RQ1/RQ2: **observational** group comparisons-avoid **causal** language about borough “efficiency” or load “causing” delay.

---

