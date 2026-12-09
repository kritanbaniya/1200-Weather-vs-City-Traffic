"""Accuracy metrics and the statistical A/B comparison between two models.

Hourly errors on the same day are strongly correlated (the same storm, the same
incident), so treating 200k test rows as independent would make any difference
look significant. Comparisons therefore work on one number per day: the day's
mean squared error. The paired t-test runs on those daily values, and the
bootstrap resamples whole days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def metrics(actual: np.ndarray, pred: np.ndarray, reference: np.ndarray | None = None) -> dict:
    """MAE, RMSE, MAPE and R² in mph; skill relative to `reference` if given.

    Skill = 1 - SSE(model) / SSE(reference). With the dry normal as reference
    it is the share of the "unusual" variation the model explains.
    """
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - actual
    sse = float(np.sum(err**2))
    sst = float(np.sum((actual - actual.mean()) ** 2))
    out = {
        "n": int(len(actual)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape_pct": float(np.mean(np.abs(err) / np.maximum(actual, 1.0)) * 100),
        "r2": 1.0 - sse / sst if sst > 0 else float("nan"),
    }
    if reference is not None:
        ref_sse = float(np.sum((np.asarray(reference, dtype=float) - actual) ** 2))
        out["skill_vs_reference"] = 1.0 - sse / ref_sse if ref_sse > 0 else float("nan")
    return out


def daily_mse(actual: np.ndarray, pred: np.ndarray, dates: pd.Series) -> pd.Series:
    sq = (np.asarray(pred, dtype=float) - np.asarray(actual, dtype=float)) ** 2
    return pd.Series(sq, index=pd.Index(dates, name="date")).groupby(level=0).mean()


def compare(
    actual: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    dates: pd.Series,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Is model B more accurate than model A? Day-level paired test + bootstrap.

    Returns RMSE of each, the RMSE reduction of B over A (mph and %), a paired
    t-test and a Wilcoxon signed-rank test on daily MSE, and a 95% bootstrap
    interval (resampling days) for the RMSE reduction.
    """
    a = daily_mse(actual, pred_a, dates)
    b = daily_mse(actual, pred_b, dates)
    counts = pd.Series(1, index=pd.Index(dates, name="date")).groupby(level=0).size()
    a, b, counts = a.align(b, join="inner")[0], b.reindex(a.index), counts.reindex(a.index)

    rmse_a = float(np.sqrt(np.average(a, weights=counts)))
    rmse_b = float(np.sqrt(np.average(b, weights=counts)))
    t = stats.ttest_rel(a, b)
    try:
        w = stats.wilcoxon(a, b)
        w_p = float(w.pvalue)
    except ValueError:
        w_p = float("nan")

    rng = np.random.default_rng(seed)
    av, bv, cv = a.to_numpy(), b.to_numpy(), counts.to_numpy()
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(av), len(av))
        diffs[i] = np.sqrt(np.average(av[idx], weights=cv[idx])) - np.sqrt(
            np.average(bv[idx], weights=cv[idx])
        )
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "days": int(len(a)),
        "rmse_a": rmse_a,
        "rmse_b": rmse_b,
        "rmse_reduction_mph": rmse_a - rmse_b,
        "rmse_reduction_pct": (rmse_a - rmse_b) / rmse_a * 100,
        "boot_ci95_reduction_mph": [float(lo), float(hi)],
        "b_better_on_pct_of_days": float(np.mean(bv < av) * 100),
        "paired_t_stat": float(t.statistic),
        "paired_t_p": float(t.pvalue),
        "wilcoxon_p": w_p,
    }


def subset_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row subsets reported separately: weather is rare, so overall numbers hide it."""
    precip = df["precip_mm"].fillna(0).to_numpy()
    level = df["rain_level"].to_numpy()
    return {
        "all": np.ones(len(df), dtype=bool),
        "dry": df["is_dry"].to_numpy() == 1,
        "any_precip": precip > 0,
        "moderate_or_heavy_rain": np.isin(level, ["moderate", "heavy"]),
        "snow": (df["snowfall_cm"].fillna(0).to_numpy() > 0) | (df["snow_24h"].fillna(0).to_numpy() > 0),
        "rush_hour": df["is_rush"].to_numpy() == 1,
    }
