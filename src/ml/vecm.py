"""Vector Error Correction Model (VECM) of borough-level traffic, per the deck's
"Final Project Objectives" slide.

A VECM needs a handful of jointly evolving time series without gaps, so it runs
on five series (one per borough): the hourly mean percent deviation of that
borough's segments from their dry normal. Borough precipitation and snowfall
enter as exogenous regressors; weather drives traffic, not the reverse, so it
is not modeled as an endogenous series.

statsmodels' VECMResults.predict only forecasts from the end of the training
sample, so the rolling backtest (a fresh 6-hour forecast every hour of the test
window) applies the fitted coefficients directly:

    Δy_t = αβ' y_{t-1} + Σ_i Γ_i Δy_{t-i} + C [1, x_t]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import VECM, select_coint_rank, select_order


def borough_panel(df: pd.DataFrame, wfeat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(deviation, observation counts, exogenous weather), hourly, columns by borough."""
    hours = pd.date_range(df["hour_start"].min(), df["hour_start"].max(), freq="h")
    dev = df.pivot_table(index="hour_start", columns="borough", values="dev_wk", aggfunc="mean").reindex(hours)
    counts = (
        df.pivot_table(index="hour_start", columns="borough", values="dev_wk", aggfunc="size")
        .reindex(hours)
        .fillna(0)
    )
    point_borough = df.drop_duplicates("weather_point_id").set_index("weather_point_id")["borough"]
    w = wfeat.assign(borough=wfeat["point_id"].map(point_borough)).dropna(subset=["borough"])
    precip = w.pivot(index="hour_start", columns="borough", values="precip_mm").reindex(hours)
    snow = w.pivot(index="hour_start", columns="borough", values="snowfall_cm").reindex(hours)
    exog = pd.concat([precip.add_prefix("precip_"), snow.add_prefix("snow_")], axis=1).fillna(0)
    return dev, counts, exog


@dataclass
class VECMForecaster:
    max_lags: int = 26
    k_ar_diff: int | None = None
    coint_rank: int | None = None
    result: object = None
    columns: list | None = None

    def fit(self, dev: pd.DataFrame, exog: pd.DataFrame) -> VECMForecaster:
        # Hours with no reporting segment are set to the normal (deviation 0).
        y = dev.fillna(0).to_numpy()
        x = exog.to_numpy()
        self.columns = list(dev.columns)
        if self.k_ar_diff is None:
            order = select_order(y, maxlags=self.max_lags, deterministic="co", exog=x)
            self.k_ar_diff = max(1, int(order.bic))
        if self.coint_rank is None:
            rank = select_coint_rank(y, det_order=0, k_ar_diff=self.k_ar_diff, method="trace", signif=0.05)
            self.coint_rank = int(rank.rank)
        self.coint_rank = max(1, self.coint_rank)
        model = VECM(y, exog=x, k_ar_diff=self.k_ar_diff, coint_rank=self.coint_rank, deterministic="co")
        self.result = model.fit()
        return self

    def _parts(self):
        r = self.result
        pi = r.alpha @ r.beta.T
        k = self.k_ar_diff
        n = pi.shape[0]
        gammas = [r.gamma[:, i * n : (i + 1) * n] for i in range(k)]
        return pi, gammas, r.det_coef

    def one_step_in_sample(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Fitted levels for rows k+1..N-1 (used to check the coefficient layout)."""
        pi, gammas, det = self._parts()
        k = self.k_ar_diff
        dy = np.diff(y, axis=0)
        out = []
        for t in range(k + 1, len(y)):
            d = pi @ y[t - 1] + det @ np.r_[1.0, x[t]]
            for i, g in enumerate(gammas, start=1):
                d = d + g @ dy[t - 1 - i]
            out.append(y[t - 1] + d)
        return np.array(out)

    def rolling_forecast(self, dev: pd.DataFrame, exog: pd.DataFrame, origins: np.ndarray, horizon: int) -> np.ndarray:
        """Forecast row `o + horizon` from data up to row `o`, for every origin o.

        Weather at the target hours is taken as known (a perfect forecast), the
        same assumption the boosted forecaster's backtest makes.
        """
        pi, gammas, det = self._parts()
        k = self.k_ar_diff
        y = dev.fillna(0).to_numpy()
        x = exog.to_numpy()
        origins = np.asarray(origins)
        hist = np.stack([y[o - k : o + 1] for o in origins])  # (n, k+1, K)
        for step in range(1, horizon + 1):
            dy = np.diff(hist, axis=1)  # (n, k, K), most recent last
            xt = np.c_[np.ones(len(origins)), x[origins + step]]
            d = hist[:, -1] @ pi.T + xt @ det.T
            for i, g in enumerate(gammas, start=1):
                d = d + dy[:, -i] @ g.T
            new = hist[:, -1] + d
            hist = np.concatenate([hist[:, 1:], new[:, None, :]], axis=1)
        return hist[:, -1]
