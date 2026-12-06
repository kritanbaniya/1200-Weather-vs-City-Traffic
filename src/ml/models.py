"""The models compared in the project.

Model A (weather regression)
    statsmodels OLS of the percent deviation from the dry normal on weather:
    rain intensity bucket, wet roads after rain, snow, freezing/heat, wind,
    plus the deck's hypotheses as interactions (rain x rush hour, rain x road
    type, wind x bridge). Standard errors are clustered by day, because hours
    on the same day share weather and are not independent.

Model B (weather + yesterday's traffic)
    Model A plus how far the same segment was from normal yesterday at the same
    hour, over yesterday's 24 hours, and a week ago. This is the deck's A/B
    test: does recent traffic add accuracy on top of weather?

Boosted forecaster
    scikit-learn HistGradientBoostingRegressor, trained per forecast horizon
    (1, 6 and 24 hours ahead). It sees everything known `horizon` hours before
    the target hour: the segment's recent deviation, its borough's and the
    city's, plus the weather at the target hour (from a forecast in real use;
    the archived observation in the backtest). The no-weather ablation of it
    measures what weather is worth when the model already knows recent traffic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor

from src.ml.features import RAIN_LEVELS

MIN_PRED_MPH = 1.0
MAX_PRED_MPH = 90.0
NON_BASE_ROAD_TYPES = ("bridge", "tunnel", "parkway", "arterial")  # base: expressway


def _clip_speed(x: np.ndarray) -> np.ndarray:
    return np.clip(x, MIN_PRED_MPH, MAX_PRED_MPH)


# --------------------------------------------------------------------------- #
# Model A / Model B (statsmodels OLS)
# --------------------------------------------------------------------------- #

def ols_design(df: pd.DataFrame, with_traffic: bool) -> pd.DataFrame:
    """Design matrix for Model A (weather only) or Model B (with traffic lags).

    For Model B `df` must carry the horizon-24 lag columns
    (``dev_lag_day``, ``dev_mean24_h``, ``dev_lag_week``).
    """
    X = pd.DataFrame(index=df.index)
    X["const"] = 1.0
    level = df["rain_level"]
    for lvl in RAIN_LEVELS:
        X[f"rain_{lvl}"] = (level == lvl).astype(float)
    precip = df["precip_mm"].fillna(0)
    X["wet_road_after_rain"] = ((precip == 0) & (df["precip_prev3h"].fillna(0) > 0)).astype(float)
    X["snowing"] = (df["snowfall_cm"].fillna(0) > 0).astype(float)
    X["snow_24h_cm"] = df["snow_24h"].fillna(0)
    X["freezing"] = (df["temperature_c"] < 0).astype(float)
    X["hot_over_90f"] = (df["temperature_c"] > 32.2).astype(float)
    X["wind_mph"] = df["wind_kmh"].fillna(0) / 1.609344
    X["rush_hour"] = df["is_rush"].astype(float)
    for lvl in RAIN_LEVELS:
        X[f"rush_x_rain_{lvl}"] = X["rush_hour"] * X[f"rain_{lvl}"]
    rainy = (precip > 0).astype(float)
    for rt in NON_BASE_ROAD_TYPES:
        X[f"{rt}_x_rain"] = (df["road_type"] == rt).astype(float) * rainy
    X["bridge_x_wind_mph"] = (df["road_type"] == "bridge").astype(float) * X["wind_mph"]

    if with_traffic:
        for src, name in (
            ("dev_lag_day", "dev_yesterday_same_hour"),
            ("dev_mean24_h", "dev_yesterday_24h_mean"),
            ("dev_lag_week", "dev_last_week_same_hour"),
        ):
            X[name] = df[src].clip(-1, 1).fillna(0)
            X[f"{name}_missing"] = df[src].isna().astype(float)
    return X


@dataclass
class OLSModel:
    """Model A (with_traffic=False) or Model B (with_traffic=True)."""

    with_traffic: bool
    name: str = ""
    result: object = field(default=None, repr=False)
    columns: list = field(default_factory=list, repr=False)

    target_clip: tuple[float, float] = (-0.95, 1.5)

    def fit(self, df: pd.DataFrame) -> OLSModel:
        X = ols_design(df, self.with_traffic)
        # Drop terms that never occur in training (e.g. no arterial segment has
        # valid data), which would otherwise make the design rank-deficient.
        self.columns = [c for c in X.columns if c == "const" or X[c].abs().sum() > 0]
        X = X[self.columns]
        y = df["dev_wk"].clip(*self.target_clip)
        groups = pd.factorize(df["date"])[0]
        self.result = sm.OLS(y.to_numpy(), X).fit(cov_type="cluster", cov_kwds={"groups": groups})
        return self

    def predict_dev(self, df: pd.DataFrame) -> np.ndarray:
        X = ols_design(df, self.with_traffic)[self.columns]
        return np.asarray(self.result.predict(X))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return _clip_speed(df["normal_wk"].to_numpy() * (1.0 + self.predict_dev(df)))

    def coefficients(self) -> pd.DataFrame:
        r = self.result
        ci = r.conf_int()
        return pd.DataFrame(
            {
                "coef": r.params,
                "std_err": r.bse,
                "p_value": r.pvalues,
                "ci_low": ci[0],
                "ci_high": ci[1],
            }
        )


# --------------------------------------------------------------------------- #
# Boosted forecaster (scikit-learn)
# --------------------------------------------------------------------------- #

WEATHER_FEATURES = (
    "temperature_c",
    "precip_mm",
    "rain_mm",
    "snowfall_cm",
    "weather_code",
    "wind_kmh",
    "precip_prev1",
    "precip_prev2",
    "precip_prev3h",
    "precip_6h",
    "precip_24h",
    "snow_24h",
    "snow_72h",
    "temp_change_3h",
    "wind_max_3h",
    "hours_since_precip",
)
CALENDAR_FEATURES = ("hour", "dow_eff", "is_offday", "is_holiday", "is_rush")
STATIC_FEATURES = ("link_cat", "borough_cat", "road_cat", "mid_latitude", "mid_longitude")
NORMAL_FEATURES = ("normal_dow", "normal_wk", "normal_std")
TRAFFIC_FEATURES = (
    "dev_lag_h",
    "dev_lag_h1",
    "dev_mean3_h",
    "dev_mean24_h",
    "dev_lag_day",
    "dev_lag_week",
    "borough_dev_lag_h",
    "city_dev_lag_h",
)
CATEGORICAL = {"link_cat": "link_id", "borough_cat": "borough", "road_cat": "road_type"}

DEFAULT_PARAMS = dict(
    learning_rate=0.05,
    max_leaf_nodes=63,
    min_samples_leaf=100,
    l2_regularization=1.0,
    max_iter=2000,
    early_stopping=True,
    n_iter_no_change=50,
    random_state=0,
)


@dataclass
class BoostedModel:
    horizon: int
    use_weather: bool = True
    use_traffic: bool = True
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    name: str = ""
    model: HistGradientBoostingRegressor | None = field(default=None, repr=False)
    categories: dict = field(default_factory=dict, repr=False)

    @property
    def features(self) -> list[str]:
        cols = list(CALENDAR_FEATURES) + list(STATIC_FEATURES) + list(NORMAL_FEATURES)
        if self.use_weather:
            cols += list(WEATHER_FEATURES)
        if self.use_traffic:
            cols += list(TRAFFIC_FEATURES)
        return cols

    def _matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for col in self.features:
            if col in CATEGORICAL:
                X[col] = pd.Categorical(df[CATEGORICAL[col]], categories=self.categories[col])
            else:
                X[col] = df[col].astype(float)
        return X

    @staticmethod
    def _target(df: pd.DataFrame) -> np.ndarray:
        # Residual (mph) from the segment's day-of-week normal.
        return (df["avg_speed_mph"] - df["normal_dow"]).to_numpy()

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> BoostedModel:
        self.categories = {
            col: sorted(train[src].dropna().unique()) for col, src in CATEGORICAL.items()
        }
        params = dict(self.params)
        kwargs = {}
        if val is not None and params.get("early_stopping"):
            kwargs = {"X_val": self._matrix(val), "y_val": self._target(val)}
        else:
            params["early_stopping"] = False
        self.model = HistGradientBoostingRegressor(categorical_features="from_dtype", **params)
        self.model.fit(self._matrix(train), self._target(train), **kwargs)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        resid = self.model.predict(self._matrix(df))
        return _clip_speed(df["normal_dow"].to_numpy() + resid)

    @property
    def n_iter(self) -> int:
        return int(self.model.n_iter_)
