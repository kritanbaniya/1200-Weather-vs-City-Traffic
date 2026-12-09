"""Feature engineering: weather history, dry normals and recent-traffic lags.

Three ideas from the midpoint deck drive this module:

* Compare like with like. Every segment-hour gets a "dry normal": the median
  speed of that segment at that hour on dry days of the same day type
  (weekday vs weekend/holiday), computed from the training window only.
  Deviation from it (``dev_wk``) is what weather is supposed to explain.
* Rain intensity buckets use the deck's thresholds in inches per hour:
  trace < 0.02, light 0.02-0.1, moderate 0.1-0.3, heavy 0.3+.
* Model B and the forecasters may only use traffic that is already observed
  when the forecast is made. ``traffic_lag_features(df, horizon=h)`` never looks
  at anything newer than ``t - h``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MM_PER_INCH = 25.4
RAIN_LEVELS = ("trace", "light", "moderate", "heavy")
# Upper bounds (inches/hour) of trace, light and moderate; heavy is everything above.
RAIN_EDGES_IN = (0.02, 0.1, 0.3)

# Speed normals fall back from the most specific grouping to broader ones when a
# group has too few dry training hours (e.g. a link that only started reporting
# recently). (keys, minimum dry hours)
DOW_LEVELS: tuple[tuple[tuple[str, ...], int], ...] = (
    (("link_id", "dow_eff", "hour"), 6),
    (("link_id", "day_type", "hour"), 4),
    (("link_id", "hour"), 4),
    (("borough", "road_type", "day_type", "hour"), 1),
    (("day_type", "hour"), 1),
)
WK_LEVELS = DOW_LEVELS[1:]


# --------------------------------------------------------------------------- #
# Weather
# --------------------------------------------------------------------------- #

def rain_level(precip_mm: pd.Series) -> pd.Series:
    """Bucket hourly precipitation into dry/trace/light/moderate/heavy."""
    inches = precip_mm / MM_PER_INCH
    out = pd.Series("dry", index=precip_mm.index, dtype=object)
    out[inches > 0] = "trace"
    out[inches >= RAIN_EDGES_IN[0]] = "light"
    out[inches >= RAIN_EDGES_IN[1]] = "moderate"
    out[inches >= RAIN_EDGES_IN[2]] = "heavy"
    out[precip_mm.isna()] = np.nan
    return out


def _hours_since(flag: pd.Series, cap: int = 72) -> pd.Series:
    """Hours since `flag` was last true (0 when true now), capped."""
    flag = flag.fillna(False).astype(bool)
    group = flag.cumsum()
    since = flag.groupby(group).cumcount().astype(float)
    since[group == 0] = cap
    return since.clip(upper=cap)


def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Per weather point and hour: current weather plus recent history.

    Precipitation in the table is already aligned so that the value stamped at
    14:00 is the total for 14:00-14:59 (the loader shifted Open-Meteo's
    end-of-hour stamps back one hour).
    """
    frames = []
    for point_id, g in weather.groupby("point_id", sort=True):
        g = g.drop_duplicates("hour_start").set_index("hour_start").sort_index()
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full)
        p = g["precipitation_mm"]
        s = g["snowfall_cm"]
        t = g["temperature_c"]
        wind = g["wind_speed_kmh"]

        f = pd.DataFrame(index=full)
        f["temperature_c"] = t
        f["precip_mm"] = p
        f["rain_mm"] = g["rain_mm"]
        f["snowfall_cm"] = s
        f["weather_code"] = g["weather_code"]
        f["wind_kmh"] = wind
        f["precip_prev1"] = p.shift(1)
        f["precip_prev2"] = p.shift(2)
        f["precip_prev3h"] = p.shift(1).rolling(3, min_periods=1).sum()
        f["precip_6h"] = p.rolling(6, min_periods=1).sum()
        f["precip_24h"] = p.rolling(24, min_periods=1).sum()
        f["snow_24h"] = s.rolling(24, min_periods=1).sum()
        f["snow_72h"] = s.rolling(72, min_periods=1).sum()
        f["temp_change_3h"] = t - t.shift(3)
        f["wind_max_3h"] = wind.rolling(3, min_periods=1).max()
        f["hours_since_precip"] = _hours_since(p > 0)
        f["point_id"] = point_id
        frames.append(f.rename_axis("hour_start").reset_index())

    out = pd.concat(frames, ignore_index=True)
    out["rain_level"] = rain_level(out["precip_mm"])
    # "Dry" for the normals: nothing falling now or in the previous 3 hours and
    # no snow in the past day (wet or snowy pavement still slows traffic).
    out["is_dry"] = (
        (out["precip_mm"] == 0) & (out["precip_prev3h"].fillna(0) == 0) & (out["snow_24h"].fillna(0) == 0)
    ).astype("int8")
    return out


def join_weather(df: pd.DataFrame, wfeat: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(
        wfeat,
        left_on=["weather_point_id", "hour_start"],
        right_on=["point_id", "hour_start"],
        how="left",
    ).drop(columns="point_id")
    return out


# --------------------------------------------------------------------------- #
# Dry normals
# --------------------------------------------------------------------------- #

@dataclass
class Normals:
    """Lookup tables learned from dry training hours."""

    speed_dow: list = field(default_factory=list)
    speed_wk: list = field(default_factory=list)
    travel_wk: list = field(default_factory=list)
    spread_wk: list = field(default_factory=list)


def _fit_levels(dry: pd.DataFrame, value: str, levels, agg: str = "median") -> list:
    fitted = []
    for keys, min_n in levels:
        tab = dry.groupby(list(keys), observed=True)[value].agg([agg, "size"]).reset_index()
        tab = tab.rename(columns={agg: "normal", "size": "n"})
        fitted.append((list(keys), tab.loc[tab["n"] >= min_n, list(keys) + ["normal"]]))
    return fitted


def _apply_levels(df: pd.DataFrame, fitted: list) -> np.ndarray:
    result = np.full(len(df), np.nan)
    for keys, tab in fitted:
        missing = np.isnan(result)
        if not missing.any():
            break
        vals = df[keys].merge(tab, on=keys, how="left")["normal"].to_numpy(dtype=float)
        result[missing] = vals[missing]
    return result


def fit_normals(train: pd.DataFrame) -> Normals:
    dry = train.loc[train["is_dry"] == 1]
    return Normals(
        speed_dow=_fit_levels(dry, "avg_speed_mph", DOW_LEVELS),
        speed_wk=_fit_levels(dry, "avg_speed_mph", WK_LEVELS),
        travel_wk=_fit_levels(dry, "avg_travel_time_sec", WK_LEVELS),
        spread_wk=_fit_levels(dry, "avg_speed_mph", WK_LEVELS, agg="std"),
    )


def apply_normals(df: pd.DataFrame, normals: Normals) -> pd.DataFrame:
    df = df.copy()
    df["normal_dow"] = _apply_levels(df, normals.speed_dow)
    df["normal_wk"] = _apply_levels(df, normals.speed_wk)
    df["normal_tt_wk"] = _apply_levels(df, normals.travel_wk)
    df["normal_std"] = _apply_levels(df, normals.spread_wk)
    # Percent deviation from the deck's dry normal (negative = slower than normal).
    df["dev_wk"] = df["avg_speed_mph"] / df["normal_wk"] - 1.0
    return df


# --------------------------------------------------------------------------- #
# Recent-traffic lags
# --------------------------------------------------------------------------- #

LAG_FEATURES = (
    "dev_lag_h",
    "dev_lag_h1",
    "dev_mean3_h",
    "dev_mean24_h",
    "dev_lag_day",
    "dev_lag_week",
    "borough_dev_lag_h",
    "city_dev_lag_h",
)


def traffic_lag_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Traffic information available `horizon` hours before each row's hour.

    Returns a frame aligned with `df` (same index). Lags are by clock time, not
    by row, so missing hours (feed outages) stay missing instead of shifting
    older data forward.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1 hour")
    hours = pd.date_range(df["hour_start"].min(), df["hour_start"].max(), freq="h")
    links = pd.Index(sorted(df["link_id"].unique()))
    dev = df.pivot(index="hour_start", columns="link_id", values="dev_wk").reindex(index=hours, columns=links)
    speed = df.pivot(index="hour_start", columns="link_id", values="avg_speed_mph").reindex(
        index=hours, columns=links
    )
    rows = hours.get_indexer(df["hour_start"])
    cols = links.get_indexer(df["link_id"])

    def take(mat: pd.DataFrame) -> np.ndarray:
        return mat.to_numpy()[rows, cols]

    h = horizon
    day = 24 * math.ceil(h / 24)
    week = 168 * math.ceil(h / 168)
    shifted = dev.shift(h)
    out = pd.DataFrame(index=df.index)
    out["dev_lag_h"] = take(shifted)
    out["dev_lag_h1"] = take(dev.shift(h + 1))
    out["dev_mean3_h"] = take(shifted.rolling(3, min_periods=1).mean())
    out["dev_mean24_h"] = take(shifted.rolling(24, min_periods=6).mean())
    out["dev_lag_day"] = take(dev.shift(day))
    out["dev_lag_week"] = take(dev.shift(week))
    out["speed_lag_h"] = take(speed.shift(h))

    borough_of = df.drop_duplicates("link_id").set_index("link_id")["borough"].reindex(links)
    borough_dev = dev.T.groupby(borough_of.to_numpy()).mean().T.shift(h)
    bcols = borough_dev.columns.get_indexer(df["borough"])
    out["borough_dev_lag_h"] = borough_dev.to_numpy()[rows, bcols]
    out["city_dev_lag_h"] = dev.mean(axis=1).shift(h).to_numpy()[rows]
    return out
