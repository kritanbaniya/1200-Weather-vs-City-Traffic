"""Ranked list of segments where rain costs the most time (a deck deliverable).

For each segment, rainy hours (at least "light": 0.02 in/h) are compared with
the same segment's dry normal for the same hour and day type. The cost is the
extra travel time per trip in seconds, derived from speed and the segment's
typical length (median of speed x travel time). DOT's hourly mean travel time
is not used directly: averaging times and averaging speeds disagree in
congested hours, and the speed-based figure matches what the models predict; the percent change in speed is also
reported (negative = slower than normal).
Uncertainty uses one value per rainy day, so a single storm can't dominate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_RAIN_HOURS = 30


def rank_segments(df: pd.DataFrame) -> pd.DataFrame:
    length_mi = (df["avg_speed_mph"] * df["avg_travel_time_sec"] / 3600).groupby(df["link_id"]).median()
    rain = df.loc[df["rain_level"].isin(["light", "moderate", "heavy"])].copy()
    rain["length_mi"] = rain["link_id"].map(length_mi)
    rain["normal_sec"] = rain["length_mi"] * 3600 / rain["normal_wk"]
    rain["extra_sec"] = rain["length_mi"] * 3600 / rain["avg_speed_mph"] - rain["normal_sec"]
    rain["dev_pct"] = rain["dev_wk"] * 100  # negative = slower than normal

    daily = rain.groupby(["link_id", "date"]).agg(extra_sec=("extra_sec", "mean"), dev_pct=("dev_pct", "mean"))
    per_day = daily.groupby(level=0).agg(
        rain_days=("extra_sec", "size"),
        extra_sec_se=("extra_sec", lambda s: s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan),
    )
    heavy = rain["rain_level"].isin(["moderate", "heavy"])
    out = (
        rain.groupby("link_id")
        .agg(
            link_name=("link_name", "first"),
            borough=("borough", "first"),
            road_type=("road_type", "first"),
            rain_hours=("extra_sec", "size"),
            length_mi=("length_mi", "first"),
            normal_travel_sec=("normal_sec", "mean"),
            extra_sec_per_trip=("extra_sec", "mean"),
            speed_change_pct=("dev_pct", "mean"),
        )
        .join(per_day)
        .join(rain.loc[heavy].groupby("link_id")["dev_pct"].agg(moderate_plus_speed_change_pct="mean"))
    )
    out = out.loc[out["rain_hours"] >= MIN_RAIN_HOURS].copy()
    out["extra_sec_ci_low"] = out["extra_sec_per_trip"] - 1.96 * out["extra_sec_se"]
    out["extra_sec_ci_high"] = out["extra_sec_per_trip"] + 1.96 * out["extra_sec_se"]
    out["extra_pct_of_trip"] = out["extra_sec_per_trip"] / out["normal_travel_sec"] * 100
    out = out.sort_values("extra_sec_per_trip", ascending=False)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out.reset_index()
