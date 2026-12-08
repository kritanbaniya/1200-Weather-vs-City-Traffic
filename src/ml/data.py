"""Load the full-year tables (see sql/full_year_schema.sql) for modeling.

The three base tables are read directly instead of the Tableau view so that
weather features can use every hour, including hours with no traffic reading
(needed for "rain in the previous 3 hours" and snow accumulation).

The first call caches the tables as parquet under data/cache/. Pass
refresh=True after a new bulk_load to re-read MySQL.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pymysql
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.config import PROJECT_ROOT, Settings

CACHE_DIR = PROJECT_ROOT / "data" / "cache"

# Cleaning rules from the midpoint deck. Status/speed>0 filtering already
# happened in the loader; the 6-of-12 rule was left to analysis time.
MIN_READINGS = 6
# A handful of hours average above 90 mph on 50-55 mph roads (88 of 837k).
# They are sensor errors, not traffic.
MAX_SPEED_MPH = 90.0

TRAFFIC_SQL = (
    "SELECT link_id, hour_start, avg_speed_mph, avg_travel_time_sec, reading_count "
    "FROM dot_traffic_hourly"
)
LINKS_SQL = (
    "SELECT link_id, link_name, borough, mid_latitude, mid_longitude, weather_point_id "
    "FROM dot_links"
)
WEATHER_SQL = (
    "SELECT point_id, hour_start, temperature_c, precipitation_mm, rain_mm, "
    "snowfall_cm, weather_code, wind_speed_kmh FROM weather_point_hourly"
)

ROAD_TYPES = ("expressway", "bridge", "tunnel", "parkway", "arterial")

# Order matters: the first pattern that matches wins.
_ROAD_PATTERNS = (
    ("tunnel", re.compile(r"\b(TUNNEL|QMT|BBT)\b", re.I)),
    (
        "bridge",
        re.compile(
            r"\b(BWB|TNB|TBB|VNB|GWB|RFK|BRIDGE|ANCHORAGE|LIFT SPAN|TRUSS|GANTRY|TOLL PLAZA)\b",
            re.I,
        ),
    ),
    ("parkway", re.compile(r"\b(PKWY|PARKWAY|BRP|HRP|CIP)\b", re.I)),
    ("arterial", re.compile(r"(\b\d+(ST|TH|ND|RD)\s+AVE\b|\bWEST ST\b|\bWESTSIDE HWY\b)", re.I)),
)


def road_type(link_name: object) -> str:
    """Classify a DOT link name as bridge, tunnel, parkway, arterial or expressway.

    Bridge includes the approach segments that name the crossing (e.g. "VNB",
    "GWB ... AMSTERDAM AVE"). Anything unmatched is an expressway, which covers
    the BQE, LIE, SIE, VWE, FDR, Major Deegan, Cross Bronx and similar.
    """
    if not isinstance(link_name, str):
        return "expressway"
    for name, pattern in _ROAD_PATTERNS:
        if pattern.search(link_name):
            return name
    return "expressway"


def _query(sql: str, settings: Settings) -> pd.DataFrame:
    con = pymysql.connect(
        host=settings.mysql_host,
        port=settings.mysql_port,
        user=settings.mysql_user,
        password=settings.mysql_password,
        database=settings.mysql_database,
    )
    try:
        with con.cursor() as cur:
            cur.execute(sql)
            cols = [c[0] for c in cur.description]
            return pd.DataFrame(list(cur.fetchall()), columns=cols)
    finally:
        con.close()


def load_tables(refresh: bool = False, cache_dir: Path = CACHE_DIR) -> dict[str, pd.DataFrame]:
    """Return {"traffic", "links", "weather"} DataFrames, cached as parquet."""
    names = {"traffic": TRAFFIC_SQL, "links": LINKS_SQL, "weather": WEATHER_SQL}
    paths = {k: cache_dir / f"{k}.parquet" for k in names}
    if not refresh and all(p.exists() for p in paths.values()):
        return {k: pd.read_parquet(p) for k, p in paths.items()}

    settings = Settings.from_env()
    tables = {k: _query(sql, settings) for k, sql in names.items()}
    tables = {k: _coerce(k, df) for k, df in tables.items()}
    cache_dir.mkdir(parents=True, exist_ok=True)
    for k, df in tables.items():
        df.to_parquet(paths[k], index=False)
    return tables


def load_links_from_mysql(settings: Settings) -> pd.DataFrame:
    """Read road metadata directly, without consulting the Parquet cache."""
    return _coerce("links", _query(LINKS_SQL, settings))


def _coerce(name: str, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "hour_start" in df:
        df["hour_start"] = pd.to_datetime(df["hour_start"])
    if "link_id" in df:
        df["link_id"] = df["link_id"].astype(str)
    for col in df.columns:
        if col in {"link_id", "link_name", "borough", "hour_start"}:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def holiday_dates(start: pd.Timestamp, end: pd.Timestamp) -> set:
    cal = USFederalHolidayCalendar()
    return set(cal.holidays(start=start.normalize(), end=end.normalize()).date)


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Hour, weekday, weekend/holiday, rush hour and month columns."""
    df = df.copy()
    ts = df["hour_start"]
    holidays = holiday_dates(ts.min(), ts.max())
    df["date"] = ts.dt.normalize()
    df["hour"] = ts.dt.hour.astype("int16")
    df["dow"] = ts.dt.day_of_week.astype("int16")  # 0 = Monday
    df["month"] = ts.dt.month.astype("int16")
    df["is_holiday"] = ts.dt.date.isin(holidays).astype("int8")
    df["is_offday"] = ((df["dow"] >= 5) | (df["is_holiday"] == 1)).astype("int8")
    # Holidays behave like Sundays for "normal" traffic.
    df["dow_eff"] = np.where(df["is_holiday"] == 1, 6, df["dow"]).astype("int16")
    df["day_type"] = np.where(df["is_offday"] == 1, "offday", "weekday")
    df["is_rush"] = (
        (df["is_offday"] == 0) & (df["hour"].between(7, 9) | df["hour"].between(16, 19))
    ).astype("int8")
    return df


def model_frame(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Traffic rows joined to link attributes, cleaned, with calendar columns.

    Weather is joined later (src.ml.features) because its rolling features need
    the full hourly weather series, not only hours that have traffic.
    """
    traffic = tables["traffic"]
    links = tables["links"].copy()
    links["road_type"] = links["link_name"].map(road_type)

    df = traffic.merge(links, on="link_id", how="inner")
    keep = (df["reading_count"] >= MIN_READINGS) & (df["avg_speed_mph"] <= MAX_SPEED_MPH)
    df = df.loc[keep & df["weather_point_id"].notna()].copy()
    df["weather_point_id"] = df["weather_point_id"].astype(int)
    df = add_calendar(df)
    return df.sort_values(["hour_start", "link_id"]).reset_index(drop=True)
