"""Predict next weekday's 8 a.m. road speeds with Arsh's Model A.

    python -m src.ml.predict_model_a
    python -m src.ml.predict_model_a --all-roads --csv outputs/ml/model_a_forecasts.csv
    python -m src.ml.predict_model_a --mysql
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
import pymysql
from requests import RequestException

from src.bulk_load import BOROUGH_POINTS, WeatherPoint, connect, schema_statements
from src.config import PROJECT_ROOT, Settings
from src.ml import data
from src.ml.features import apply_normals, join_weather, weather_features
from src.ml.forecast_weather import BRONX_POINT, LOCAL_TZ, fetch_point_forecast
from src.ml.train import OUTPUT_DIR

LINK_ID = "4616253"
MODEL_PATH = OUTPUT_DIR / "models" / "ols_models.joblib"
MYSQL_SCHEMA = PROJECT_ROOT / "sql" / "model_a_forecast_schema.sql"
MYSQL_INSERT = """
INSERT INTO model_a_forecasts
    (generated_at_utc, link_id, forecast_time_ny, predicted_speed_mph, dry_weather_baseline_mph)
VALUES (%s, %s, %s, %s, %s)
"""
REQUIRED_WEATHER = (
    "rain_level", "precip_mm", "precip_prev3h", "snowfall_cm",
    "snow_24h", "temperature_c", "wind_kmh",
)
EXPORT_COLUMNS = [
    "link_id", "link_name", "borough", "forecast_time_ny",
    "predicted_speed_mph", "dry_weather_baseline_mph",
]


def next_target(now: pd.Timestamp) -> pd.Timestamp:
    """Return the next future 8 a.m. on a project weekday, in New York time."""
    local = now.tz_convert(LOCAL_TZ).tz_localize(None)
    candidates = data.add_calendar(pd.DataFrame({
        "hour_start": pd.date_range(local.normalize() + pd.Timedelta("8h"), periods=7, freq="D")
    }))
    return candidates.loc[candidates["hour_start"].gt(local) & candidates["is_offday"].eq(0), "hour_start"].iloc[0]


def model_a_weather(at: pd.Timestamp, now: pd.Timestamp, point: WeatherPoint = BRONX_POINT) -> pd.DataFrame:
    expected = pd.date_range(end=at, periods=24, freq="h")
    current_utc = now.tz_convert("UTC").floor("h")
    start_utc = expected[0].tz_localize(LOCAL_TZ).tz_convert("UTC")
    target_utc = at.tz_localize(LOCAL_TZ).tz_convert("UTC")
    weather = fetch_point_forecast(
        point,
        past_hours=max(0, (current_utc - start_utc) // pd.Timedelta("1h") + 1),
        forecast_hours=(target_utc - current_utc) // pd.Timedelta("1h") + 1,
    )
    point_weather = weather.loc[weather["point_id"].eq(point.point_id)].set_index("hour_start")
    missing = expected.difference(point_weather.index)
    if len(missing):
        raise SystemExit(f"Missing {point.borough} weather hours for Model A: {', '.join(missing.astype(str))}")

    window = point_weather.loc[expected].rename_axis("hour_start")
    # The rolling builders accept partial sums, so check raw lookback inputs first.
    if (window["snowfall_cm"].isna().any()
            or window["precipitation_mm"].tail(4).isna().any()
            or window.iloc[-1][["temperature_c", "wind_speed_kmh"]].isna().any()):
        raise SystemExit(f"Incomplete {point.borough} weather values for Model A at {at} (New York time).")
    features = weather_features(window.reset_index())
    target = features.loc[features["hour_start"].eq(at)]
    if len(target) != 1 or target[list(REQUIRED_WEATHER)].isna().any(axis=None):
        raise SystemExit(f"Missing Model A weather features at {at} (New York time).")
    return target


def forecast_rows(links, at, weather, bundle):
    rows = data.add_calendar(links.assign(
        hour_start=at, avg_speed_mph=float("nan"), road_type=links["link_name"].map(data.road_type)
    ))
    return apply_normals(join_weather(rows, weather), bundle["normals"])


def score_all_roads(links, at, now, bundle):
    points = {point.point_id: point for point in BOROUGH_POINTS}
    skipped = []
    exports = []
    timestamp = at.tz_localize(LOCAL_TZ).isoformat()

    def skip(rows, reason):
        skipped.extend(
            f"{row.link_id} | {row.link_name} | {row.borough} | {reason}"
            for row in rows.itertuples(index=False)
        )

    missing_metadata = (
        links[["link_id", "link_name", "borough"]].isna().any(axis=1)
        | links[["link_id", "link_name", "borough"]].eq("").any(axis=1)
    )
    duplicates = links["link_id"].duplicated(keep=False) & ~missing_metadata
    skip(links.loc[missing_metadata], "missing link metadata")
    skip(links.loc[duplicates], "duplicate link_id in metadata")
    links = links.loc[~(missing_metadata | duplicates)]
    supported = links["weather_point_id"].isin(points)
    skip(links.loc[~supported], "missing or unsupported weather_point_id")

    for point_id, roads in links.loc[supported].groupby("weather_point_id", sort=True):
        try:
            weather = model_a_weather(at, now, points[point_id])
        except (SystemExit, RequestException, RuntimeError) as error:
            skip(roads, str(error))
            continue
        rows = forecast_rows(roads, at, weather, bundle)
        usable = rows["normal_wk"].notna()
        skip(rows.loc[~usable], "no fitted dry-weather baseline")
        if usable.any():
            rows = rows.loc[usable].copy()
            rows["forecast_time_ny"] = timestamp
            rows["predicted_speed_mph"] = bundle["model_a"].predict(rows)
            rows["dry_weather_baseline_mph"] = rows["normal_wk"]
            exports.append(rows[EXPORT_COLUMNS])

    result = pd.concat(exports, ignore_index=True) if exports else pd.DataFrame(columns=EXPORT_COLUMNS)
    return result.sort_values(["borough", "link_id"]), skipped


def report_forecasts(result, skipped, at, destination):
    print(f"Model A target {at.tz_localize(LOCAL_TZ).isoformat()} | Exported {len(result)} roads to {destination}")
    for borough, count in result.groupby("borough").size().items():
        print(f"  {borough}: {count}")
    print(f"Skipped roads: {len(skipped)}")
    for line in skipped:
        print(f"  {line}")
    if result.empty:
        raise SystemExit("No roads had enough inputs for a Model A forecast.")


def export_forecasts(links, at, now, bundle, destination):
    result, skipped = score_all_roads(links, at, now, bundle)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    report_forecasts(result, skipped, at, destination)


def publish_mysql(result: pd.DataFrame, at: pd.Timestamp, now: pd.Timestamp, settings: Settings) -> None:
    generated = now.tz_convert("UTC").tz_localize(None).to_pydatetime(warn=False)
    target = at.to_pydatetime()
    batch = [
        (generated, row.link_id, target, float(row.predicted_speed_mph), float(row.dry_weather_baseline_mph))
        for row in result.itertuples(index=False)
    ]
    connection = connect(settings)
    try:
        with connection.cursor() as cursor:
            for statement in schema_statements(MYSQL_SCHEMA):
                cursor.execute(statement)
            cursor.executemany(MYSQL_INSERT, batch)
        connection.commit()
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all-roads", action="store_true", help="forecast all supported roads in the link cache")
    mode.add_argument("--mysql", action="store_true", help="load roads from MySQL and publish the forecast there")
    parser.add_argument("--csv", type=Path, help="write the all-roads forecast to this CSV")
    args = parser.parse_args()
    if args.all_roads != (args.csv is not None):
        parser.error("--all-roads and --csv must be used together")

    if not MODEL_PATH.is_file():
        raise SystemExit(f"Missing Model A bundle: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or not {"model_a", "normals"} <= bundle.keys():
        raise SystemExit(f"Expected model_a and normals in {MODEL_PATH}")
    model = bundle["model_a"]
    if getattr(model, "with_traffic", None) is not False or bundle["normals"] is None:
        raise SystemExit(f"Expected a weather-only Model A and fitted normals in {MODEL_PATH}")

    now = pd.Timestamp.now(tz=LOCAL_TZ)
    at = next_target(now)
    if args.mysql:
        settings = Settings.from_env()
        try:
            links = data.load_links_from_mysql(settings)
            result, skipped = score_all_roads(links, at, now, bundle)
            if not result.empty:
                publish_mysql(result, at, now, settings)
        except pymysql.MySQLError as error:
            raise SystemExit(
                f"MySQL at {settings.mysql_host}:{settings.mysql_port}/{settings.mysql_database}: {error}"
            ) from error
        report_forecasts(result, skipped, at, "vw_model_a_forecasts_current")
        return

    links = pd.read_parquet(data.CACHE_DIR / "links.parquet")
    links["link_id"] = links["link_id"].astype("string").str.strip()
    if args.all_roads:
        export_forecasts(links, at, now, bundle, args.csv)
        return

    link = links.loc[links["link_id"].eq(LINK_ID) &
                     links["weather_point_id"].eq(BRONX_POINT.point_id)].copy()
    if len(link) != 1:
        raise SystemExit(f"Expected one metadata row for Bronx link {LINK_ID}.")
    row = forecast_rows(link, at, model_a_weather(at, now), bundle)
    baseline = row["normal_wk"].iloc[0]
    if pd.isna(baseline):
        raise SystemExit(f"No fitted dry-weather baseline for Bronx link {LINK_ID} at {at}.")
    prediction = model.predict(row)[0]
    print(f"Bronx link {LINK_ID} | Target: {at} (New York time)")
    print(f"Model A predicted speed: {prediction:.2f} mph")
    print(f"Fitted dry-weather baseline: {baseline:.2f} mph")


if __name__ == "__main__":
    main()
