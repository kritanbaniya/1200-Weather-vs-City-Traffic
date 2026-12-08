"""Predict the next weekday's 8 a.m. Bronx speed with Arsh's Model A.

    python -m src.ml.predict_model_a
"""

from __future__ import annotations

import joblib
import pandas as pd

from src.ml import data
from src.ml.features import apply_normals, join_weather, weather_features
from src.ml.forecast_weather import BRONX_POINT, LOCAL_TZ, fetch_bronx_forecast
from src.ml.train import OUTPUT_DIR

LINK_ID = "4616253"
MODEL_PATH = OUTPUT_DIR / "models" / "ols_models.joblib"
REQUIRED_WEATHER = (
    "rain_level", "precip_mm", "precip_prev3h", "snowfall_cm",
    "snow_24h", "temperature_c", "wind_kmh",
)


def next_target(now: pd.Timestamp) -> pd.Timestamp:
    """Return the next future 8 a.m. on a project weekday, in New York time."""
    local = now.tz_convert(LOCAL_TZ).tz_localize(None)
    candidates = data.add_calendar(pd.DataFrame({
        "hour_start": pd.date_range(local.normalize() + pd.Timedelta("8h"), periods=7, freq="D")
    }))
    return candidates.loc[candidates["hour_start"].gt(local) & candidates["is_offday"].eq(0), "hour_start"].iloc[0]


def model_a_weather(at: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    expected = pd.date_range(end=at, periods=24, freq="h")
    current_utc = now.tz_convert("UTC").floor("h")
    start_utc = expected[0].tz_localize(LOCAL_TZ).tz_convert("UTC")
    target_utc = at.tz_localize(LOCAL_TZ).tz_convert("UTC")
    weather = fetch_bronx_forecast(
        past_hours=max(0, (current_utc - start_utc) // pd.Timedelta("1h") + 1),
        forecast_hours=(target_utc - current_utc) // pd.Timedelta("1h") + 1,
    )
    bronx = weather.loc[weather["point_id"].eq(BRONX_POINT.point_id)].set_index("hour_start")
    missing = expected.difference(bronx.index)
    if len(missing):
        raise SystemExit(f"Missing Bronx weather hours for Model A: {', '.join(missing.astype(str))}")

    window = bronx.loc[expected].rename_axis("hour_start")
    # The rolling builders accept partial sums, so check raw lookback inputs first.
    if (window["snowfall_cm"].isna().any()
            or window["precipitation_mm"].tail(4).isna().any()
            or window.iloc[-1][["temperature_c", "wind_speed_kmh"]].isna().any()):
        raise SystemExit(f"Incomplete Bronx weather values for Model A at {at} (New York time).")
    features = weather_features(window.reset_index())
    target = features.loc[features["hour_start"].eq(at)]
    if len(target) != 1 or target[list(REQUIRED_WEATHER)].isna().any(axis=None):
        raise SystemExit(f"Missing Model A weather features at {at} (New York time).")
    return target


def main() -> None:
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Missing Model A bundle: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or not {"model_a", "normals"} <= bundle.keys():
        raise SystemExit(f"Expected model_a and normals in {MODEL_PATH}")
    model = bundle["model_a"]
    if getattr(model, "with_traffic", None) is not False or bundle["normals"] is None:
        raise SystemExit(f"Expected a weather-only Model A and fitted normals in {MODEL_PATH}")

    links = pd.read_parquet(data.CACHE_DIR / "links.parquet")
    link = links.loc[links["link_id"].astype(str).eq(LINK_ID) &
                     links["weather_point_id"].eq(BRONX_POINT.point_id)].copy()
    if len(link) != 1:
        raise SystemExit(f"Expected one metadata row for Bronx link {LINK_ID}.")
    link["road_type"] = link["link_name"].map(data.road_type)
    now = pd.Timestamp.now(tz=LOCAL_TZ)
    at = next_target(now)
    row = data.add_calendar(link.assign(hour_start=at, avg_speed_mph=float("nan")))
    row = apply_normals(join_weather(row, model_a_weather(at, now)), bundle["normals"])
    baseline = row["normal_wk"].iloc[0]
    if pd.isna(baseline):
        raise SystemExit(f"No fitted dry-weather baseline for Bronx link {LINK_ID} at {at}.")
    prediction = model.predict(row)[0]
    print(f"Bronx link {LINK_ID} | Target: {at} (New York time)")
    print(f"Model A predicted speed: {prediction:.2f} mph")
    print(f"Fitted dry-weather baseline: {baseline:.2f} mph")


if __name__ == "__main__":
    main()
