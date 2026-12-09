"""Fetch eight hourly forecasts for the Bronx weather point.

Preview from the repo root with `python -m src.ml.forecast_weather`.
"""

from __future__ import annotations

import pandas as pd
import requests

from src.bulk_load import BOROUGH_POINTS, LOCAL_TZ, WEATHER_VARS, WeatherPoint, build_weather

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_HOURS = 8
BRONX_POINT = next(point for point in BOROUGH_POINTS if point.borough == "Bronx")


def fetch_bronx_forecast(
    *, forecast_hours: int = FORECAST_HOURS, past_hours: int = 0
) -> pd.DataFrame:
    return fetch_point_forecast(BRONX_POINT, forecast_hours=forecast_hours, past_hours=past_hours)


def fetch_point_forecast(
    point: WeatherPoint, *, forecast_hours: int = FORECAST_HOURS, past_hours: int = 0,
    timezone: str = LOCAL_TZ,
) -> pd.DataFrame:
    """Return hourly weather starting `past_hours` before the current hour."""
    hours = past_hours + forecast_hours
    history = {"past_hours": past_hours} if past_hours else {}
    # One extra timestamp supplies the final hour's totals. Another covers
    # the duplicate local hour that build_weather drops at fall-back.
    response = requests.get(
        FORECAST_URL,
        params={
            "latitude": point.latitude,
            "longitude": point.longitude,
            "hourly": ",".join(WEATHER_VARS),
            "forecast_hours": forecast_hours + 2,
            **history,
            "timezone": "GMT",
            "temperature_unit": "celsius",
            "precipitation_unit": "mm",
            "wind_speed_unit": "kmh",
        },
        timeout=30,
    )
    response.raise_for_status()
    hourly = response.json()["hourly"]
    utc = pd.to_datetime(hourly["time"], utc=True).sort_values()
    if len(utc) < hours + 1 or not utc.equals(
        pd.date_range(utc[0], periods=len(utc), freq="h")
    ):
        raise RuntimeError("Open-Meteo returned too few or nonconsecutive forecast hours")

    local = utc.tz_convert(timezone)
    weather = build_weather(point.point_id, hourly, local[0].date(), local[-1].date(), timezone=timezone)
    # The last UTC sample has no following end-of-hour total.
    complete = weather.loc[weather["hour_start"] < local[-1].tz_localize(None)]
    if len(complete) < hours:
        raise RuntimeError(f"Open-Meteo returned fewer than {hours} aligned weather hours")
    return complete.head(hours)


if __name__ == "__main__":
    print(fetch_bronx_forecast().to_string(index=False))
