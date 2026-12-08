import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.bulk_load import WEATHER_VARS
from src.ml import predict_model_a as demo


class ModelADemoTests(unittest.TestCase):
    def test_next_target_skips_past_morning_holiday_and_weekend(self):
        now = pd.Timestamp("2026-07-02 08:00", tz=demo.LOCAL_TZ)
        self.assertEqual(demo.next_target(now), pd.Timestamp("2026-07-06 08:00"))

    def test_fetch_covers_snow_window_and_aligns_target_totals(self):
        now = pd.Timestamp("2026-12-07 23:30", tz=demo.LOCAL_TZ)
        at = demo.next_target(now)
        utc = pd.date_range("2026-12-07 13:00", periods=27, freq="h")
        hourly = {"time": utc.strftime("%Y-%m-%dT%H:%M").tolist()}
        hourly.update({field: list(range(len(utc))) for field in WEATHER_VARS})
        with patch("src.ml.forecast_weather.requests.get", return_value=Mock(json=lambda: {"hourly": hourly})) as get:
            row = demo.model_a_weather(at, now).iloc[0]

        params = get.call_args.kwargs["params"]
        self.assertEqual(params["past_hours"], 15)
        self.assertEqual(params["forecast_hours"], 12)
        self.assertEqual(row["hour_start"], at)
        self.assertEqual(row["temperature_c"], 24)
        self.assertEqual(row["precip_mm"], 25)
        self.assertEqual(row["precip_prev3h"], 22 + 23 + 24)
        self.assertEqual(row["snow_24h"], sum(range(2, 26)))

    def test_missing_history_stops_before_scoring(self):
        now = pd.Timestamp("2026-12-07 23:30", tz=demo.LOCAL_TZ)
        at = demo.next_target(now)
        incomplete = pd.DataFrame({"point_id": [1], "hour_start": [at]})
        with patch.object(demo, "fetch_bronx_forecast", return_value=incomplete):
            with self.assertRaisesRegex(SystemExit, "Missing Bronx weather hours"):
                demo.model_a_weather(at, now)
