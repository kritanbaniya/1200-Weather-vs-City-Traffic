import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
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
        with patch.object(demo, "fetch_point_forecast", return_value=incomplete):
            with self.assertRaisesRegex(SystemExit, "Missing Bronx weather hours"):
                demo.model_a_weather(at, now)

    def test_export_uses_one_weather_request_per_point_and_reports_skips(self):
        now = pd.Timestamp("2026-12-07 23:30", tz=demo.LOCAL_TZ)
        at = demo.next_target(now)
        links = pd.DataFrame({
            "link_id": ["1", "2", "3", "4"],
            "link_name": ["A", "B", "C", "D"],
            "borough": ["Bronx", "Bronx", "Manhattan", "Bronx"],
            "weather_point_id": [1, 1, 2, 99],
        })
        bundle = {"model_a": Mock()}
        bundle["model_a"].predict.side_effect = lambda rows: rows["normal_wk"] + 1
        output = io.StringIO()
        with (
            TemporaryDirectory() as directory,
            patch.object(demo, "model_a_weather") as weather,
            patch.object(demo, "forecast_rows", side_effect=lambda rows, *_: rows.assign(normal_wk=40.0)),
            redirect_stdout(output),
        ):
            destination = Path(directory) / "forecasts.csv"
            demo.export_forecasts(links, at, now, bundle, destination)
            result = pd.read_csv(destination, dtype={"link_id": str})

        self.assertEqual([call.args[2].point_id for call in weather.call_args_list], [1, 2])
        self.assertEqual(result.columns.tolist(), demo.EXPORT_COLUMNS)
        self.assertEqual(result["link_id"].tolist(), ["1", "2", "3"])
        self.assertEqual(result["forecast_time_ny"].unique().tolist(), ["2026-12-08T08:00:00-05:00"])
        self.assertEqual(result["predicted_speed_mph"].tolist(), [41.0] * 3)
        self.assertIn("4 | D | Bronx | missing or unsupported weather_point_id", output.getvalue())

    def test_mysql_mode_loads_links_and_publishes_without_cache_files(self):
        links = pd.DataFrame({
            "link_id": ["4616253"], "link_name": ["CBE E Taylor Avenue"],
            "borough": ["Bronx"], "weather_point_id": [1],
        })
        now = pd.Timestamp("2026-12-07 23:30", tz=demo.LOCAL_TZ)
        utc = pd.date_range("2026-12-07 13:00", periods=27, freq="h")
        hourly = {"time": utc.strftime("%Y-%m-%dT%H:%M").tolist()}
        hourly.update({field: [0.0] * len(utc) for field in WEATHER_VARS})
        model = Mock(with_traffic=False)
        model.predict.return_value = [42.5]
        settings = demo.Settings()
        with (
            patch("sys.argv", ["predict_model_a", "--mysql"]),
            patch.object(demo, "MODEL_PATH") as path,
            patch.object(demo.joblib, "load", return_value={"model_a": model, "normals": object()}),
            patch.object(demo.Settings, "from_env", return_value=settings),
            patch.object(demo.data, "_query", return_value=links) as query,
            patch.object(pd.Timestamp, "now", return_value=now),
            patch("src.ml.forecast_weather.requests.get",
                  return_value=Mock(json=lambda: {"hourly": hourly})) as weather_request,
            patch.object(demo, "apply_normals", side_effect=lambda rows, _: rows.assign(normal_wk=41.0)),
            patch.object(demo, "connect") as connect,
            patch.object(pd, "read_parquet", side_effect=AssertionError("Parquet read")),
            patch.object(pd.DataFrame, "to_csv", side_effect=AssertionError("CSV write")),
            patch.object(pd.DataFrame, "to_parquet", side_effect=AssertionError("Parquet write")),
            redirect_stdout(io.StringIO()),
        ):
            path.is_file.return_value = True
            demo.main()

        query.assert_called_once_with(demo.data.LINKS_SQL, settings)
        weather_request.assert_called_once()
        self.assertEqual(weather_request.call_args.args[0], "https://api.open-meteo.com/v1/forecast")
        self.assertEqual(model.predict.call_args.args[0]["snow_24h"].tolist(), [0.0])
        connect.assert_called_once_with(settings)
        connection = connect.return_value
        cursor = connection.cursor.return_value.__enter__.return_value
        self.assertTrue(any("VIEW vw_model_a_forecasts_current" in call.args[0]
                            for call in cursor.execute.call_args_list))
        sql, batch = cursor.executemany.call_args.args
        self.assertEqual(sql, demo.MYSQL_INSERT)
        generated, link, target, predicted, baseline = batch[0]
        self.assertEqual(generated, pd.Timestamp("2026-12-08 04:30").to_pydatetime())
        self.assertEqual(target, pd.Timestamp("2026-12-08 08:00").to_pydatetime())
        self.assertEqual((link, predicted, baseline), ("4616253", 42.5, 41.0))
        connection.commit.assert_called_once()
        connection.close.assert_called_once()
