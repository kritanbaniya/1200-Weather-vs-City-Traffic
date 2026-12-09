import unittest

import numpy as np
import pandas as pd

from src.ml import data as D
from src.ml.evaluate import compare, metrics
from src.ml.features import (
    apply_normals,
    fit_normals,
    rain_level,
    traffic_lag_features,
    weather_features,
)
from src.ml.models import OLSModel, ols_design
from src.ml.vecm import VECMForecaster


class RoadTypeTests(unittest.TestCase):
    def test_examples(self) -> None:
        cases = {
            "LINCOLN TUNNEL E CENTER TUBE NJ - NY": "tunnel",
            "QMT E Manhattan Side - Toll Plaza": "tunnel",
            "VNB E SI GANTRY UPPER LEVEL - BROOKLYN GANTRY UPPER LEVEL": "bridge",
            "TBB N QUEENS ANCHORAGE - BE N": "bridge",
            "Belt Pkwy W 182nd St - JFK Expressway": "parkway",
            "BRP N WATSON AVENUE - FORDHAM ROAD": "parkway",
            "12th Ave N 40th - 57th St": "arterial",
            "Westside Hwy S GWB - 57th St": "bridge",  # names the GWB approach
            "LIE E 84TH ST - 108TH ST": "expressway",
            "SIE W BRADLEY AVENUE - WOOLEY AVENUE": "expressway",
        }
        for name, expected in cases.items():
            self.assertEqual(D.road_type(name), expected, name)
        self.assertEqual(D.road_type(None), "expressway")


class CalendarTests(unittest.TestCase):
    def test_holiday_counts_as_offday_and_sunday(self) -> None:
        df = pd.DataFrame({"hour_start": pd.to_datetime(["2026-11-26 08:00", "2026-11-25 08:00"])})
        out = D.add_calendar(df)  # Thanksgiving, then the Wednesday before
        self.assertEqual(out["is_offday"].tolist(), [1, 0])
        self.assertEqual(out["dow_eff"].tolist(), [6, 2])
        self.assertEqual(out["is_rush"].tolist(), [0, 1])


class RainLevelTests(unittest.TestCase):
    def test_deck_thresholds_in_inches(self) -> None:
        mm = pd.Series([0, 0.1, 0.508, 2.54, 7.62, np.nan])  # 0, .004, .02, .1, .3 in
        self.assertEqual(
            rain_level(mm).tolist()[:5], ["dry", "trace", "light", "moderate", "heavy"]
        )
        self.assertTrue(pd.isna(rain_level(mm).iloc[5]))


def _weather(precip, snow=None, start="2026-01-01 00:00"):
    n = len(precip)
    return pd.DataFrame(
        {
            "point_id": 1,
            "hour_start": pd.date_range(start, periods=n, freq="h"),
            "temperature_c": 5.0,
            "precipitation_mm": precip,
            "rain_mm": precip,
            "snowfall_cm": snow if snow is not None else [0.0] * n,
            "weather_code": 0,
            "wind_speed_kmh": 10.0,
        }
    )


class WeatherFeatureTests(unittest.TestCase):
    def test_history_and_dry_flag(self) -> None:
        f = weather_features(_weather([0, 1.0, 0, 0, 0, 0]))
        self.assertTrue(np.isnan(f["precip_prev3h"].iloc[0]))  # no history yet
        self.assertEqual(f["precip_prev3h"].tolist()[1:], [0, 1, 1, 1, 0])
        self.assertEqual(f["hours_since_precip"].tolist(), [72, 0, 1, 2, 3, 4])
        # Wet roads for 3 hours after the rain stops.
        self.assertEqual(f["is_dry"].tolist(), [1, 0, 0, 0, 0, 1])

    def test_snow_keeps_day_not_dry(self) -> None:
        snow = [0.5] + [0.0] * 30
        f = weather_features(_weather([0.0] * 31, snow))
        self.assertEqual(f["is_dry"].iloc[23], 0)
        self.assertEqual(f["is_dry"].iloc[24], 1)

    def test_gap_hour_is_filled_not_shifted(self) -> None:
        w = _weather([1.0, 0.0, 0.0, 0.0]).drop(index=1)
        f = weather_features(w)
        self.assertEqual(len(f), 4)
        self.assertTrue(np.isnan(f["precip_mm"].iloc[1]))


def _traffic(n_hours=24 * 15, links=("1", "2"), seed=0):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2026-03-02", periods=n_hours, freq="h")
    rows = []
    for link in links:
        base = 50 if link == "1" else 30
        for h in hours:
            rows.append((link, h, base - 10 * (h.hour in (8, 17)) + rng.normal(0, 1)))
    df = pd.DataFrame(rows, columns=["link_id", "hour_start", "avg_speed_mph"])
    df["avg_travel_time_sec"] = 3600 / df["avg_speed_mph"]
    df["borough"] = np.where(df["link_id"] == "1", "Queens", "Bronx")
    df["road_type"] = "expressway"
    df["is_dry"] = 1
    return D.add_calendar(df)


class NormalTests(unittest.TestCase):
    def test_normals_and_fallback_for_unseen_link(self) -> None:
        df = _traffic()
        normals = fit_normals(df.loc[df["link_id"] == "1"])
        out = apply_normals(df, normals)
        one = out.loc[(out["link_id"] == "1") & (out["hour"] == 8) & (out["is_offday"] == 0)]
        self.assertAlmostEqual(one["normal_wk"].iloc[0], 40, delta=1.0)
        self.assertFalse(out["normal_wk"].isna().any())  # link 2 falls back to broader groups
        self.assertFalse(out["normal_dow"].isna().any())

    def test_dry_only(self) -> None:
        df = _traffic()
        df.loc[df["hour"] == 3, "avg_speed_mph"] = 5.0
        df.loc[df["hour"] == 3, "is_dry"] = 0
        df.loc[(df["hour"] == 3) & (df["date"] == df["date"].min()), "is_dry"] = 1
        df.loc[(df["hour"] == 3) & (df["date"] == df["date"].min()), "avg_speed_mph"] = 50.0
        out = apply_normals(df, fit_normals(df))
        # Only one dry 3 AM hour per link, below every group's minimum: falls back.
        self.assertGreater(out.loc[out["hour"] == 3, "normal_wk"].min(), 20)


class LagTests(unittest.TestCase):
    def setUp(self) -> None:
        df = _traffic(links=("1",))
        df = apply_normals(df, fit_normals(df))
        self.df = df.drop(index=df.index[50]).reset_index(drop=True)  # one missing hour

    def test_lag_uses_clock_time_and_no_future(self) -> None:
        lags = traffic_lag_features(self.df, horizon=6)
        dev = self.df.set_index("hour_start")["dev_wk"]
        for i in (60, 100, 200):
            t = self.df["hour_start"].iloc[i]
            expected = dev.get(t - pd.Timedelta(hours=6), np.nan)
            got = lags["dev_lag_h"].iloc[i]
            if np.isnan(expected):
                self.assertTrue(np.isnan(got))
            else:
                self.assertAlmostEqual(got, expected)
        # Row 50+6 (hour 56 in the original) looks back at the dropped hour.
        missing_t = pd.Timestamp("2026-03-02") + pd.Timedelta(hours=50)
        row = self.df.index[self.df["hour_start"] == missing_t + pd.Timedelta(hours=6)][0]
        self.assertTrue(np.isnan(lags.loc[row, "dev_lag_h"]))

    def test_day_and_week_lags_respect_horizon(self) -> None:
        lags = traffic_lag_features(self.df, horizon=30)
        i = 24 * 10
        t = self.df["hour_start"].iloc[i]
        dev = self.df.set_index("hour_start")["dev_wk"]
        self.assertAlmostEqual(lags["dev_lag_day"].iloc[i], dev[t - pd.Timedelta(hours=48)])
        self.assertAlmostEqual(lags["dev_lag_week"].iloc[i], dev[t - pd.Timedelta(hours=168)])
        self.assertTrue(np.isnan(lags["dev_lag_week"].iloc[100]))  # less than a week of history

    def test_rejects_zero_horizon(self) -> None:
        with self.assertRaises(ValueError):
            traffic_lag_features(self.df, horizon=0)


class OLSTests(unittest.TestCase):
    def test_recovers_rain_effect(self) -> None:
        rng = np.random.default_rng(1)
        n = 4000
        level = rng.choice(["dry", "trace", "light", "moderate", "heavy"], n, p=[0.8, 0.08, 0.06, 0.04, 0.02])
        df = pd.DataFrame(
            {
                "rain_level": level,
                "precip_mm": np.where(level == "dry", 0, 1.0),
                "precip_prev3h": 0.0,
                "snowfall_cm": 0.0,
                "snow_24h": 0.0,
                "temperature_c": 10.0,
                "wind_kmh": 10.0,
                "is_rush": rng.integers(0, 2, n),
                "road_type": "expressway",
                "date": pd.to_datetime("2026-01-01") + pd.to_timedelta(rng.integers(0, 100, n), unit="D"),
                "normal_wk": 50.0,
            }
        )
        effect = pd.Series({"dry": 0, "trace": -0.01, "light": -0.03, "moderate": -0.07, "heavy": -0.1})
        df["dev_wk"] = df["rain_level"].map(effect) + rng.normal(0, 0.01, n)
        df["avg_speed_mph"] = 50 * (1 + df["dev_wk"])
        m = OLSModel(with_traffic=False).fit(df)
        self.assertAlmostEqual(m.result.params["rain_moderate"], -0.07, delta=0.01)
        pred = m.predict(df)
        self.assertLess(np.sqrt(np.mean((pred - df["avg_speed_mph"]) ** 2)), 1.0)

    def test_model_b_adds_traffic_columns(self) -> None:
        df = pd.DataFrame(
            {
                "rain_level": ["dry"],
                "precip_mm": [0.0],
                "precip_prev3h": [0.0],
                "snowfall_cm": [0.0],
                "snow_24h": [0.0],
                "temperature_c": [10.0],
                "wind_kmh": [5.0],
                "is_rush": [0],
                "road_type": ["bridge"],
                "dev_lag_day": [np.nan],
                "dev_mean24_h": [-0.2],
                "dev_lag_week": [0.1],
            }
        )
        a, b = ols_design(df, False), ols_design(df, True)
        extra = set(b.columns) - set(a.columns)
        self.assertIn("dev_yesterday_same_hour", extra)
        self.assertEqual(b["dev_yesterday_same_hour"].iloc[0], 0.0)
        self.assertEqual(b["dev_yesterday_same_hour_missing"].iloc[0], 1.0)


class EvaluateTests(unittest.TestCase):
    def test_metrics_and_skill(self) -> None:
        m = metrics(np.array([10.0, 20.0]), np.array([12.0, 18.0]), reference=np.array([14.0, 16.0]))
        self.assertAlmostEqual(m["mae"], 2.0)
        self.assertAlmostEqual(m["rmse"], 2.0)
        self.assertAlmostEqual(m["skill_vs_reference"], 0.75)

    def test_compare_detects_better_model(self) -> None:
        rng = np.random.default_rng(2)
        n = 24 * 60
        actual = rng.normal(40, 5, n)
        dates = pd.Series(pd.date_range("2026-01-01", periods=n, freq="h").normalize())
        worse = actual + rng.normal(0, 3, n)
        better = actual + rng.normal(0, 1, n)
        res = compare(actual, worse, better, dates, n_boot=200)
        self.assertGreater(res["rmse_reduction_mph"], 1.5)
        self.assertLess(res["paired_t_p"], 1e-6)
        self.assertGreater(res["boot_ci95_reduction_mph"][0], 0)
        same = compare(actual, worse, worse, dates, n_boot=50)
        self.assertEqual(same["rmse_reduction_mph"], 0.0)


class VECMTests(unittest.TestCase):
    def test_manual_recursion_matches_statsmodels(self) -> None:
        rng = np.random.default_rng(0)
        n = 600
        x = rng.normal(size=(n, 2))
        y = np.zeros((n, 3))
        for t in range(1, n):
            y[t] = 0.6 * y[t - 1] + 0.3 * x[t, 0] - 0.1 * x[t, 1] + rng.normal(scale=0.1, size=3)
        f = VECMForecaster(k_ar_diff=2, coint_rank=2).fit(pd.DataFrame(y), pd.DataFrame(x))
        mine = f.one_step_in_sample(y, x)
        np.testing.assert_allclose(mine, f.result.fittedvalues[-len(mine):], atol=1e-10)
        origins = np.arange(10, 20)
        one = f.rolling_forecast(pd.DataFrame(y), pd.DataFrame(x), origins, 1)
        np.testing.assert_allclose(one, mine[origins + 1 - 3], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
