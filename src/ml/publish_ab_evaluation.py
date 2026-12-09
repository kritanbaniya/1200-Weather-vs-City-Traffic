"""Publish Arsh's held-out Model A/B evaluation to MySQL for Tableau."""

from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pymysql

from src.bulk_load import connect, schema_statements
from src.config import PROJECT_ROOT, Settings
from src.ml import data
from src.ml.evaluate import metrics
from src.ml.features import apply_normals, join_weather, traffic_lag_features, weather_features
from src.ml.train import OUTPUT_DIR, TEST_START

TEST_END = pd.Timestamp("2026-12-01")  # exclusive
MODEL_PATH = OUTPUT_DIR / "models" / "ols_models.joblib"
SCHEMA_PATH = PROJECT_ROOT / "sql" / "model_ab_evaluation_schema.sql"
MODEL_INPUTS = [
    "normal_wk", "precip_mm", "precip_prev3h", "snowfall_cm", "snow_24h",
    "temperature_c", "wind_kmh", "dev_lag_day", "dev_mean24_h", "dev_lag_week",
]
INSERT_SQL = """
    INSERT INTO model_ab_evaluation (
        link_id, link_name, borough, hour_start_ny, observed_speed_mph,
        model_a_speed_mph, model_b_speed_mph,
        model_a_absolute_error_mph, model_b_absolute_error_mph
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def read_inputs(connection) -> dict[str, pd.DataFrame]:
    queries = {"links": data.LINKS_SQL, "traffic": data.TRAFFIC_SQL, "weather": data.WEATHER_SQL}
    bounds = ((TEST_START - pd.Timedelta(days=7)).to_pydatetime(), TEST_END.to_pydatetime())
    tables = {}
    with connection.cursor() as cursor:
        for name, query in queries.items():
            if name == "links":
                cursor.execute(query)
            else:
                cursor.execute(query + " WHERE hour_start >= %s AND hour_start < %s", bounds)
            frame = pd.DataFrame(cursor.fetchall(), columns=[column[0] for column in cursor.description])
            if frame.empty:
                raise ValueError(f"MySQL returned no {name} data for the evaluation and its lookback.")
            tables[name] = data._coerce(name, frame)
    return tables


def score(tables: dict[str, pd.DataFrame], bundle: dict) -> pd.DataFrame:
    traffic = data.model_frame(tables)
    held_out = traffic["hour_start"].between(TEST_START, TEST_END, inclusive="left")
    if not held_out.any():
        raise ValueError("No usable observed road-hours in MySQL for Sep–Nov 2026.")

    weather = weather_features(tables["weather"])
    by_point = weather.groupby("point_id", sort=False)
    # The feature builder allows partial windows. Require the observations
    # behind both OLS weather-history inputs before accepting a target hour.
    weather.loc[
        ~by_point["precip_mm"].transform(lambda p: p.shift().rolling(3).count().eq(3)),
        "precip_prev3h",
    ] = np.nan
    weather.loc[
        ~by_point["snowfall_cm"].transform(lambda s: s.rolling(24).count().eq(24)),
        "snow_24h",
    ] = np.nan

    traffic = apply_normals(traffic, bundle["normals"])
    lags = traffic_lag_features(traffic, horizon=24)
    test = join_weather(traffic.join(lags).loc[held_out], weather)
    complete = np.isfinite(test[MODEL_INPUTS].to_numpy(dtype=float)).all(axis=1)
    complete &= test[["link_name", "borough", "rain_level"]].notna().all(axis=1)
    test = test.loc[complete]
    if test.empty:
        raise ValueError(
            "No held-out MySQL road-hours have observed speed, complete weather, "
            "a saved dry normal, and all three Model B traffic features."
        )

    rows = test[["link_id", "link_name", "borough", "hour_start", "avg_speed_mph"]].rename(
        columns={"hour_start": "hour_start_ny", "avg_speed_mph": "observed_speed_mph"}
    )
    for model in ("model_a", "model_b"):
        prediction = bundle[model].predict(test)
        if not np.isfinite(prediction).all():
            raise ValueError(f"{model} returned a non-finite prediction on complete inputs.")
        rows[f"{model}_speed_mph"] = prediction

    for model in ("model_a", "model_b"):
        rows[f"{model}_absolute_error_mph"] = (
            rows[f"{model}_speed_mph"] - rows["observed_speed_mph"]
        ).abs()
    return rows


def publish(connection, rows: pd.DataFrame) -> tuple[tuple, tuple]:
    actual = rows["observed_speed_mph"]
    expected_mae = [
        metrics(actual, rows[f"{model}_speed_mph"])["mae"] for model in ("model_a", "model_b")
    ]
    try:
        with connection.cursor() as cursor:
            for statement in schema_statements(SCHEMA_PATH):
                cursor.execute(statement)
            # Replace the snapshot in a single transaction so corrected inputs
            # can remove a previously eligible hour.
            cursor.execute("DELETE FROM model_ab_evaluation")
            for start in range(0, len(rows), 5000):
                cursor.executemany(INSERT_SQL, rows.iloc[start:start + 5000].itertuples(index=False, name=None))
            cursor.execute("""
                SELECT COUNT(*), AVG(model_a_absolute_error_mph), AVG(model_b_absolute_error_mph)
                FROM model_ab_evaluation
            """)
            summary = cursor.fetchone()
            if summary[0] != len(rows) or not np.allclose(summary[1:], expected_mae):
                raise ValueError("MySQL row count or MAE differs from the scored road-hours.")
            cursor.execute("SELECT * FROM model_ab_evaluation ORDER BY link_id, hour_start_ny LIMIT 1")
            sample = cursor.fetchone()
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return summary, sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-bundle", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    settings = Settings.from_env()
    try:
        bundle = joblib.load(args.model_bundle)
        with closing(connect(settings)) as connection:
            tables = read_inputs(connection)
            connection.commit()
            summary, sample = publish(connection, score(tables, bundle))
    except (OSError, ValueError, pymysql.MySQLError) as exc:
        parser.exit(
            1, f"Dashboard 3 ({settings.mysql_host}:{settings.mysql_port}/{settings.mysql_database}): {exc}\n"
        )

    count, mae_a, mae_b = summary
    print(f"Published and verified {count:,} road-hours in model_ab_evaluation.")
    print(f"Model A MAE {mae_a:.4f} mph | Model B MAE {mae_b:.4f} mph")
    print(f"Sample road-hour: {sample}")


if __name__ == "__main__":
    main()
