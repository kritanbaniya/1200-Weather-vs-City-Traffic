"""Predict every segment's speed for one hour with a trained boosted model.

    python -m src.ml.predict --at "2026-11-25 17:00"               # 6h ahead (default)
    python -m src.ml.predict --at "2026-11-25 17:00" --horizon 24
    python -m src.ml.predict --at "2026-11-25 17:00" --link 4616257
    python -m src.ml.predict --at "2026-11-25 17:00" --csv out.csv

The model uses traffic observed up to `at - horizon` and the weather at `at`.
For an hour inside the loaded data the actual speed is printed next to the
prediction. For an hour after the last loaded traffic it still predicts, as
long as weather for that hour is in weather_point_hourly. Real future hours
need forecast weather loaded into that table (not built yet).

Run `python -m src.ml.train` first: it saves the models in outputs/ml/models/.
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from src.ml import data as D
from src.ml.features import apply_normals, join_weather, traffic_lag_features, weather_features
from src.ml.train import OUTPUT_DIR


def predict_hour(at: pd.Timestamp, horizon: int, refresh: bool = False) -> pd.DataFrame:
    path = OUTPUT_DIR / "models" / f"boost_h{horizon}.joblib"
    if not path.exists():
        raise SystemExit(f"{path} not found. Train first: python -m src.ml.train (horizons 1, 6, 24).")
    bundle = joblib.load(path)
    model, normals = bundle["model"], bundle["normals"]

    tables = D.load_tables(refresh=refresh)
    wfeat = weather_features(tables["weather"])
    if at not in set(wfeat["hour_start"]):
        raise SystemExit(f"No weather for {at} in weather_point_hourly; load it before predicting.")

    base = D.model_frame(tables)
    # History needed for the lags (a week plus the horizon), plus the target hour.
    start = at - pd.Timedelta(hours=168 + horizon + 24)
    hist = base.loc[(base["hour_start"] >= start) & (base["hour_start"] < at)]
    target = base.loc[base["hour_start"] == at]

    # Segments with no reading at `at` (or `at` past the loaded data) still get a row.
    links = tables["links"].copy()
    links["road_type"] = links["link_name"].map(D.road_type)
    active = links.loc[links["link_id"].isin(hist["link_id"].unique())]
    missing = active.loc[~active["link_id"].isin(target["link_id"])]
    if len(missing):
        filler = D.add_calendar(missing.assign(hour_start=at, avg_speed_mph=np.nan, avg_travel_time_sec=np.nan,
                                               reading_count=np.nan))
        filler["weather_point_id"] = filler["weather_point_id"].astype(int)
        target = pd.concat([target, filler], ignore_index=True)

    frame = join_weather(pd.concat([hist, target], ignore_index=True), wfeat)
    frame = apply_normals(frame, normals)
    frame = pd.concat([frame, traffic_lag_features(frame, horizon)], axis=1)
    rows = frame.loc[frame["hour_start"] == at].copy()
    rows["predicted_mph"] = model.predict(rows)
    rows["predicted_vs_normal_pct"] = (rows["predicted_mph"] / rows["normal_wk"] - 1) * 100
    cols = ["link_id", "link_name", "borough", "road_type", "rain_level", "precip_mm", "normal_wk",
            "predicted_mph", "predicted_vs_normal_pct", "avg_speed_mph"]
    return rows[cols].rename(columns={"normal_wk": "dry_normal_mph", "avg_speed_mph": "actual_mph"}).sort_values(
        "predicted_vs_normal_pct"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--at", required=True, help='target hour, New York time, e.g. "2026-11-25 17:00"')
    ap.add_argument("--horizon", type=int, default=6, choices=(1, 6, 24))
    ap.add_argument("--link", help="only this link_id")
    ap.add_argument("--csv", help="also write the table to this CSV path")
    ap.add_argument("--refresh", action="store_true", help="re-read MySQL instead of data/cache/")
    args = ap.parse_args()

    at = pd.Timestamp(args.at).floor("h")
    out = predict_hour(at, args.horizon, args.refresh)
    if args.link:
        out = out.loc[out["link_id"] == args.link]
    if args.csv:
        out.to_csv(args.csv, index=False)
    print(f"Forecast for {at} made with traffic up to {at - pd.Timedelta(hours=args.horizon)}")
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.1f}".format):
        print(out.to_string(index=False))
    if out["actual_mph"].notna().any():
        ok = out["actual_mph"].notna()
        rmse = np.sqrt(np.mean((out.loc[ok, "predicted_mph"] - out.loc[ok, "actual_mph"]) ** 2))
        print(f"\nRMSE vs actual over {ok.sum()} segments: {rmse:.2f} mph")


if __name__ == "__main__":
    main()
