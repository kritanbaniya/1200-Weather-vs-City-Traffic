"""Train, evaluate and compare every model; write the results.

    python -m src.ml.train              # main backtest (about 15-25 minutes)
    python -m src.ml.train --cv         # also leave-one-month-out (adds about 30 minutes)
    python -m src.ml.train --refresh    # re-read MySQL instead of data/cache/
    python -m src.ml.train --tune       # small hyperparameter search first

Main backtest: train on 2025-10-01 .. 2026-08-31 and test on
2026-09-01 .. 2026-11-30, the most recent three months, so it is evaluated like a
real forecast, on hours it never saw. Dry normals are learned from the training
months only. Boosted models stop early on July-August, then are refit on the
whole training window.

Writes small, reviewable results to reports/ml/ (committed) and large files
(test-set predictions, fitted models) to outputs/ml/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import PROJECT_ROOT
from src.ml import data as D
from src.ml.evaluate import compare, metrics, subset_masks
from src.ml.features import apply_normals, fit_normals, join_weather, traffic_lag_features, weather_features
from src.ml.models import DEFAULT_PARAMS, BoostedModel, OLSModel
from src.ml.ranking import rank_segments
from src.ml.vecm import VECMForecaster, borough_panel

TEST_START = pd.Timestamp("2026-09-01")
VAL_START = pd.Timestamp("2026-07-01")
HORIZONS = (1, 6, 24)
VECM_HORIZON = 6

REPORT_DIR = PROJECT_ROOT / "reports" / "ml"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ml"

MODEL_LABELS = {
    "dry_normal": "Dry normal (segment x weekday/weekend x hour)",
    "dow_normal": "Typical (segment x day of week x hour)",
    "model_a": "Model A: weather regression (OLS)",
    "model_b": "Model B: weather + yesterday's traffic (OLS)",
}
for _h in HORIZONS:
    MODEL_LABELS[f"persistence_h{_h}"] = f"Persistence: speed {_h}h earlier"
    MODEL_LABELS[f"boost_h{_h}"] = f"Boosted, {_h}h ahead"
    MODEL_LABELS[f"boost_h{_h}_noweather"] = f"Boosted, {_h}h ahead, no weather"

TUNE_GRID = (
    dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0),
    dict(learning_rate=0.05, max_leaf_nodes=127, min_samples_leaf=50, l2_regularization=1.0),
    dict(learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=0.0),
    dict(learning_rate=0.03, max_leaf_nodes=255, min_samples_leaf=200, l2_regularization=3.0),
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #

def prepare(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = D.load_tables(refresh=refresh)
    wfeat = weather_features(tables["weather"])
    df = join_weather(D.model_frame(tables), wfeat)
    return df, wfeat


def with_normals(df: pd.DataFrame, train_mask: np.ndarray) -> tuple[pd.DataFrame, dict]:
    normals = fit_normals(df.loc[train_mask])
    dfn = apply_normals(df, normals)
    lags = {h: traffic_lag_features(dfn, h) for h in HORIZONS}
    return dfn, {"normals": normals, "lags": lags}


def frame_for(dfn: pd.DataFrame, lags: dict, h: int) -> pd.DataFrame:
    return pd.concat([dfn, lags[h]], axis=1)


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #

def fit_boosted(dh, train_mask, val_mask, h, use_weather, params) -> BoostedModel:
    """Early-stop on the validation months, then refit on all training rows."""
    probe = BoostedModel(h, use_weather=use_weather, params=dict(params)).fit(
        dh.loc[train_mask & ~val_mask], dh.loc[val_mask]
    )
    final_params = {**params, "max_iter": int(probe.n_iter * 1.1) + 1, "early_stopping": False}
    name = f"boost_h{h}" + ("" if use_weather else "_noweather")
    return BoostedModel(h, use_weather=use_weather, params=final_params, name=name).fit(dh.loc[train_mask])


def tune(dfn, lags, train_mask, val_mask) -> dict:
    dh = frame_for(dfn, lags, 6)
    best, best_rmse = None, np.inf
    for cand in TUNE_GRID:
        params = {**DEFAULT_PARAMS, **cand}
        m = BoostedModel(6, params=params).fit(dh.loc[train_mask & ~val_mask], dh.loc[val_mask])
        val = dh.loc[val_mask]
        rmse = metrics(val["avg_speed_mph"], m.predict(val))["rmse"]
        log(f"  tune {cand} -> val RMSE {rmse:.3f} mph, {m.n_iter} trees")
        if rmse < best_rmse:
            best, best_rmse = params, rmse
    return best


# --------------------------------------------------------------------------- #
# Main backtest
# --------------------------------------------------------------------------- #

def main_backtest(df: pd.DataFrame, wfeat: pd.DataFrame, do_tune: bool) -> dict:
    train_mask = (df["hour_start"] < TEST_START).to_numpy()
    test_mask = ~train_mask
    val_mask = (df["hour_start"] >= VAL_START).to_numpy() & train_mask
    log(f"rows: train {train_mask.sum():,}, test {test_mask.sum():,}")

    dfn, extra = with_normals(df, train_mask)
    lags = extra["lags"]
    test = dfn.loc[test_mask]
    preds = pd.DataFrame(index=test.index)
    preds["dry_normal"] = test["normal_wk"]
    preds["dow_normal"] = test["normal_dow"]

    d24 = frame_for(dfn, lags, 24)
    log("fitting Model A and Model B (OLS)")
    model_a = OLSModel(with_traffic=False, name="model_a").fit(d24.loc[train_mask])
    model_b = OLSModel(with_traffic=True, name="model_b").fit(d24.loc[train_mask])
    preds["model_a"] = model_a.predict(d24.loc[test_mask])
    preds["model_b"] = model_b.predict(d24.loc[test_mask])

    params = dict(DEFAULT_PARAMS)
    if do_tune:
        log("tuning boosted model on the validation months")
        params = tune(dfn, lags, train_mask, val_mask)
    boosted = {}
    for h in HORIZONS:
        dh = frame_for(dfn, lags, h)
        preds[f"persistence_h{h}"] = dh.loc[test_mask, "speed_lag_h"].fillna(test["normal_dow"])
        for use_weather in (True, False):
            log(f"fitting boosted h={h} weather={use_weather}")
            m = fit_boosted(dh, train_mask, val_mask, h, use_weather, params)
            preds[m.name] = m.predict(dh.loc[test_mask])
            boosted[m.name] = m
            log(f"  {m.name}: {m.n_iter} trees")

    actual = test["avg_speed_mph"].to_numpy()
    masks = subset_masks(test)
    table = []
    for col in preds.columns:
        for subset, mask in masks.items():
            if mask.sum() == 0:
                continue
            row = metrics(actual[mask], preds[col].to_numpy()[mask], preds["dry_normal"].to_numpy()[mask])
            table.append({"model": col, "label": MODEL_LABELS.get(col, col), "subset": subset, **row})
    metric_table = pd.DataFrame(table)

    dates = test["date"]
    pairs = [
        ("dry_normal", "model_a", "Does weather beat the dry normal?"),
        ("model_a", "model_b", "Deck A/B test: does yesterday's traffic add to weather?"),
        ("model_b", "boost_h24", "Boosted vs OLS, both 24h ahead"),
    ]
    for h in HORIZONS:
        pairs.append((f"boost_h{h}_noweather", f"boost_h{h}", f"Value of weather at {h}h ahead"))
        pairs.append((f"persistence_h{h}", f"boost_h{h}", f"Boosted vs persistence at {h}h ahead"))
    comparisons = []
    for a, b, question in pairs:
        for subset in ("all", "any_precip", "moderate_or_heavy_rain"):
            mask = masks[subset]
            res = compare(actual[mask], preds[a].to_numpy()[mask], preds[b].to_numpy()[mask], dates[mask])
            comparisons.append({"question": question, "model_a": a, "model_b": b, "subset": subset, **res})

    log("permutation importance (boosted 6h)")
    importance = feature_importance(boosted["boost_h6"], frame_for(dfn, lags, 6).loc[test_mask])

    log("VECM (borough level)")
    vecm_res = vecm_backtest(dfn, wfeat, test, preds)

    # Save everything the report and other teammates need.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "models").mkdir(exist_ok=True)
    out_pred = test[
        ["hour_start", "link_id", "link_name", "borough", "road_type", "mid_latitude", "mid_longitude",
         "avg_speed_mph", "normal_wk", "precip_mm", "rain_level", "snowfall_cm", "temperature_c", "wind_kmh"]
    ].join(preds.add_prefix("pred_"))
    out_pred.to_parquet(OUTPUT_DIR / "test_predictions.parquet", index=False)
    out_pred.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    for name, m in boosted.items():
        if not name.endswith("_noweather"):
            joblib.dump({"model": m, "normals": extra["normals"]}, OUTPUT_DIR / "models" / f"{name}.joblib")
    coef_a, coef_b = model_a.coefficients(), model_b.coefficients()
    ols_r2 = {"model_a": float(model_a.result.rsquared), "model_b": float(model_b.result.rsquared)}
    for m in (model_a, model_b):
        m.result.remove_data()  # statsmodels keeps a copy of the training data otherwise (~1 GB)
    joblib.dump({"model_a": model_a, "model_b": model_b, "normals": extra["normals"]},
                OUTPUT_DIR / "models" / "ols_models.joblib")

    return {
        "metric_table": metric_table,
        "comparisons": pd.DataFrame(comparisons),
        "coef_a": coef_a,
        "coef_b": coef_b,
        "ols_r2": ols_r2,
        "importance": importance,
        "vecm": vecm_res,
        "params": params,
        "trees": {k: m.n_iter for k, m in boosted.items()},
        "counts": {
            "train_rows": int(train_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "links_in_test": int(test["link_id"].nunique()),
            "test_days": int(test["date"].nunique()),
        },
    }


def feature_importance(model: BoostedModel, frame: pd.DataFrame, n: int = 40_000) -> pd.DataFrame:
    sample = frame.sample(min(n, len(frame)), random_state=0)
    X = model._matrix(sample)
    y = model._target(sample)
    r = permutation_importance(
        model.model, X, y, scoring="neg_root_mean_squared_error", n_repeats=3, random_state=0, n_jobs=1
    )
    return (
        pd.DataFrame({"feature": X.columns, "rmse_increase_mph": r.importances_mean, "std": r.importances_std})
        .sort_values("rmse_increase_mph", ascending=False)
        .reset_index(drop=True)
    )


def vecm_backtest(dfn, wfeat, test, preds) -> dict:
    train_rows = dfn.loc[dfn["hour_start"] < TEST_START]
    dev, counts, exog = borough_panel(dfn, wfeat)
    hours = dev.index
    n_train = int((hours < TEST_START).sum())
    f = VECMForecaster().fit(dev.iloc[:n_train], exog.iloc[:n_train])
    h = VECM_HORIZON
    origins = np.arange(n_train - h, len(hours) - h)
    fc = pd.DataFrame(f.rolling_forecast(dev, exog, origins, h), index=hours[origins + h], columns=dev.columns)

    # Boosted 6h forecast aggregated to the same borough-hour mean deviation.
    agg = test[["hour_start", "borough", "normal_wk"]].assign(
        pred_dev=preds["boost_h6"] / test["normal_wk"] - 1.0
    ).pivot_table(index="hour_start", columns="borough", values="pred_dev", aggfunc="mean")
    actual = dev.loc[fc.index]
    persist = dev.shift(h).loc[fc.index]
    rows = []
    for b in dev.columns:
        ok = (counts.loc[fc.index, b] > 0).to_numpy()
        a = actual[b].to_numpy()[ok] * 100
        candidates = {
            "normal (0%)": np.zeros(ok.sum()),
            "persistence 6h": persist[b].fillna(0).to_numpy()[ok] * 100,
            "VECM 6h": fc[b].to_numpy()[ok] * 100,
            "boosted 6h (aggregated)": agg[b].reindex(fc.index).fillna(0).to_numpy()[ok] * 100,
        }
        for name, p in candidates.items():
            rows.append({"borough": b, "model": name, "rmse_pct_points": float(np.sqrt(np.mean((p - a) ** 2))),
                         "mae_pct_points": float(np.mean(np.abs(p - a))), "hours": int(ok.sum())})
    table = pd.DataFrame(rows)
    summary = table.groupby("model").apply(
        lambda g: pd.Series({"rmse_pct_points": float(np.sqrt(np.average(g["rmse_pct_points"] ** 2, weights=g["hours"]))),
                             "mae_pct_points": float(np.average(g["mae_pct_points"], weights=g["hours"]))}),
        include_groups=False,
    ).sort_values("rmse_pct_points")
    return {
        "k_ar_diff": f.k_ar_diff,
        "coint_rank": f.coint_rank,
        "train_hours": n_train,
        "by_borough": table,
        "summary": summary.reset_index(),
    }


# --------------------------------------------------------------------------- #
# Leave-one-month-out cross-validation
# --------------------------------------------------------------------------- #

def month_cv(df: pd.DataFrame, params: dict, trees: dict) -> pd.DataFrame:
    """Each month in turn is the test set; the others train. Covers the snow months."""
    month = df["hour_start"].dt.to_period("M")
    rows = []
    for m in sorted(month.unique()):
        test_mask = (month == m).to_numpy()
        train_mask = ~test_mask
        log(f"CV month {m}: test rows {test_mask.sum():,}")
        dfn, extra = with_normals(df, train_mask)
        lags = extra["lags"]
        test = dfn.loc[test_mask]
        actual = test["avg_speed_mph"].to_numpy()
        d24 = frame_for(dfn, lags, 24)
        preds = {
            "dry_normal": test["normal_wk"].to_numpy(),
            "model_a": OLSModel(False).fit(d24.loc[train_mask]).predict(d24.loc[test_mask]),
            "model_b": OLSModel(True).fit(d24.loc[train_mask]).predict(d24.loc[test_mask]),
        }
        for h in (6, 24):
            dh = frame_for(dfn, lags, h)
            for use_weather in (True, False):
                name = f"boost_h{h}" + ("" if use_weather else "_noweather")
                p = {**params, "max_iter": trees[name], "early_stopping": False}
                preds[name] = BoostedModel(h, use_weather=use_weather, params=p).fit(dh.loc[train_mask]).predict(
                    dh.loc[test_mask]
                )
        masks = subset_masks(test)
        for name, p in preds.items():
            for subset in ("all", "any_precip", "moderate_or_heavy_rain", "snow"):
                mask = masks[subset]
                if mask.sum() == 0:
                    continue
                sq = (p[mask] - actual[mask]) ** 2
                rows.append({"month": str(m), "model": name, "subset": subset, "n": int(mask.sum()),
                             "sse": float(sq.sum()), "rmse": float(np.sqrt(sq.mean()))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_reports(res: dict, ranking: pd.DataFrame, cv: pd.DataFrame | None) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    res["metric_table"].to_csv(REPORT_DIR / "metrics.csv", index=False)
    res["comparisons"].to_csv(REPORT_DIR / "model_comparisons.csv", index=False)
    res["coef_a"].to_csv(REPORT_DIR / "model_a_coefficients.csv", index_label="term")
    res["coef_b"].to_csv(REPORT_DIR / "model_b_coefficients.csv", index_label="term")
    res["importance"].to_csv(REPORT_DIR / "feature_importance_boost_h6.csv", index=False)
    res["vecm"]["by_borough"].to_csv(REPORT_DIR / "vecm_by_borough.csv", index=False)
    ranking.to_csv(REPORT_DIR / "road_weather_ranking.csv", index=False)
    if cv is not None:
        cv.to_csv(REPORT_DIR / "cv_by_month.csv", index=False)
    summary = {
        "counts": res["counts"],
        "params": res["params"],
        "trees": res["trees"],
        "ols_in_sample_r2_of_deviation": res["ols_r2"],
        "vecm": {k: res["vecm"][k] for k in ("k_ar_diff", "coint_rank", "train_hours")},
    }
    (REPORT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    mt = res["metric_table"]
    lines = ["# Model results", "",
             f"Train: 2025-10-01 .. 2026-08-31 ({res['counts']['train_rows']:,} segment-hours). "
             f"Test: 2026-09-01 .. 2026-11-30 ({res['counts']['test_rows']:,} segment-hours, "
             f"{res['counts']['test_days']} days, {res['counts']['links_in_test']} segments).",
             "", "Generated by `python -m src.ml.train`. Speeds in mph; skill = share of the dry normal's squared error removed.", ""]
    for subset, title in (("all", "All test hours"), ("any_precip", "Hours with precipitation"),
                          ("moderate_or_heavy_rain", "Moderate or heavy rain (0.1+ in/h)")):
        t = mt.loc[mt["subset"] == subset, ["label", "n", "mae", "rmse", "r2", "skill_vs_reference"]]
        lines += [f"## {title}", "", md_table(t.sort_values("rmse")), ""]
    comp = res["comparisons"]
    c = comp.loc[:, ["question", "subset", "days", "rmse_a", "rmse_b", "rmse_reduction_pct", "boot_ci95_reduction_mph",
                  "b_better_on_pct_of_days", "paired_t_p"]].copy()
    c["boot_ci95_reduction_mph"] = c["boot_ci95_reduction_mph"].map(lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]")
    c["paired_t_p"] = c["paired_t_p"].map(lambda v: f"{v:.2g}")
    lines += ["## Statistical comparisons (one value per test day)", "",
              "RMSE of the first model (a) vs the second (b); positive reduction = b is better.", "",
              md_table(c), ""]
    coef = res["coef_a"].reset_index().rename(columns={"index": "term"})
    coef["coef_pct"] = coef["coef"] * 100
    coef["p_value"] = coef["p_value"].map(lambda v: f"{v:.2g}")
    lines += ["## Model A coefficients (percent change in speed vs dry normal)", "",
              md_table(coef[["term", "coef_pct", "p_value"]], "{:.2f}"), ""]
    lines += ["## Most important features (boosted 6h, permutation on test)", "",
              md_table(res["importance"].head(15), "{:.3f}"), ""]
    v = res["vecm"]
    lines += [f"## VECM vs boosted, borough level, {VECM_HORIZON}h ahead", "",
              f"VECM lags (differences): {v['k_ar_diff']}, cointegration rank: {v['coint_rank']}. "
              "Error is in percentage points of the borough's mean deviation from normal.", "",
              md_table(v["summary"]), ""]
    top = ranking.head(15)[["rank", "link_name", "borough", "road_type", "rain_hours", "extra_sec_per_trip",
                            "extra_pct_of_trip", "speed_change_pct"]]
    lines += ["## Segments where rain costs the most time (top 15)", "", md_table(top, "{:.1f}"), ""]
    if cv is not None:
        pooled = cv.groupby(["model", "subset"]).apply(
            lambda g: np.sqrt(g["sse"].sum() / g["n"].sum()), include_groups=False
        ).unstack("subset")
        lines += ["## Leave-one-month-out CV (pooled RMSE, mph)", "", md_table(pooled.reset_index()), ""]
    (REPORT_DIR / "README.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-read MySQL instead of the parquet cache")
    ap.add_argument("--cv", action="store_true", help="also run leave-one-month-out cross-validation")
    ap.add_argument("--tune", action="store_true", help="pick boosted hyperparameters on the validation months")
    args = ap.parse_args()

    log("loading data")
    df, wfeat = prepare(refresh=args.refresh)
    log(f"{len(df):,} segment-hours after cleaning, {df['link_id'].nunique()} segments")
    res = main_backtest(df, wfeat, args.tune)

    log("ranking segments by rain cost (all data)")
    all_normals = apply_normals(df, fit_normals(df))
    ranking = rank_segments(all_normals)

    cv = month_cv(df, res["params"], res["trees"]) if args.cv else None
    write_reports(res, ranking, cv)
    log(f"done: {REPORT_DIR}")


if __name__ == "__main__":
    main()
