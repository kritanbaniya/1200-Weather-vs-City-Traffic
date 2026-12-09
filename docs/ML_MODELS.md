# Models: predicting segment speed from weather and recent traffic

This is the modeling step (Step 4) from the midpoint deck. The code is in `src/ml/`,
and the latest results are in [`reports/ml/README.md`](../reports/ml/README.md).

## Run it

You need the full-year tables loaded first (`python -m src.bulk_load`, see
[MYSQL_SETUP.md](MYSQL_SETUP.md)).

```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m src.ml.train --tune --cv      # about 10-15 minutes on a laptop
python -m src.ml.predict --at "2026-11-25 17:00" --horizon 6
python -m pytest -q
```

- The first run reads MySQL once and caches the tables in `data/cache/`. Add
  `--refresh` after a new `bulk_load`.
- `reports/ml/` holds small results that are committed: metrics, comparisons,
  coefficients, the road ranking and the VECM results.
- `outputs/ml/` holds large files that are not committed:
  - `test_predictions.csv` has every test segment-hour with each model's
    prediction. Tableau can use it to show predicted vs. actual.
  - `models/*.joblib` are the fitted models.

## What is predicted

The target is the **average speed (mph) of one DOT segment in one hour**, for the
112 segments with valid data. Before modeling, the deck's cleaning rules are
applied:

- Keep hours with at least 6 of 12 readings.
- Drop 88 hours averaging over 90 mph (sensor errors).
- Weather comes from the segment's borough point.
- Precipitation is aligned to the hour it fell in.

## How "like with like" is built in

Every segment-hour gets a **dry normal**: the median speed of that segment at
that hour on dry days of the same day type (weekday vs. weekend/holiday).

- "Dry" means no precipitation in the hour or the 3 hours before, and no snow in
  the past 24 hours.
- Normals are learned from the **training months only**.
- When a group has too few dry hours (for example, a segment that started
  reporting recently), the normal falls back to broader groups: segment × hour,
  then borough × road type, then citywide.

`dev_wk = speed / dry normal − 1` is the percent deviation that the weather is
supposed to explain.

## The models

| Name in results | What it is | Library |
|---|---|---|
| Dry normal | The baseline: predict each segment's dry normal | pandas |
| **Model A** | Weather regression on `dev_wk` (details below) | statsmodels OLS |
| **Model B** | Model A plus yesterday's traffic: same hour yesterday, yesterday's 24h mean, same hour last week | statsmodels OLS |
| Boosted, h hours ahead | Gradient boosting with everything known `h` hours before the target hour, plus the weather at the target hour. Trained for h = 1, 6, 24 | scikit-learn HistGradientBoosting |
| Boosted, no weather | Same model with the weather features removed, to measure what weather adds | scikit-learn |
| Persistence | Predict the speed seen h hours earlier | — |
| VECM | Vector Error Correction Model of the 5 borough-level deviation series, with borough rain and snow as exogenous inputs | statsmodels VECM |

Model A's terms:
- Rain intensity buckets at the deck's thresholds: trace < 0.02, light 0.02–0.1,
  moderate 0.1–0.3 and heavy 0.3+ inches/hour.
- Wet roads after rain, snow now, snow over the past 24h, freezing, heat over 90 °F, and wind.
- The deck's hypotheses as interaction terms: rain × rush hour, rain × road type,
  and wind × bridge.
- Standard errors are clustered by day.

Road type (bridge, tunnel, parkway, expressway) is parsed from the DOT link name in
`src/ml/data.py`. None of the arterial segments (12th Ave, West St) have valid
data, so that category drops out.

## How it is evaluated

- **Main backtest.** Train on Oct 2025 – Aug 2026 and test on Sep – Nov 2026,
  the last three months, which no model sees during training. The boosted models
  pick their number of trees on Jul – Aug, then refit on the whole training window.
- **Leave-one-month-out CV (`--cv`).** Each month in turn is held out. This
  covers the snow months (Dec – Mar), which the main test window does not include.
- **A/B tests.** Hours on the same day share weather and incidents, so
  comparisons use one value per test day (that day's mean squared error):
  - a paired t-test and a Wilcoxon test on those daily values;
  - a 95% bootstrap interval for the RMSE reduction that resamples whole days.
- Results are reported separately for hours with precipitation and for moderate
  or heavy rain. Bad weather is uncommon (about 14% of hours), so it barely moves
  the overall numbers.

## Assumptions to state when presenting

- **The weather forecast is assumed perfect in the backtest.** The boosted
  models and the VECM use the archived observed weather at the target hour. A
  real 6-hour forecast has errors, so live accuracy will be somewhat lower.
  Muhaymen's Open-Meteo forecast puller would provide the live input.
- **The VECM runs at borough level, not per segment.** A VECM needs a few
  jointly evolving series with no gaps; 112 segments with outages are not that.
  Weather goes in as exogenous input because traffic doesn't drive the weather.
  The deck's "visibility distance" isn't in the data (Open-Meteo's archive
  doesn't provide it per hour), so it isn't used.
- **The road ranking uses all 14 months**, because it is descriptive, not a
  forecast.
  - Extra seconds per trip are computed from speed and each segment's typical
    length. DOT's hourly travel-time field disagrees with its speed field in
    jammed hours.
  - A segment can have a small *average* change in speed but a large time cost,
    because a few severe rain jams dominate travel time.

## Findings (run of 2026-12-06; full tables in reports/ml/README.md)

Test window Sep – Nov 2026: 162,680 segment-hours, 90 days. Speeds are in mph.
"Skill" is the share of the dry normal's squared error that a model removes.

**Accuracy**

| Model | RMSE, all hours | RMSE, moderate/heavy rain |
|---|---|---|
| Dry normal (baseline) | 10.11 | 10.51 |
| Model A: weather regression | 9.97 | 9.77 |
| Model B: + yesterday's traffic | 8.03 | 8.23 |
| Boosted, 24h ahead | 6.97 | 6.06 |
| **Boosted, 6h ahead** (the deck's 6-hour forecast) | **6.62** | **5.74** |
| Boosted, 1h ahead | 5.13 | 4.36 |

**Deck questions**

1. **Does rain slow traffic?** Yes, and more as it gets heavier. Model A
   estimates, against the same segment's dry normal:
   - trace −2.6%, light −5.0%, moderate −8.4%, heavy −12.7%;
   - all four have p < 0.001 with day-clustered errors.

   This matches the midpoint EDA.
2. **Does weather alone predict speed well?** No. Model A only cuts the dry
   normal's error by 1.3% overall and 7% in moderate/heavy rain (both
   significant). Most of the hour-to-hour variation is incidents and congestion,
   not weather.
3. **The A/B test: does yesterday's traffic help?** Yes, a lot. Model B
   reduces Model A's RMSE by 19.5%.
   - 95% bootstrap interval: 1.80–2.09 mph.
   - Model B is better on every one of the 90 test days (paired t-test p ≈ 5e-39).
4. **Does weather still help once recent traffic is known?** Only in bad weather.
   - Over all hours, adding weather to the boosted model changes nothing
     measurable (6.62 vs 6.62 mph at 6h ahead).
   - In moderate/heavy rain, it cuts the 6h forecast error by 7.0% (bootstrap
     interval 0.13–0.74 mph, but only 15 such days, p = 0.09).
   - Across the leave-one-month-out CV it cuts error by 11.7% in moderate/heavy
     rain and 9.8% in snow hours.
5. **Rain hurts more at rush hour.** True for heavy rain: an extra −19.6% at rush
   hour (p < 0.001). The lighter buckets show no significant rush-hour effect.
6. **Bridges are more weather-sensitive.** Not supported.
   - Bridges in rain show no difference from expressways (+0.9%, p = 0.31).
   - Wind doesn't slow bridges either; the wind × bridge term is slightly positive.
   - Tunnels are the least affected (+4.0% vs expressways), which makes sense
     because they're covered.
7. **VECM.**
   - The Johansen test gives full rank (5). Deviations from normal are
     stationary, so the VECM reduces to a stationary VAR.
   - At borough level, 6h ahead, it beats the normal only slightly (26.4 vs 28.8
     percentage points RMSE).
   - The boosted model averaged up to borough level does far better (12.6).
   - Recommendation: report the VECM as the time-series comparison and use the
     boosted model as the forecaster.

**Ranked roads.** `reports/ml/road_weather_ranking.csv` lists the segments
where rain costs the most time per trip. The top of the list:
- Laurelton Pkwy N and Belt Pkwy E in Queens (about 6–7 extra minutes per trip
  in rain);
- Hutchinson River Pkwy N in the Bronx;
- several RFK/Triborough Bridge ramps.
