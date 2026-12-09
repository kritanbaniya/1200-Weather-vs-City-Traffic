-- UTC identifies each target; New York wall-clock time is for display.
CREATE TABLE IF NOT EXISTS model_a_forecasts (
    generated_at_utc DATETIME(6) NOT NULL,
    link_id VARCHAR(16) NOT NULL,
    forecast_time_utc DATETIME NOT NULL,
    forecast_time_ny DATETIME NOT NULL,
    predicted_speed_mph DOUBLE NOT NULL,
    dry_weather_baseline_mph DOUBLE NOT NULL,
    PRIMARY KEY (generated_at_utc, link_id, forecast_time_utc)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Publish the newest complete batch. Roads skipped in that run have no row.
CREATE OR REPLACE VIEW vw_model_a_forecasts_current AS
SELECT f.link_id, l.link_name, l.borough, f.forecast_time_ny, f.generated_at_utc, f.forecast_time_utc,
       f.predicted_speed_mph, f.dry_weather_baseline_mph
FROM model_a_forecasts AS f
JOIN dot_links AS l ON l.link_id = f.link_id
WHERE f.generated_at_utc = (SELECT MAX(generated_at_utc) FROM model_a_forecasts);
