-- hour_start_ny uses the same New York wall-clock hour as dot_traffic_hourly.
CREATE TABLE IF NOT EXISTS model_ab_evaluation (
    link_id VARCHAR(16) NOT NULL,
    link_name VARCHAR(255) NOT NULL,
    borough VARCHAR(32) NOT NULL,
    hour_start_ny DATETIME NOT NULL,
    observed_speed_mph DOUBLE NOT NULL,
    model_a_speed_mph DOUBLE NOT NULL,
    model_b_speed_mph DOUBLE NOT NULL,
    model_a_absolute_error_mph DOUBLE NOT NULL,
    model_b_absolute_error_mph DOUBLE NOT NULL,
    PRIMARY KEY (link_id, hour_start_ny)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
