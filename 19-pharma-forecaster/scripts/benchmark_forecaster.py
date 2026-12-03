"""Reproducible causal expanding-window backtest & conformal coverage benchmark for PharmaForecast."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pharma_forecast.models.arima_forecaster import ARIMAForecaster
from pharma_forecast.models.backtesting import expanding_window_backtest


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    n = 320
    t = np.arange(n)
    # Realistic seasonal Rx demand series (trend + weekly refill cycle + winter respiratory seasonality)
    vals = (
        1000.0
        + 0.4 * t
        + 95.0 * np.sin(2 * np.pi * t / 7.0)
        + 60.0 * np.cos(2 * np.pi * t / 90.0)
        + rng.normal(0.0, 22.0, size=n)
    )
    series = pd.Series(vals, index=pd.date_range("2025-01-01", periods=n, freq="D"))

    def fit_sarima(train: pd.Series, h: int) -> np.ndarray:
        m = ARIMAForecaster(seasonal_period=7)
        m.fit(train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7))
        return m.predict(steps=h).forecast.to_numpy()

    report = expanding_window_backtest(
        series,
        fit_sarima,
        initial_train_size=140,
        horizon=14,
        step_size=14,
        seasonal_period=7,
        alpha=0.10,
    )

    output = {
        "series": "320-day seasonal pharmaceutical Rx demand (causal expanding-window backtest)",
        "n_folds": report.n_folds,
        "horizon_days": report.horizon,
        "sarima_mae": report.mae,
        "sarima_rmse": report.rmse,
        "seasonal_naive_mae": report.seasonal_naive_mae,
        "mase": report.mase,
        "beats_seasonal_naive": report.mase < 1.0,
        "conformal_nominal_coverage": report.nominal_coverage,
        "conformal_empirical_coverage": report.empirical_conformal_coverage,
        "conformal_mean_interval_width": report.mean_interval_width,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
