"""Tests for causal expanding-window backtesting, MASE, and split-conformal coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pharma_forecast.models.arima_forecaster import ARIMAForecaster
from pharma_forecast.models.backtesting import expanding_window_backtest


def test_expanding_window_backtest_mase_and_conformal_coverage() -> None:
    rng = np.random.default_rng(42)
    t = np.arange(260)
    vals = 100.0 + 0.15 * t + 12.0 * np.sin(2 * np.pi * t / 7.0) + rng.normal(0, 2.0, size=260)
    series = pd.Series(vals, index=pd.date_range("2025-01-01", periods=260, freq="D"))

    def fit_arima(train: pd.Series, h: int) -> np.ndarray:
        m = ARIMAForecaster(seasonal_period=7)
        m.fit(train, order=(1, 1, 1), seasonal_order=(1, 0, 0, 7))
        return m.predict(steps=h).forecast.to_numpy()

    report = expanding_window_backtest(
        series,
        fit_arima,
        initial_train_size=120,
        horizon=7,
        step_size=14,
        seasonal_period=7,
        alpha=0.10,
    )
    assert report.n_folds >= 8
    assert report.mase < 1.0  # Must beat causal seasonal naive!
    assert 0.70 <= report.empirical_conformal_coverage <= 1.0
