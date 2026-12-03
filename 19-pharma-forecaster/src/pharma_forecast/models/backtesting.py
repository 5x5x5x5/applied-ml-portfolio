"""Expanding-window time-series backtesting, Seasonal Naive MASE, and Split-Conformal Intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestReport:
    n_folds: int
    horizon: int
    mae: float
    rmse: float
    seasonal_naive_mae: float
    mase: float
    nominal_coverage: float
    empirical_conformal_coverage: float
    mean_interval_width: float


def expanding_window_backtest(
    series: pd.Series,
    forecaster_fn: Callable[[pd.Series, int], np.ndarray],
    initial_train_size: int = 120,
    horizon: int = 14,
    step_size: int = 14,
    seasonal_period: int = 7,
    alpha: float = 0.10,
) -> BacktestReport:
    """Strict causal expanding-window backtest with split-conformal prediction intervals.

    Computes MASE (Hyndman & Koehler 2006) relative to a causal Seasonal Naive baseline
    and evaluates finite-sample conformal interval coverage on held-out rolling windows.
    """
    values = series.to_numpy(dtype=np.float64)
    n = len(values)
    if initial_train_size + 2 * horizon > n:
        raise ValueError("Series too short for expanding-window backtest + conformal calibration")

    fold_errors: list[np.ndarray] = []
    fold_naive_errors: list[np.ndarray] = []
    fold_preds: list[np.ndarray] = []
    fold_actuals: list[np.ndarray] = []

    cutoff = initial_train_size
    while cutoff + horizon <= n:
        train = series.iloc[:cutoff]
        actual = values[cutoff : cutoff + horizon]
        pred = np.asarray(forecaster_fn(train, horizon), dtype=np.float64)[:horizon]

        # Causal seasonal naive baseline: repeat last seasonal_period values
        season = values[cutoff - seasonal_period : cutoff]
        naive_pred = np.resize(season, horizon)

        fold_errors.append(np.abs(actual - pred))
        fold_naive_errors.append(np.abs(actual - naive_pred))
        fold_preds.append(pred)
        fold_actuals.append(actual)
        cutoff += step_size

    # Use first half of folds as conformal calibration residuals, second half as test
    n_folds = len(fold_errors)
    cal_split = max(1, n_folds // 2)
    cal_resids = np.concatenate(fold_errors[:cal_split])
    q_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / len(cal_resids)))
    q_hat = float(np.quantile(cal_resids, q_level))

    test_preds = np.concatenate(fold_preds[cal_split:])
    test_actuals = np.concatenate(fold_actuals[cal_split:])
    covered = (test_actuals >= test_preds - q_hat) & (test_actuals <= test_preds + q_hat)

    all_abs_err = np.concatenate(fold_errors)
    all_naive_err = np.concatenate(fold_naive_errors)
    mae = float(np.mean(all_abs_err))
    rmse = float(np.sqrt(np.mean(all_abs_err**2)))
    naive_mae = float(np.mean(all_naive_err))
    mase = mae / max(naive_mae, 1e-8)

    return BacktestReport(
        n_folds=n_folds,
        horizon=horizon,
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        seasonal_naive_mae=round(naive_mae, 4),
        mase=round(mase, 4),
        nominal_coverage=round(1.0 - alpha, 4),
        empirical_conformal_coverage=round(float(np.mean(covered)), 4),
        mean_interval_width=round(2.0 * q_hat, 4),
    )
