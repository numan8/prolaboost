
import numpy as np

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


def forecast_metrics(
    actual,
    prediction
):
    """
    Calculate standard forecasting metrics.
    """

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            prediction
        )
    )

    mae = mean_absolute_error(
        actual,
        prediction
    )

    r2 = r2_score(
        actual,
        prediction
    )

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2
    }


def rmse_improvement(
    baseline_rmse,
    hybrid_rmse
):
    """
    Percentage RMSE improvement over baseline.
    """

    if baseline_rmse == 0:
        return 0.0

    improvement = (
        (
            baseline_rmse
            -
            hybrid_rmse
        )
        /
        baseline_rmse
        *
        100
    )

    return improvement
