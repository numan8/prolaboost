
import pandas as pd
from prophet import Prophet


def fit_prophet(
    train_df,
    date_col="ds",
    target_col="y",
    interval_width=0.95,
    weekly_seasonality=True,
    yearly_seasonality=False,
    daily_seasonality=False
):
    """
    Fit the Prophet baseline model and calculate training residuals.

    Parameters
    ----------
    train_df : pandas.DataFrame
        Training dataset.

    date_col : str
        Name of the date/time column.

    target_col : str
        Name of the target variable.

    interval_width : float
        Prophet prediction interval width.

    Returns
    -------
    dict
        Prophet model, fitted values, and residuals.
    """

    # -----------------------------
    # Validate columns
    # -----------------------------

    if date_col not in train_df.columns:
        raise ValueError(
            f"Date column '{date_col}' not found."
        )

    if target_col not in train_df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found."
        )

    # -----------------------------
    # Prepare Prophet data
    # -----------------------------

    data = train_df[
        [date_col, target_col]
    ].copy()

    data = data.rename(
        columns={
            date_col: "ds",
            target_col: "y"
        }
    )

    data["ds"] = pd.to_datetime(
        data["ds"]
    )

    data = (
        data
        .sort_values("ds")
        .reset_index(drop=True)
    )

    if data["y"].isna().any():
        raise ValueError(
            "Target column contains missing values."
        )

    # -----------------------------
    # Build Prophet
    # -----------------------------

    model = Prophet(
        interval_width=interval_width,
        weekly_seasonality=weekly_seasonality,
        yearly_seasonality=yearly_seasonality,
        daily_seasonality=daily_seasonality,
        seasonality_mode="additive"
    )

    # -----------------------------
    # Fit Prophet
    # -----------------------------

    model.fit(
        data[["ds", "y"]]
    )

    # -----------------------------
    # Training fitted values
    # -----------------------------

    train_forecast = model.predict(
        data[["ds"]]
    )

    # -----------------------------
    # Prophet residuals
    # -----------------------------

    train_residuals = (
        data["y"].to_numpy()
        -
        train_forecast["yhat"].to_numpy()
    )

    return {
        "model": model,
        "train_forecast": train_forecast,
        "train_residuals": train_residuals
    }


def predict_prophet(
    model,
    future_df,
    date_col="ds"
):
    """
    Generate Prophet forecasts for future dates.
    """

    if date_col not in future_df.columns:
        raise ValueError(
            f"Date column '{date_col}' not found."
        )

    future = future_df[
        [date_col]
    ].copy()

    future = future.rename(
        columns={
            date_col: "ds"
        }
    )

    future["ds"] = pd.to_datetime(
        future["ds"]
    )

    forecast = model.predict(
        future[["ds"]]
    )

    return forecast
