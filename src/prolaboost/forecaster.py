
import pandas as pd
import matplotlib.pyplot as plt

from .prophet_model import (
    fit_prophet,
    predict_prophet
)

from .features import FeatureEngineer
from .selectors import LassoSelector
from .residual_models import BoostingResidualModel

from .metrics import (
    forecast_metrics,
    rmse_improvement
)


class HybridForecaster:
    """
    ProLaBoost

    Hybrid forecasting framework combining:

    1. Prophet baseline forecasting
    2. Polynomial interaction feature engineering
    3. Lasso feature selection
    4. Gradient Boosting residual learning

    Final forecast:

        ProLaBoost =
        Prophet forecast
        +
        predicted Prophet residual
    """

    def __init__(
        self,
        n_estimators=50,
        learning_rate=0.1,
        max_depth=3,
        lasso_cv=5,
        random_state=42,
        interval_width=0.95,
        weekly_seasonality=True,
        yearly_seasonality=False,
        daily_seasonality=False
    ):

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

        self.lasso_cv = lasso_cv
        self.random_state = random_state

        self.interval_width = interval_width

        self.weekly_seasonality = weekly_seasonality
        self.yearly_seasonality = yearly_seasonality
        self.daily_seasonality = daily_seasonality

        self.prophet_model_ = None
        self.feature_engineer_ = None
        self.selector_ = None
        self.residual_model_ = None

        self.selected_features_ = None

        self.date_col_ = None
        self.target_col_ = None

        self.training_data_ = None
        self.training_fitted_ = None


    # ========================================================
    # FIT
    # ========================================================

    def fit(
        self,
        df,
        date_col="ds",
        target_col="y"
    ):

        # --------------------------------
        # Validate data
        # --------------------------------

        if date_col not in df.columns:
            raise ValueError(
                f"Date column '{date_col}' not found."
            )

        if target_col not in df.columns:
            raise ValueError(
                f"Target column '{target_col}' not found."
            )

        data = df.copy()

        data[date_col] = pd.to_datetime(
            data[date_col]
        )

        data = (
            data
            .sort_values(date_col)
            .reset_index(drop=True)
        )

        self.date_col_ = date_col
        self.target_col_ = target_col

        self.training_data_ = data.copy()


        # --------------------------------
        # Stage 1: Prophet
        # --------------------------------

        prophet_output = fit_prophet(
            train_df=data,
            date_col=date_col,
            target_col=target_col,
            interval_width=self.interval_width,
            weekly_seasonality=self.weekly_seasonality,
            yearly_seasonality=self.yearly_seasonality,
            daily_seasonality=self.daily_seasonality
        )

        self.prophet_model_ = (
            prophet_output["model"]
        )

        train_prophet = (
            prophet_output[
                "train_forecast"
            ]
        )

        residuals = (
            prophet_output[
                "train_residuals"
            ]
        )


        # --------------------------------
        # Stage 2: Feature Engineering
        # --------------------------------

        self.feature_engineer_ = (
            FeatureEngineer()
        )

        feature_output = (
            self.feature_engineer_
            .fit_transform(
                data,
                date_col=date_col,
                target_col=target_col
            )
        )

        X_scaled = (
            feature_output[
                "X_scaled"
            ]
        )

        feature_names = (
            feature_output[
                "feature_names"
            ]
        )


        # --------------------------------
        # Stage 3: Lasso Selection
        # --------------------------------

        self.selector_ = (
            LassoSelector(
                cv=self.lasso_cv,
                random_state=self.random_state
            )
        )

        X_selected = (
            self.selector_
            .fit_transform(
                X_scaled,
                residuals,
                feature_names
            )
        )

        self.selected_features_ = (
            self.selector_
            .selected_features_
        )


        # --------------------------------
        # Stage 4: Gradient Boosting
        # --------------------------------

        self.residual_model_ = (
            BoostingResidualModel(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                random_state=self.random_state
            )
        )

        self.residual_model_.fit(
            X_selected,
            residuals
        )


        # --------------------------------
        # Training fitted values
        # --------------------------------

        residual_fit = (
            self.residual_model_
            .predict(
                X_selected
            )
        )

        laboost_fit = (
            train_prophet[
                "yhat"
            ].to_numpy()
            +
            residual_fit
        )

        self.training_fitted_ = pd.DataFrame({

            "ds":
                train_prophet[
                    "ds"
                ].to_numpy(),

            "prophet":
                train_prophet[
                    "yhat"
                ].to_numpy(),

            "residual_correction":
                residual_fit,

            "yhat":
                laboost_fit
        })

        return self


    # ========================================================
    # PREDICT
    # ========================================================

    def predict(
        self,
        future_df
    ):

        if self.prophet_model_ is None:

            raise RuntimeError(
                "Model must be fitted before predict()."
            )

        future = future_df.copy()

        future[self.date_col_] = (
            pd.to_datetime(
                future[
                    self.date_col_
                ]
            )
        )


        # --------------------------------
        # Prophet forecast
        # --------------------------------

        prophet_forecast = predict_prophet(
            model=self.prophet_model_,
            future_df=future,
            date_col=self.date_col_
        )


        # --------------------------------
        # Transform predictors
        # --------------------------------

        feature_output = (
            self.feature_engineer_
            .transform(
                future
            )
        )

        X_scaled = (
            feature_output[
                "X_scaled"
            ]
        )


        # --------------------------------
        # Apply Lasso-selected features
        # --------------------------------

        X_selected = (
            self.selector_
            .transform(
                X_scaled
            )
        )


        # --------------------------------
        # Predict Prophet residual
        # --------------------------------

        residual_prediction = (
            self.residual_model_
            .predict(
                X_selected
            )
        )


        # --------------------------------
        # Final ProLaBoost Forecast
        # --------------------------------

        final_prediction = (

            prophet_forecast[
                "yhat"
            ].to_numpy()

            +

            residual_prediction
        )


        result = pd.DataFrame({

            "ds":
                prophet_forecast[
                    "ds"
                ].to_numpy(),

            "prophet":
                prophet_forecast[
                    "yhat"
                ].to_numpy(),

            "residual_correction":
                residual_prediction,

            "yhat":
                final_prediction,

            "yhat_lower":
                prophet_forecast[
                    "yhat_lower"
                ].to_numpy()
                +
                residual_prediction,

            "yhat_upper":
                prophet_forecast[
                    "yhat_upper"
                ].to_numpy()
                +
                residual_prediction
        })

        return result


    # ========================================================
    # FIT + PREDICT
    # ========================================================

    def fit_predict(
        self,
        train_df,
        future_df,
        date_col="ds",
        target_col="y"
    ):

        self.fit(
            train_df,
            date_col=date_col,
            target_col=target_col
        )

        return self.predict(
            future_df
        )


    # ========================================================
    # EVALUATE
    # ========================================================

    def evaluate(
        self,
        actual_df,
        forecast
    ):

        actual = (
            actual_df[
                self.target_col_
            ].to_numpy()
        )

        prophet_results = (
            forecast_metrics(
                actual,
                forecast[
                    "prophet"
                ].to_numpy()
            )
        )

        laboost_results = (
            forecast_metrics(
                actual,
                forecast[
                    "yhat"
                ].to_numpy()
            )
        )

        improvement = rmse_improvement(
            prophet_results["rmse"],
            laboost_results["rmse"]
        )

        results = pd.DataFrame({

            "Model": [
                "Prophet",
                "ProLaBoost"
            ],

            "RMSE": [
                prophet_results["rmse"],
                laboost_results["rmse"]
            ],

            "MAE": [
                prophet_results["mae"],
                laboost_results["mae"]
            ],

            "R2": [
                prophet_results["r2"],
                laboost_results["r2"]
            ]
        })

        print(
            "RMSE Improvement over Prophet:",
            round(improvement, 2),
            "%"
        )

        return results


    # ========================================================
    # SELECTED FEATURES
    # ========================================================

    def feature_summary(self):

        if self.selector_ is None:

            raise RuntimeError(
                "Model must be fitted first."
            )

        return pd.DataFrame({
            "Selected Feature":
                self.selected_features_
        })


    # ========================================================
    # PLOT
    # ========================================================

    def plot(
        self,
        forecast,
        actual_df=None,
        show_history=True,
        show_prophet=True,
        figsize=(14, 6),
        title="ProLaBoost Forecast"
    ):

        fig, ax = plt.subplots(
            figsize=figsize
        )


        # --------------------------------
        # Historical observations
        # --------------------------------

        if (
            show_history
            and
            self.training_data_
            is not None
        ):

            ax.scatter(
                self.training_data_[
                    self.date_col_
                ],
                self.training_data_[
                    self.target_col_
                ],
                s=12,
                alpha=0.6,
                label="Historical Actual"
            )

            ax.plot(
                self.training_fitted_[
                    "ds"
                ],
                self.training_fitted_[
                    "yhat"
                ],
                linewidth=1.3,
                label="ProLaBoost Fitted"
            )


        # --------------------------------
        # Actual future observations
        # --------------------------------

        if actual_df is not None:

            ax.scatter(
                pd.to_datetime(
                    actual_df[
                        self.date_col_
                    ]
                ),
                actual_df[
                    self.target_col_
                ],
                s=24,
                label="Actual",
                zorder=5
            )


        # --------------------------------
        # Prophet baseline
        # --------------------------------

        if show_prophet:

            ax.plot(
                forecast[
                    "ds"
                ],
                forecast[
                    "prophet"
                ],
                linestyle="--",
                linewidth=1.5,
                label="Prophet"
            )


        # --------------------------------
        # ProLaBoost forecast
        # --------------------------------

        ax.plot(
            forecast[
                "ds"
            ],
            forecast[
                "yhat"
            ],
            linewidth=2.2,
            label="ProLaBoost"
        )


        # --------------------------------
        # Prediction interval
        # --------------------------------

        ax.fill_between(
            forecast[
                "ds"
            ],
            forecast[
                "yhat_lower"
            ],
            forecast[
                "yhat_upper"
            ],
            alpha=0.20,
            label="Approximate 95% Interval"
        )


        ax.set_title(
            title
        )

        ax.set_xlabel(
            "Date"
        )

        ax.set_ylabel(
            self.target_col_
        )

        ax.legend()

        ax.grid(
            alpha=0.25
        )

        plt.tight_layout()

        return fig, ax
