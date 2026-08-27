
import numpy as np
from sklearn.linear_model import LassoCV


class LassoSelector:
    """
    Lasso-based feature selection for ProLaBoost.

    Lasso is fitted on Prophet residuals using
    scaled predictor and interaction features.
    Features with non-zero coefficients are retained.
    """

    def __init__(
        self,
        cv=5,
        random_state=42,
        max_iter=10000
    ):
        self.cv = cv
        self.random_state = random_state
        self.max_iter = max_iter

        self.model_ = None
        self.mask_ = None
        self.coefficients_ = None
        self.selected_features_ = None
        self.alpha_ = None


    def fit(
        self,
        X_scaled,
        residuals,
        feature_names
    ):

        # Make sure CV does not exceed sample size
        effective_cv = min(
            self.cv,
            len(residuals)
        )

        if effective_cv < 2:
            raise ValueError(
                "Not enough observations to perform LassoCV."
            )

        # Fit Lasso using Prophet residuals as target
        self.model_ = LassoCV(
            cv=effective_cv,
            random_state=self.random_state,
            max_iter=self.max_iter
        )

        self.model_.fit(
            X_scaled,
            residuals
        )

        # Store selected alpha
        self.alpha_ = self.model_.alpha_

        # Store coefficients
        self.coefficients_ = (
            self.model_.coef_
        )

        # Select non-zero coefficients
        self.mask_ = (
            np.abs(
                self.coefficients_
            ) > 1e-12
        )

        # Safety fallback:
        # if Lasso removes everything,
        # retain the strongest feature
        if self.mask_.sum() == 0:

            strongest_idx = np.argmax(
                np.abs(
                    self.coefficients_
                )
            )

            self.mask_[
                strongest_idx
            ] = True

        # Store selected feature names
        self.selected_features_ = (
            np.asarray(
                feature_names
            )[self.mask_]
        )

        return self


    def transform(
        self,
        X_scaled
    ):

        if self.mask_ is None:
            raise RuntimeError(
                "LassoSelector must be fitted before transform()."
            )

        return X_scaled[
            :, self.mask_
        ]


    def fit_transform(
        self,
        X_scaled,
        residuals,
        feature_names
    ):

        self.fit(
            X_scaled,
            residuals,
            feature_names
        )

        return self.transform(
            X_scaled
        )
