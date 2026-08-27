
from sklearn.ensemble import GradientBoostingRegressor


class BoostingResidualModel:
    """
    Gradient Boosting residual learner for ProLaBoost.

    The model is trained on Lasso-selected features
    to predict Prophet residuals.
    """

    def __init__(
        self,
        n_estimators=50,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

        self.model_ = None


    def fit(
        self,
        X_selected,
        residuals
    ):

        self.model_ = GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            random_state=self.random_state
        )

        self.model_.fit(
            X_selected,
            residuals
        )

        return self


    def predict(
        self,
        X_selected
    ):

        if self.model_ is None:
            raise RuntimeError(
                "BoostingResidualModel must be fitted before predict()."
            )

        return self.model_.predict(
            X_selected
        )
