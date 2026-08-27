
from sklearn.preprocessing import PolynomialFeatures, MinMaxScaler


class FeatureEngineer:
    """
    Leakage-safe feature engineering for ProLaBoost.

    Creates:
    - Original predictor variables
    - Pairwise interaction terms
    - Scaled features for Lasso
    """

    def __init__(
        self,
        degree=2,
        interaction_only=True
    ):
        self.degree = degree
        self.interaction_only = interaction_only

        self.poly = PolynomialFeatures(
            degree=degree,
            interaction_only=interaction_only,
            include_bias=False
        )

        self.scaler = MinMaxScaler()

        self.feature_cols_ = None
        self.feature_names_ = None


    def fit(
        self,
        df,
        date_col="ds",
        target_col="y"
    ):

        # Predictor columns
        self.feature_cols_ = [
            col
            for col in df.columns
            if col not in [
                date_col,
                target_col
            ]
        ]

        if len(self.feature_cols_) == 0:
            raise ValueError(
                "ProLaBoost requires at least one predictor column."
            )

        X = df[
            self.feature_cols_
        ].copy()

        if X.isnull().any().any():
            raise ValueError(
                "Predictor columns contain missing values."
            )

        # Create original + interaction features
        X_poly = self.poly.fit_transform(X)

        # Fit scaler ONLY on training data
        self.scaler.fit(X_poly)

        # Save feature names
        self.feature_names_ = (
            self.poly.get_feature_names_out(
                self.feature_cols_
            )
        )

        return self


    def transform(self, df):

        if self.feature_cols_ is None:
            raise RuntimeError(
                "FeatureEngineer must be fitted before transform()."
            )

        # Check required predictors
        missing_cols = [
            col
            for col in self.feature_cols_
            if col not in df.columns
        ]

        if missing_cols:
            raise ValueError(
                f"Missing predictor columns: {missing_cols}"
            )

        X = df[
            self.feature_cols_
        ].copy()

        if X.isnull().any().any():
            raise ValueError(
                "Predictor columns contain missing values."
            )

        # Apply previously fitted transformation
        X_poly = self.poly.transform(X)

        # Apply previously fitted scaler
        X_scaled = self.scaler.transform(
            X_poly
        )

        return {
            "X_poly": X_poly,
            "X_scaled": X_scaled,
            "feature_names": self.feature_names_
        }


    def fit_transform(
        self,
        df,
        date_col="ds",
        target_col="y"
    ):

        self.fit(
            df,
            date_col=date_col,
            target_col=target_col
        )

        return self.transform(df)
