"""Feature engineering and preprocessing.

Everything here lives inside the scikit-learn pipeline, so training and
prediction apply exactly the same steps and nothing leaks from test data.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    # How many services the customer subscribes to (internet counts as one).
    X["NumServices"] = (X[config.SERVICE_COLS] == "Yes").sum(axis=1) + (
        X["InternetService"] != "No"
    ).astype(int)
    # Average historical bill; falls back to the current bill for new customers.
    X["AvgMonthlySpend"] = (X["TotalCharges"] / X["tenure"].where(X["tenure"] > 0)).fillna(
        X["MonthlyCharges"]
    )
    X["SeniorCitizen"] = X["SeniorCitizen"].astype(str)
    return X


def build_preprocessor() -> Pipeline:
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)
    columns = ColumnTransformer(
        [
            ("num", numeric, config.NUMERIC_COLS),
            ("cat", categorical, config.CATEGORICAL_COLS),
        ]
    )
    return Pipeline([("engineer", FunctionTransformer(add_features)), ("columns", columns)])
