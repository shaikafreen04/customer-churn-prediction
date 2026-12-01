import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config
from src.data import clean, load_data, split_xy
from src.features import add_features, build_preprocessor
from src.predict import predict


@pytest.fixture(scope="module")
def df():
    return load_data()


@pytest.fixture(scope="module")
def bundle(df):
    X, y = split_xy(df)
    model = Pipeline([("prep", build_preprocessor()),
                      ("model", LogisticRegression(max_iter=5000))]).fit(X, y)
    return {"model": model, "threshold": 0.5}


def test_dataset_shape(df):
    assert df.shape == (7043, 21)
    assert df[config.ID_COL].is_unique


def test_blank_total_charges_only_filled_for_new_customers():
    raw = pd.DataFrame({"tenure": [0, 5], "TotalCharges": [" ", " "]})
    result = clean(raw)["TotalCharges"]
    assert result.iloc[0] == 0
    assert np.isnan(result.iloc[1])


def test_target_is_binary(df):
    X, y = split_xy(df)
    assert set(y) == {0, 1}
    assert config.TARGET not in X.columns and config.ID_COL not in X.columns


def test_engineered_features_are_finite(df):
    X = add_features(split_xy(df)[0])
    assert np.isfinite(X[["NumServices", "AvgMonthlySpend"]].to_numpy()).all()
    assert X["NumServices"].between(0, 9).all()


def test_predict_returns_valid_probabilities(df, bundle):
    out = predict(df.head(20), bundle)
    assert len(out) == 20
    assert out.churn_probability.between(0, 1).all()
    assert set(out.churn_prediction) <= {"Yes", "No"}


def test_predict_handles_unseen_category(df, bundle):
    row = df.head(1).assign(PaymentMethod="Crypto")
    assert predict(row, bundle).churn_probability.between(0, 1).all()


def test_predict_rejects_missing_columns(df, bundle):
    with pytest.raises(ValueError, match="Contract"):
        predict(df.drop(columns="Contract"), bundle)
