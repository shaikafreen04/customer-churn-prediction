"""Score customers with the trained model.

Run with:
    python -m src.predict --input data/sample_customers.csv --output predictions.csv
"""
import argparse

import joblib
import pandas as pd

from src import config
from src.data import clean


def load_model(path=config.MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Train one first: python -m src.train")
    return joblib.load(path)


def predict(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    missing = sorted(set(config.RAW_FEATURES) - set(df.columns))
    if missing:
        raise ValueError(f"Input is missing columns: {', '.join(missing)}")
    X = clean(df)[config.RAW_FEATURES]
    proba = bundle["model"].predict_proba(X)[:, 1]
    out = pd.DataFrame(index=df.index)
    if config.ID_COL in df.columns:
        out[config.ID_COL] = df[config.ID_COL]
    out["churn_probability"] = proba.round(4)
    out["churn_prediction"] = ["Yes" if p >= bundle["threshold"] else "No" for p in proba]
    return out


def main():
    parser = argparse.ArgumentParser(description="Predict customer churn.")
    parser.add_argument("--input", required=True, help="CSV of customers")
    parser.add_argument("--output", default="predictions.csv", help="Where to save results")
    args = parser.parse_args()
    result = predict(pd.read_csv(args.input), load_model())
    result.sort_values("churn_probability", ascending=False).to_csv(args.output, index=False)
    print(f"Scored {len(result)} customers -> {args.output}")


if __name__ == "__main__":
    main()
