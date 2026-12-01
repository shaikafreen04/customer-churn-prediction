"""Data loading and cleaning."""
import pandas as pd

from src import config


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix data types. Safe to call on training data and on new data.

    ``TotalCharges`` is read as text because it is blank for customers with
    ``tenure == 0`` (they have not been billed yet), so those become 0.
    Any other unparseable value is left missing and imputed by the model.
    """
    df = df.copy()
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = total.mask(total.isna() & (df["tenure"] == 0), 0.0)
    return df


def load_data(path=config.DATA_PATH) -> pd.DataFrame:
    return clean(pd.read_csv(path))


def split_xy(df: pd.DataFrame):
    """Return the feature table and a 0/1 target (1 = churned)."""
    y = df[config.TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Churn column must contain only 'Yes' or 'No'.")
    return df[config.RAW_FEATURES], y.astype(int)
