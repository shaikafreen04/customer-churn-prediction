"""Explanations and business summaries used by the web app."""
import pandas as pd
import xgboost as xgb

from src import config
from src.predict import predict

HIGH_RISK = 0.60

LABELS = {
    "tenure": "Time with company", "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges", "NumServices": "Number of services",
    "AvgMonthlySpend": "Average monthly spend", "gender": "Gender",
    "SeniorCitizen": "Senior citizen", "Partner": "Partner", "Dependents": "Dependents",
    "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "InternetService": "Internet service", "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "Contract": "Contract",
    "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
}


def risk_level(probability: float, threshold: float) -> str:
    if probability >= max(HIGH_RISK, threshold):
        return "High"
    return "Medium" if probability >= threshold else "Low"


def score(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Input rows plus churn probability and risk level, highest risk first."""
    result = predict(df, bundle)
    out = df.copy()
    out["churn_probability"] = result["churn_probability"]
    out["risk_level"] = [risk_level(p, bundle["threshold"]) for p in out["churn_probability"]]
    return out.sort_values("churn_probability", ascending=False)


def _source_column(encoded: str) -> str:
    """Map an encoded name such as 'cat__Contract_Two year' to 'Contract'."""
    name = encoded.split("__", 1)[1]
    return name if name in LABELS else name.rsplit("_", 1)[0]


def explain(row: pd.DataFrame, bundle: dict):
    """How much each input pushed one customer's score up (+) or down (-).

    Uses XGBoost's per-prediction contributions (log-odds). Returns None if the
    saved model is not XGBoost.
    """
    prep, model = bundle["model"].named_steps["prep"], bundle["model"].named_steps["model"]
    if not hasattr(model, "get_booster"):
        return None
    encoded = prep.transform(row[config.RAW_FEATURES])
    names = prep.named_steps["columns"].get_feature_names_out()
    values = model.get_booster().predict(xgb.DMatrix(encoded), pred_contribs=True)[0][:-1]
    effects = pd.Series(values, index=[_source_column(n) for n in names])
    effects = effects.groupby(level=0).sum()
    out = pd.DataFrame({"column": effects.index, "effect": effects.values})
    out["factor"] = out["column"].map(LABELS)
    return out.sort_values("effect", key=abs, ascending=False).reset_index(drop=True)


def what_if(row: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Re-score one customer after single changes; keep changes that lower risk.

    Prices are held constant, and the result is the model's estimate, not proof
    that the change would keep the customer.
    """
    current = row.iloc[0]
    options = []
    if current["Contract"] == "Month-to-month":
        options += [("Move to a one-year contract", {"Contract": "One year"}),
                    ("Move to a two-year contract", {"Contract": "Two year"})]
    elif current["Contract"] == "One year":
        options.append(("Move to a two-year contract", {"Contract": "Two year"}))
    if current["InternetService"] != "No":
        if current["TechSupport"] == "No":
            options.append(("Add tech support", {"TechSupport": "Yes"}))
        if current["OnlineSecurity"] == "No":
            options.append(("Add online security", {"OnlineSecurity": "Yes"}))
    if current["PaymentMethod"] in ("Electronic check", "Mailed check"):
        options.append(("Switch to automatic bank transfer",
                        {"PaymentMethod": "Bank transfer (automatic)"}))
    base = float(predict(row, bundle)["churn_probability"].iloc[0])
    rows = []
    for action, change in options:
        new = float(predict(row.assign(**change), bundle)["churn_probability"].iloc[0])
        if base - new >= 0.005:
            rows.append({"action": action, "new_probability": new, "reduction": base - new})
    columns = ["action", "new_probability", "reduction"]
    return pd.DataFrame(rows, columns=columns).sort_values("reduction", ascending=False)
