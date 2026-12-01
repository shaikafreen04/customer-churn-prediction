"""Customer retention dashboard. Run with:  streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from src import config
from src.data import load_data
from src.insights import LABELS, explain, risk_level, score, what_if
from src.predict import load_model

BLUE, RED, GREEN = "#2a78d6", "#d64545", "#1f8a5b"
RISK_COLORS = {"High": RED, "Medium": "#b7791f", "Low": GREEN}

st.set_page_config(page_title="Retention Desk", page_icon="📉", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1250px;}
[data-testid="stMetric"] {background:#fff; border:1px solid #e3e8ef; border-radius:12px;
  padding:16px 18px;}
.risk-card {background:#fff; border:1px solid #e3e8ef; border-radius:14px; padding:22px 24px;}
.risk-number {font-size:3.2rem; font-weight:700; line-height:1.1;}
.risk-badge {display:inline-block; padding:4px 14px; border-radius:999px; color:#fff;
  font-weight:600; font-size:.9rem;}
.risk-track {position:relative; height:12px; background:#e9edf3; border-radius:8px;
  margin:18px 0 6px;}
.risk-fill {height:12px; border-radius:8px;}
.risk-mark {position:absolute; top:-4px; width:2px; height:20px; background:#17202e;}
.muted {color:#5d6b82; font-size:.85rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_customers():
    return load_data()


@st.cache_data
def get_scored():
    return score(get_customers(), get_model())


try:
    bundle = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()
threshold = bundle["threshold"]


def rate_chart(df, column):
    data = (df.assign(churned=(df["Churn"] == "Yes").astype(float))
            .groupby(column, as_index=False)["churned"].mean())
    base = alt.Chart(data).encode(
        y=alt.Y(f"{column}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("churned:Q", title="Churn rate", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, max(data["churned"].max() * 1.2, 0.1)])),
        tooltip=[alt.Tooltip(f"{column}:N", title=LABELS[column]),
                 alt.Tooltip("churned:Q", title="Churn rate", format=".1%")])
    labels = base.mark_text(align="left", dx=5).encode(text=alt.Text("churned:Q", format=".1%"))
    return (base.mark_bar(color=BLUE, cornerRadiusEnd=4) + labels).properties(height=190)


# ---------------------------------------------------------------- Overview
def overview():
    st.title("Retention overview")
    df, scored = get_customers(), get_scored()
    active = scored[scored["Churn"] == "No"]
    at_risk = active[active["risk_level"] != "Low"]
    a, b, c, d = st.columns(4)
    a.metric("Total customers", f"{len(df):,}")
    b.metric("Historical churn rate", f"{(df['Churn'] == 'Yes').mean():.1%}")
    c.metric("Active customers at risk", f"{len(at_risk):,}",
             help="Medium or high risk, among customers who have not left.")
    expected = (active["churn_probability"] * active["MonthlyCharges"]).sum()
    d.metric("Est. monthly revenue at risk", f"${expected:,.0f}",
             help="Sum of monthly charges × churn probability for active customers.")

    left, right = st.columns(2)
    for i, column in enumerate(["Contract", "InternetService", "PaymentMethod", "TechSupport"]):
        with (left if i % 2 == 0 else right).container(border=True):
            st.subheader(f"Churn by {LABELS[column].lower()}")
            st.altair_chart(rate_chart(df, column), width="stretch")


# ---------------------------------------------------------------- Risk check
YES_NO = ["No", "Yes"]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]
DEFAULTS = {
    "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", **{c: "No" for c in ADDONS},
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 70.0, "TotalCharges": 840.0,
}
NEW = "New customer"


def load_customer():
    chosen = st.session_state["customer_id"]
    values = dict(DEFAULTS)
    if chosen != NEW:
        df = get_customers()
        record = df[df[config.ID_COL] == chosen].iloc[0]
        values = {c: record[c] for c in config.RAW_FEATURES}
        values["SeniorCitizen"] = "Yes" if record["SeniorCitizen"] == 1 else "No"
        values["tenure"] = int(values["tenure"])
        values["MonthlyCharges"] = float(values["MonthlyCharges"])
        values["TotalCharges"] = float(values["TotalCharges"])
        # Dependent fields are rebuilt below, so store their plain Yes/No choice.
        for column in ADDONS + ["MultipleLines"]:
            if values[column] not in YES_NO:
                values[column] = "No"
    st.session_state.update(values)


def update_total():
    st.session_state["TotalCharges"] = float(
        st.session_state["tenure"] * st.session_state["MonthlyCharges"])


def choice(column, options):
    return st.selectbox(LABELS[column], options, key=column)


def customer_form():
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)
    row = {}
    with st.container(border=True):
        st.subheader("Account")
        a, b = st.columns(2)
        with a:
            row["tenure"] = st.slider("Months with company", 0, 72, key="tenure",
                                      on_change=update_total)
            row["Contract"] = choice("Contract", ["Month-to-month", "One year", "Two year"])
            row["PaymentMethod"] = choice("PaymentMethod", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)",
                "Credit card (automatic)"])
        with b:
            row["MonthlyCharges"] = st.number_input(
                "Monthly charges ($)", 0.0, 200.0, step=1.0, key="MonthlyCharges",
                on_change=update_total)
            row["TotalCharges"] = st.number_input(
                "Total charges ($)", 0.0, 15000.0, step=10.0, key="TotalCharges")
            row["PaperlessBilling"] = choice("PaperlessBilling", YES_NO)
    with st.container(border=True):
        st.subheader("Services")
        a, b = st.columns(2)
        with a:
            row["PhoneService"] = choice("PhoneService", YES_NO)
            if row["PhoneService"] == "Yes":
                row["MultipleLines"] = choice("MultipleLines", YES_NO)
            else:
                row["MultipleLines"] = "No phone service"
        with b:
            row["InternetService"] = choice("InternetService", ["Fiber optic", "DSL", "No"])
        for i, column in enumerate(ADDONS):
            if row["InternetService"] == "No":
                row[column] = "No internet service"
            else:
                with (a if i % 2 == 0 else b):
                    row[column] = choice(column, YES_NO)
    with st.expander("Customer profile"):
        a, b = st.columns(2)
        with a:
            row["gender"] = choice("gender", ["Female", "Male"])
            row["SeniorCitizen"] = int(choice("SeniorCitizen", YES_NO) == "Yes")
        with b:
            row["Partner"] = choice("Partner", YES_NO)
            row["Dependents"] = choice("Dependents", YES_NO)
    return pd.DataFrame([row])


def risk_check():
    st.title("Customer risk check")
    ids = [NEW] + sorted(get_customers()[config.ID_COL])
    st.selectbox("Find a customer by ID, or enter a new one", ids, key="customer_id",
                 on_change=load_customer)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        row = customer_form()
    with right:
        probability = float(score(row, bundle)["churn_probability"].iloc[0])
        level = risk_level(probability, threshold)
        color = RISK_COLORS[level]
        st.markdown(f"""
<div class="risk-card">
  <div class="muted">Estimated churn probability</div>
  <div class="risk-number" style="color:{color}">{probability:.1%}</div>
  <span class="risk-badge" style="background:{color}">{level} risk</span>
  <div class="risk-track">
    <div class="risk-fill" style="width:{probability:.1%};background:{color}"></div>
    <div class="risk-mark" style="left:{threshold:.1%}"></div>
  </div>
  <div class="muted">The marker shows the at-risk threshold ({threshold:.0%}).</div>
</div>""", unsafe_allow_html=True)

        effects = explain(row, bundle)
        if effects is not None:
            st.subheader("Why this score?")
            top = effects.head(6).assign(direction=lambda d: d["effect"].map(
                lambda v: "Raises risk" if v > 0 else "Lowers risk"))
            chart = alt.Chart(top).mark_bar(cornerRadius=3).encode(
                y=alt.Y("factor:N", sort=top["factor"].tolist(), title=None,
                        axis=alt.Axis(labelLimit=200, labelOverlap=False)),
                x=alt.X("effect:Q", title="Effect on risk score"),
                color=alt.Color("direction:N", title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                range=[RED, BLUE])),
                tooltip=["factor", "direction", alt.Tooltip("effect:Q", format="+.2f")])
            st.altair_chart(chart.properties(height=270), width="stretch")

        st.subheader("Possible retention actions")
        actions = what_if(row, bundle)
        if actions.empty:
            st.info("None of the tested changes lowers this customer's estimated risk.")
        for item in actions.head(4).itertuples():
            with st.container(border=True):
                st.markdown(f"**{item.action}**  \nEstimated risk: {probability:.1%} → "
                            f"**{item.new_probability:.1%}**")
        st.caption("Model estimates with prices unchanged. Test an offer before relying on it.")


# ---------------------------------------------------------------- Priority list
def priority_list():
    st.title("Priority list")
    source = st.radio("Customers", ["Active customers in sample data", "Upload a CSV"],
                      horizontal=True)
    if source == "Upload a CSV":
        upload = st.file_uploader("Same columns as the training data (Churn not needed)",
                                  type="csv")
        if upload is None:
            return
        try:
            data = score(pd.read_csv(upload), bundle)
        except (ValueError, KeyError, TypeError) as error:
            st.error(f"Could not read this file: {error}")
            return
    else:
        data = get_scored()
        data = data[data["Churn"] == "No"]
        st.caption("Most of these records were used to train the model, "
                   "so treat this list as a demonstration.")

    a, b = st.columns(2)
    levels = a.multiselect("Risk level", list(RISK_COLORS), default=["High", "Medium"])
    contracts = b.multiselect("Contract", sorted(data["Contract"].unique()))
    view = data[data["risk_level"].isin(levels)]
    if contracts:
        view = view[view["Contract"].isin(contracts)]

    a, b, c = st.columns(3)
    a.metric("Customers shown", f"{len(view):,}")
    b.metric("Average risk", f"{view['churn_probability'].mean():.1%}" if len(view) else "–")
    c.metric("Monthly charges shown", f"${view['MonthlyCharges'].sum():,.0f}")

    columns = [c for c in [config.ID_COL, "risk_level", "churn_probability", "tenure",
                           "Contract", "MonthlyCharges", "InternetService", "PaymentMethod"]
               if c in view.columns]
    table = view[columns]
    st.dataframe(table, width="stretch", hide_index=True, height=430, column_config={
        config.ID_COL: "Customer ID", "risk_level": "Risk",
        "churn_probability": st.column_config.ProgressColumn(
            "Churn probability", min_value=0.0, max_value=1.0, format="percent"),
        "tenure": "Months", "MonthlyCharges": st.column_config.NumberColumn(
            "Monthly ($)", format="%.2f"),
        "InternetService": "Internet", "PaymentMethod": "Payment"})
    st.download_button("Download this list", table.to_csv(index=False),
                       "priority_list.csv", "text/csv", type="primary")


# ---------------------------------------------------------------- Model
def model_page():
    st.title("Model performance")
    metrics = json.loads((config.REPORTS_DIR / "metrics.json").read_text())
    tuned = metrics["tuned_threshold"]
    st.write(f"**{bundle['model_name']}**, tested on {metrics['test_rows']:,} customers "
             "that were not used for training.")
    a, b, c, d = st.columns(4)
    a.metric("ROC-AUC", f"{metrics['test_roc_auc']:.3f}")
    b.metric("Recall", f"{tuned['recall']:.1%}", help="Share of churners that were found.")
    c.metric("Precision", f"{tuned['precision']:.1%}",
             help="Share of flagged customers who really churned.")
    d.metric("Accuracy", f"{tuned['accuracy']:.1%}")
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Model comparison (cross-validation)")
        table = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
        st.dataframe(table[["model", "cv_roc_auc", "cv_pr_auc"]].round(3), hide_index=True,
                     width="stretch", column_config={
                         "model": "Model", "cv_roc_auc": "ROC-AUC", "cv_pr_auc": "PR-AUC"})
    with right.container(border=True):
        st.subheader("Most important inputs")
        importance = pd.read_csv(config.REPORTS_DIR / "feature_importance.csv").head(8)
        importance["factor"] = importance["feature"].map(LABELS)
        chart = alt.Chart(importance).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
            y=alt.Y("factor:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("importance:Q", title="Drop in ROC-AUC when shuffled"))
        st.altair_chart(chart.properties(height=270), width="stretch")
    st.caption("Limitations: one snapshot with no dates, so the model cannot say when a "
               "customer will leave, and performance over time is untested.")


page = st.navigation([
    st.Page(overview, title="Overview", icon="📊", default=True),
    st.Page(risk_check, title="Customer risk check", icon="🔍", url_path="risk-check"),
    st.Page(priority_list, title="Priority list", icon="📋", url_path="priority-list"),
    st.Page(model_page, title="Model performance", icon="🎯", url_path="model"),
])
st.sidebar.markdown("### Retention Desk")
st.sidebar.caption("Demo project using the public IBM Telco sample dataset.")
page.run()
