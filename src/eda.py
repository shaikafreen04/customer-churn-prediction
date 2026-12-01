"""Exploratory analysis charts. Run with:  python -m src.eda"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src import config
from src.data import load_data

BLUE, ORANGE = "#2a78d6", "#eb6834"


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=150)
    plt.close(fig)


def churn_rate_bars(df, columns, name, ncols=2):
    nrows = -(-len(columns) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.2 * nrows), squeeze=False)
    overall = (df[config.TARGET] == "Yes").mean() * 100
    for ax, col in zip(axes.flat, columns):
        rate = df.groupby(col)[config.TARGET].apply(lambda s: (s == "Yes").mean() * 100)
        rate = rate.sort_values()
        bars = ax.barh(rate.index.astype(str), rate.values, color=BLUE)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
        ax.axvline(overall, color="grey", linestyle="--", linewidth=1)
        ax.set_title(col)
        ax.set_xlim(0, max(rate.max() * 1.2, overall * 1.2))
        ax.set_xlabel("Churn rate (%)  |  dashed = overall")
    for ax in axes.flat[len(columns):]:
        ax.set_visible(False)
    _save(fig, name)


def main():
    sns.set_theme(style="whitegrid")
    df = load_data()

    counts = df[config.TARGET].value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index, counts.values, color=[BLUE, ORANGE])
    ax.bar_label(bars, labels=[f"{v:,} ({v / len(df):.1%})" for v in counts.values])
    ax.set(title="Churn distribution", xlabel="Churn", ylabel="Customers")
    ax.margins(y=0.12)
    _save(fig, "01_churn_distribution.png")

    churn_rate_bars(
        df, ["Contract", "InternetService", "PaymentMethod", "TechSupport",
             "OnlineSecurity", "PaperlessBilling"], "02_churn_by_account_and_services.png")
    churn_rate_bars(
        df, ["gender", "SeniorCitizen", "Partner", "Dependents"],
        "03_churn_by_demographics.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        sns.histplot(
            data=df, x=col, hue=config.TARGET, hue_order=["No", "Yes"],
            palette=[BLUE, ORANGE], stat="density", common_norm=False,
            element="step", bins=30, ax=ax)
        ax.set_title(f"{col} by churn")
    _save(fig, "04_numeric_distributions.png")

    corr = df.assign(Churn=(df[config.TARGET] == "Yes").astype(int))[
        ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn"]].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation of numeric columns")
    _save(fig, "05_correlation.png")
    print(f"Saved EDA charts to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
