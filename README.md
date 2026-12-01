# Customer Churn Prediction using Machine Learning

Predict which telecom customers are likely to leave, so a retention team knows whom to contact first.
The project covers data cleaning, exploratory analysis, feature engineering, model comparison,
evaluation, batch prediction and a Streamlit web app.

## Results

Final model: **XGBoost**, evaluated on 1,409 customers held out from training (374 of them churned).

| Metric | Score |
|---|---|
| ROC-AUC | 0.845 |
| PR-AUC (chance level 0.27) | 0.663 |
| Recall (churners found) | 71.4% |
| Precision | 57.2% |
| F1 | 0.635 |
| Accuracy | 78.2% |

Recall, precision, F1 and accuracy use a decision threshold of 0.36, chosen on training data to maximise F1.
At the default 0.50, accuracy is 80.0% but recall is only 50.3%.

**Business view:** contacting the 20% of customers with the highest predicted risk would reach
**50% of all churners**; two out of three people in that group actually churned.

### Model comparison (5-fold cross-validation on the training set)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| XGBoost | 0.850 ± 0.012 | 0.668 |
| Gradient Boosting | 0.849 ± 0.012 | 0.667 |
| Random Forest | 0.848 ± 0.010 | 0.664 |
| Logistic Regression | 0.846 ± 0.013 | 0.659 |
| Decision Tree | 0.833 ± 0.013 | 0.629 |
| Baseline (majority class) | 0.500 | 0.265 |

The top four models are effectively tied: their differences are smaller than the variation between folds.

![ROC curve](reports/figures/06_roc_curve.png)
![Confusion matrix](reports/figures/08_confusion_matrix.png)

## Key insights

| Customer group | Churn rate (overall 26.5%) |
|---|---|
| Month-to-month contract | 42.7% (two-year: 2.8%) |
| Fiber optic internet | 41.9% (DSL: 19.0%) |
| Pays by electronic check | 45.3% |
| No tech support (internet users) | 41.6% (with support: 15.2%) |
| Senior citizens | 41.7% (others: 23.6%) |

![Feature importance](reports/figures/09_feature_importance.png)

These are associations, not proven causes. Retention ideas worth A/B testing: incentives for yearly
contracts, first-year onboarding support, and tech support or security bundles.

## Web app

The Streamlit dashboard has four pages:

- **Overview:** churn rates and estimated monthly revenue at risk.
- **Customer risk check:** look up or enter a customer, see the risk, the factors behind it and
  what-if retention actions (model estimates, not proven effects).
- **Priority list:** active or uploaded customers ranked by risk, with filters and CSV download.
- **Model performance:** test results, model comparison and important inputs.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), an IBM sample dataset:
7,043 customers and 21 columns covering demographics, services, contract, billing and the `Churn` label.
11 customers have a blank `TotalCharges` because their tenure is 0; these are set to 0.

## Method

1. Stratified 80/20 train/test split.
2. Preprocessing and feature engineering (`NumServices`, `AvgMonthlySpend`) inside a scikit-learn
   pipeline, so nothing leaks between folds.
3. Grid search with 5-fold stratified cross-validation; best model chosen by ROC-AUC.
4. Threshold chosen from out-of-fold training predictions.
5. Evaluation on the test set, which played no part in model or threshold selection.

## Project structure

```
├── app/streamlit_app.py        # web dashboard
├── data/                       # dataset and a sample input file
├── models/churn_model.joblib   # trained model
├── notebooks/churn_analysis.ipynb
├── reports/                    # metrics, comparison table, figures
├── src/
│   ├── config.py               # paths and column lists
│   ├── data.py                 # loading and cleaning
│   ├── features.py             # feature engineering and preprocessing
│   ├── eda.py                  # exploratory charts
│   ├── train.py                # tuning, comparison, evaluation
│   ├── predict.py              # score new customers
│   └── insights.py             # explanations and what-if analysis
├── tests/                      # pytest tests
└── requirements.txt
```

## Getting started

Requires Python 3.13 (the version this was tested on).

```bash
git clone https://github.com/shaikafreen04/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

```bash
python -m src.eda                 # create exploratory charts
python -m src.train               # train and evaluate (a few minutes)
python -m src.predict --input data/sample_customers.csv --output predictions.csv
streamlit run app/streamlit_app.py
jupyter lab notebooks/churn_analysis.ipynb
python -m pytest                  # run tests
```

## Limitations

- One static snapshot with no dates: the model cannot say *when* a customer will leave, and its
  performance over time is untested.
- The threshold maximises F1. A real deployment should set it from the cost of a retention offer
  versus the value of a saved customer.
- Probabilities are estimates from this dataset and should be re-validated on current data.
- Features such as age group and gender are included; review fairness before using the model for decisions.

## License

Code: MIT (see `LICENSE`). The dataset belongs to its original authors; check its terms before reuse.
