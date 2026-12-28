# Customer Churn Prediction Using Machine Learning

Which telecom customers are most likely to leave, and who should a retention team call first when it has only 100 slots?

Inspired by [mdarifraza's churn project](https://github.com/mdarifraza/Customer-Churn-Prediction-using-Machine-Learning-). This standalone implementation focuses on calibrated probabilities and campaign planning with [IBM's sample data](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data).

## Run locally

Use Python 3.12 in a fresh virtual environment. First launch downloads and verifies the IBM dataset, then trains the model locally.

```bash
python -m pip install -r requirements.txt
python -m streamlit run planner.py
```

Try the demo, adjust the maximum contacts and offer cost, then export a prioritized list. Download the example CSV for the expected input format. Exported risks are fractions from 0 to 1.

## How well does it work?

On 1,409 held-out customers, 73 of the 100 highest-risk customers actually left. ROC AUC was 0.841 and average precision was 0.627. Sigmoid calibration reduced mean squared probability error (Brier score) from 0.169 to 0.139.

The pipeline uses a stratified 60/20/20 split. Five-fold cross-validation on training data selects logistic regression regularization. Validation data fits the probability calibration. Customer IDs, gender, senior status and churn labels are excluded from predictors.

The planner ranks by expected net gain, so its list can differ from the highest risks. It multiplies risk by assumed save rate, monthly charges, extra months and gross margin, then subtracts contact cost. Only positive estimates qualify. IBM data does not measure intervention effects. Validate assumptions with a randomized pilot before spending money.

## Reproduce the analysis

```bash
python -m src.data
python -m src.campaign
python -m pip install pytest
python -m pytest -q
```

Edit [planner.py](planner.py) for the dashboard, [features.py](src/features.py) for preprocessing and [campaign.py](src/campaign.py) for training and prioritization.

## Explore historical churn

Open **Churn Explorer** in the Streamlit sidebar. Compare contract, payment method, internet service or tenure. Adjust the monthly charge range to compare customers with similar bills, then download the group totals and rates as CSV (rates are fractions from 0 to 1).

| Contract | Customers who left | Total customers | Churn rate |
|---|---:|---:|---:|
| Month-to-month | 1,655 | 3,875 | 42.7% |
| One year | 166 | 1,473 | 11.3% |
| Two year | 48 | 1,695 | 2.8% |

These figures describe the full IBM sample. They do not show whether switching a customer to a longer contract would prevent churn.
