# Customer Churn Prediction Using Machine Learning

[![RetainIQ CI](https://github.com/faridkhan02/customer-churn-prediction-using-machine-learning/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/faridkhan02/customer-churn-prediction-using-machine-learning/actions/workflows/ci.yml)

Which telecom customers are most likely to leave, and who should a retention team call first when it has only 100 slots?

**[Open the live RetainIQ dashboard](https://retainiq-churn-prediction.streamlit.app/)**

Try changing **Maximum contacts** to see how the estimated campaign cost and net gain change. The demo opens with IBM sample data. Use only sample or synthetic records for uploads.

![RetainIQ campaign planner showing predicted risk, estimated gain and a ranked outreach list](docs/campaign-planner.png)

RetainIQ estimates churn probabilities and helps teams plan retention campaigns using [IBM's sample data](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data).

## Continuous integration

Every push and pull request runs two checks on GitHub Actions. **Python and FastAPI** validates dependencies, verifies the IBM dataset and runs the API and project tests. **Docker build and prediction** builds the shared image, trains the model, checks Streamlit and MLflow, and sends a sample prediction from the dashboard container to FastAPI.

Click the badge to inspect a run or start one manually with **Run workflow**. Both jobs use GitHub-hosted runners. They require no local Docker installation or Groq key and do not publish an image or deploy the app.

## Deploy the Streamlit dashboard

On Streamlit Community Cloud, create an app from this GitHub repository. Choose branch `main`, entrypoint `planner.py` and Python 3.12 under **Advanced settings**. Set this single entry under **Secrets** before deploying a public demo.

```toml
PUBLIC_DEMO = "true"
```

No API keys are needed. The demo uses the built-in classifier and retrieval playbook. FastAPI, MLflow and Groq are disabled in this deployment. Use synthetic or sample data only. The demo processes CSVs up to 2 MB, 10,000 rows and 64 columns. Never commit `.env` or `.streamlit/secrets.toml`.

The first visit after a restart downloads and verifies the IBM data, then trains the models. Subsequent visits reuse the cached result. With the default settings the planner should score 1,409 customers. Check **Model Monitoring** and **Explainable AI** before sharing the app link.

## Run with Docker Compose

Start Docker Desktop in Linux container mode. Stop any existing servers on ports 8501, 8000 and 5000. From the project folder run

```powershell
docker compose up --build -d
docker compose ps -a
```

The first build downloads Python packages. The training job downloads and verifies IBM's sample, compares three models and saves a calibrated pipeline. **Exited (0)** is normal for `train`. Once the other three services are healthy, open the links below.

| Service | Local URL | Try this |
| --- | --- | --- |
| Streamlit | http://localhost:8501 | Choose FastAPI under Planner scoring |
| FastAPI | http://localhost:8000/docs | Execute the sample POST /predict |
| MLflow | http://localhost:5000 | Open customer-churn-prediction and expand Churn comparison |

The dashboard reaches the API through Docker's internal network. Published ports accept connections from your own computer only. Optional Groq settings from .env reach the dashboard only. The API uses local recommendations. No key is required.

Use `docker compose logs train` to diagnose a failed training job. Use `docker compose down` to stop the stack. The named volume keeps Docker's dataset, model and experiment history separate from local Python runs. Starting again after shutdown creates a new training run. Avoid `down -v` if you want to keep this history.

## Run locally

Use Python 3.12 in a fresh virtual environment. First launch downloads and verifies the IBM dataset, then trains the model locally.

```bash
python -m pip install -r requirements.txt
python -m streamlit run planner.py
```

Open **Customer data** to upload a UTF-8 CSV with a header. The planner shows your original columns and all rows in pages of 1,000. For files that cannot be scored, explore a column's distribution, check completeness and inspect the data without generating churn predictions.

For compatible files, **Download all predictions** saves every customer ID and churn probability as a percentage. **Export priority list** includes only contacts with positive estimated net gain up to the chosen limit and expresses risk as a fraction from 0 to 1.

Use one row per telecom customer with the 18 example columns. Save as UTF-8 with commas, semicolons, tabs or pipes. For example, Customer ID and customer_id both match customerID. Extra columns such as Churn remain visible and are excluded from scoring. Keep IDs unique and provide tenure in whole months. TotalCharges may be blank for a new customer with zero tenure. Other datasets need a model trained for their own fields.

## Serve the saved model with FastAPI

In the project folder, activate the Python 3.12 environment and install the API dependencies. The API loads your saved model once at startup. Streamlit and MLflow can run independently.

```powershell
python -m pip install -r requirements.txt -r requirements-api.txt
python -m src.api
```

If you have never exported the model, run `python -m src.campaign` before starting the server. An existing export from `python -m src.campaign --track` works too. Use only trusted local Joblib files. Restart the API after a new export or a configuration change.

Open [interactive API docs](http://127.0.0.1:8000/docs), expand **POST /predict**, choose **Try it out**, then **Execute**. The example uses a fictional customer. With the default XGBoost export, the estimated probability is about 0.703.

The API flags a customer when calibrated risk reaches the returned `threshold`. With `PREDICTION_THRESHOLD=auto` or the variable unset, the API uses the cutoff saved with the model. Older exports fall back to 50%. To update an existing setup, set `PREDICTION_THRESHOLD=auto`, run `python -m src.campaign` and restart the API. An explicit number such as `0.50` keeps a fixed API cutoff. The dashboard controls only affect the comparison on screen.

| Request | What it returns |
| --- | --- |
| GET /health | Model readiness and availability of training metrics |
| GET /metrics | The winning model and comparison report saved at training time |
| POST /predict | Calibrated risk and flag for one customer |
| POST /predict-batch | Predictions in input order for a JSON array of 1–1,000 customers |
| POST /explain | Risk plus the strongest signed SHAP contributions before calibration |
| POST /recommend | Profile signals and relevant playbook sections, with an optional Groq draft |

Use the same 17 inputs for all single-customer requests. The optional customerID is echoed for matching results. Omit Churn, gender and SeniorCitizen. An invalid record returns HTTP 422 with the affected field or batch position. A missing model returns HTTP 503 with recovery instructions.

For explanations, add the baseline, displayed contributions and remaining impact to reconstruct the uncalibrated score in the stated units. Keep ENABLE_SHAP enabled. Older logistic regression exports need a new training run to include a reference vector.

For recommendations, keep ENABLE_RAG enabled. Review the local response before opting into `use_groq=true`. With Groq configured, this sends the focus, derived tags and matching playbook text to the provider. Local guidance remains available if drafting fails.

The API defaults to API_HOST=127.0.0.1 and API_PORT=8000. Keep this unauthenticated demo local. Install pytest and run `python -m pytest -q tests/test_api.py` to check it.

## Connect the planner to FastAPI

Leave the API running and start Streamlit in a second terminal. Select **Planner scoring → FastAPI** in the sidebar. The connection status shows the loaded model. Choose **Check connection** after starting or restarting the server.

The planner sends the 17 features to API_URL in batches of up to 1,000, replacing customer IDs with temporary row numbers. Use only a trusted endpoint. **Customer review** lets you select a priority customer and request SHAP contributions and local playbook guidance. This action does not call Groq.

Local mode remains the default. If the API goes offline, switch to **Local** to score with Streamlit's trained model. To reproduce the same results, use matching data and training settings when exporting the API model. The other dashboard pages continue to run locally.

## How well does it work?

Open [Model comparison](https://retainiq-churn-prediction.streamlit.app/Model_Comparison) and switch between **Tuned**, **Baseline** and **Manual** to explore the confusion matrix. The threshold changes who gets flagged. Risk scores and campaign ranking stay the same.

### Finding more churners

On the 1,409 IBM test customers, XGBoost found **70 more of the 374 churners** at the tuned cutoff. It also raised **87 additional false alarms**.

| XGBoost cutoff | Churners found | False alarms | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 50% baseline | 188 | 102 | 64.83% | 50.27% | 56.63% | 79.56% |
| 39% tuned | 258 | 189 | 57.72% | 68.98% | 62.85% | 78.35% |

The cutoff maximizes F1, which balances precision and recall. It does not optimize profit. Use **Manual** to explore trade-offs and evaluate any new decision rule on fresh labeled data.

### How the model and cutoff are selected

1. **Training (60%)** — Compare three models on the same five stratified folds. The model with the highest mean average precision (AP) wins.
2. **Validation (20%)** — For each model, fit sigmoid calibrators on four folds and predict the fifth, rotating until every customer has a prediction from a calibrator that excluded them. Choose the highest F1 across 0% to 100% in one-point steps, breaking ties in favor of the higher cutoff. Refit the calibrator on the full validation split and save its cutoff. The default run selects 39% for XGBoost, 35% for random forest and 36% for logistic regression.
3. **Testing (20%)** — Evaluate those fixed decisions on held-out customers. The test labels never enter threshold selection. The figures below measure ranking across risk scores.

| Model | Training CV AP | Test ROC AUC | Test AP | Churners in highest-risk 100 |
|---|---:|---:|---:|---:|
| XGBoost | 0.67486 | 0.844 | 0.662 | 82 |
| Random forest | 0.67465 | 0.842 | 0.645 | 78 |
| Logistic regression | 0.66764 | 0.841 | 0.627 | 73 |

XGBoost narrowly led on CV AP. Its test Brier score rose slightly after calibration (0.13608 to 0.13612). The 1,409 test customers come from a random split of the same sample. Future performance may differ.

Customer IDs, gender, senior status and churn labels are excluded from predictors.

The planner ranks by expected net gain, so its list can differ from the highest risks. It multiplies risk by assumed save rate, monthly charges, extra months and gross margin, then subtracts contact cost. Only positive estimates qualify. IBM data does not measure intervention effects. Validate assumptions with a randomized pilot before spending money.

## Advanced feature engineering

In **Campaign planner**, open **Explore 8 engineered features** below the priority list to inspect or download the calculated fields for all scored customers. The CSV template and API still use the same 17 inputs. RetainIQ computes the fields independently for each customer and ignores any supplied copies of those fields.

| Feature | Calculation |
|---|---|
| AverageMonthlySpend | Total charges divided by completed months. At zero months, use the current monthly bill. |
| MonthlyChargeDifference | Current monthly bill minus average monthly spend. At zero months, the difference is zero. |
| TotalServices | Count active phone, multiple lines, internet, four support services and two streaming services. |
| SupportServiceCount | Count active online security, online backup, device protection and technical support. |
| IsNewCustomer | 1 for 0–6 months of tenure, otherwise 0. |
| AutoPayment | 1 for automatic bank transfer or credit card payment, otherwise 0. |
| TenureGroup | 0–6, 7–12, 13–24, 25–48 or 49+ months. |
| ContractInternetInteraction | A single category combining contract term and internet type. |

The billing difference describes a gap from the historical average. It cannot establish that the provider raised a price. Use **Churn explorer** to compare observed churn by number of services, support, automatic payment, new customer status or contract and internet type.

### Do the extra features help?

In **Model comparison**, turn on **Compare original and advanced features**. The first comparison trains the alternative pipelines on demand. To reproduce both searches without replacing a saved model, run `python -m src.campaign --compare-features`.

Both searches use the same 4,225 training customers, five stratified folds, model grids and seed 42. Each fold fits its own scaler and encoder. The table shows mean cross-validation average precision (AP) for each model's best settings.

| Model | 17 original inputs | 25 features | AP change |
|---|---:|---:|---:|
| XGBoost | 0.67486 | 0.67177 | −0.00309 |
| Random forest | 0.67465 | 0.66699 | −0.00765 |
| Logistic regression | 0.66764 | 0.66805 | +0.00042 |

The best advanced pipeline fell short of the original XGBoost score and the project's minimum improvement of 0.005 AP. **The default model keeps the original inputs.** Validation and test labels played no part in that decision. As a separate check on the same IBM test split, the advanced XGBoost model found 80 churners in its top 100 versus 82 for the original.

To experiment locally, set `ADVANCED_FEATURES=true` in your private `.env` and restart Streamlit. For FastAPI, run `python -m src.campaign` and restart the API to load the new export. The export contains the feature transformation, so inference always follows the fitted pipeline. To restore the original training setup, set the flag to `false` and repeat those steps.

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

## Monitor changes in customer data

Open **Model Monitoring** in the sidebar. The page compares a batch with the training rows from the current dataset and split settings. It runs locally without fitting a new model, contacting an AI service or using Docker.

- **Test sample** compares the held-out customers with the training population.
- **Shift example** limits the test sample to month-to-month contracts. With the default IBM split, their share goes from 55.1% in training to 100% in the example. The filter itself causes this shift.
- **Upload CSV** accepts one or more of the 17 model inputs. Choose **Planner upload** to reuse matching columns from the campaign planner in the same session. IDs and churn labels are excluded.

![Model Monitoring comparing the training data with the month-to-month demo batch](docs/model-monitoring.png)

Select a feature to see the two distributions. **Download report** saves the feature scores, row counts, missing rates and unexpected-value rates. Each check is a snapshot. If the dataset or split settings change, so does the reference.

The Population Stability Index (PSI) sums `(current share − training share) × ln(current share / training share)` across groups. Numeric cut points come from training deciles, with repeated boundaries merged. Categories come from training values. Blanks, invalid numbers and unseen categories have separate groups. For the calculation, shares in occupied groups are floored at 0.0001 and normalized. The chart displays the original shares.

PSI below 0.10 is labeled stable, 0.10 to below 0.25 moderate and 0.25 or more high. These are screening guidelines. Batches with fewer than 100 rows show exploratory scores without drift alerts. Absent or entirely blank inputs have no score. Check collection changes and customer mix first. If drift persists, measure performance on recent labeled customers before considering retraining. Input drift alone cannot establish an accuracy drop.

## Local configuration

Optionally copy `.env.example` to `.env` beside `planner.py` and restart Streamlit. Keep private values in the ignored file. Process environment variables override local values. [src/config.py](src/config.py) validates the app name, CSV path, training settings, API threshold and campaign defaults. Both split fractions refer to the full dataset. A missing CSV triggers the IBM download at the configured path.

For example, set `MAX_CONTACTS=50` to start with 50 outreach slots. Set `SAVE_RATE=0.25` for a 25% assumed save rate. The published results use the default settings. Export the Streamlit port before launch if needed. Reserved and planned settings have no effect yet.

## Explain predictions

Open **Explainable AI** and select a test customer. The chart sums one-hot contributions by field and shows derived features separately when enabled. The second chart ranks fields by mean absolute contribution across test customers. SHAP explains the underlying classifier before calibration. The planner displays the calibrated risk separately. Effects describe model behavior and do not prove what caused a customer to leave.

Set ENABLE_SHAP=true in older local environments and restart. SHAP_TOP_FEATURES controls the starting chart size. No API key is required.

## Save training results

Running `python -m src.campaign` writes the selected pipeline and calibrator to MODEL_PATH and reports to METRICS_PATH. Load only trusted local artifacts using `model, calibration = joblib.load(config.MODEL_PATH)`. The dashboard continues to train and cache its own comparison. Model Comparison estimates error cost using COST_MISSED_CHURNER and COST_WASTED_OFFER at the selected threshold. Adjust LOG_LEVEL for console logging.

## Retention Advisor

Open **Retention Advisor**, select a held-out customer and choose a conversation focus. Local mode uses TF-IDF cosine similarity to rank Markdown sections in [the sample playbook](data/knowledge/retention.md). Add sections with level-two headings. TOP_K limits matches. Profile rules include tenure up to six months and monthly charges of at least $80. These are illustrative filters, independent of SHAP.

For optional retrieval-augmented generation, set ENABLE_RAG=true, ENABLE_GENAI=true and LLM_PROVIDER=groq in your private .env, add GROQ_API_KEY and restart. Set GROQ_MODEL to a chat model available to your account. Review the context before clicking the send button. Groq receives the selected focus, profile tags and matched text. Keep confidential material out of the playbook. The app excludes customer IDs and raw records from the prompt. Provider charges or limits may apply.

Verify the draft and its citations before acting. No customer is contacted. Local guidance remains available without a key or if generation fails.

## Compare experiments in MLflow

From the repository root with Python 3.12, run

```bash
python -m pip install -r requirements.txt -r requirements-tracking.txt
python -m src.campaign --track
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 and select **customer-churn-prediction**. Expand **Churn comparison**, select the three model runs and click **Compare**. Each training invocation creates a new parent run with split settings, winner and metrics report. Child runs store the chosen parameters, evaluation metrics, grid.json with fold summaries, and pipeline.joblib containing the fitted preprocessing, classifier and calibrator. The selected tag identifies the winner.

Keep mlflow.db and mlruns/ together locally. If you change MLFLOW_TRACKING_URI, use the same backend when launching the UI. Only use trusted stores because tracking writes trained models. Normal Streamlit sessions and training without --track skip MLflow.

If training or the UI fails to import `FallbackAsyncAdaptedQueuePool`, run `python -m pip install -r requirements-tracking.txt` in your active project environment. MLflow 2.22 needs SQLAlchemy 2.0.x for the SQLite backend. Retry training before starting the UI. Keep your existing database and experiment files.

## License

Copyright © 2026 Md Farid Khan. RetainIQ's original code and documentation are available under the [MIT License](LICENSE).

The [IBM Telco sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data) and third-party libraries remain subject to their own terms.
