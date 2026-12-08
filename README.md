# Kestrel Warranty Claim Review – Fraud Risk Assessment

## 1. Project Overview

Kestrel Warranty Claim Review is an experimental machine-learning decision-support prototype designed to estimate the fraud risk associated with warranty claims.

The application processes claim details, product information, and service-partner information to generate a fraud-risk score. It provides a risk category, a suggested next step, and rule-based risk indicators to support human review.

**Important:** The risk score is an experimental prediction, not proof of fraud. Claims must be reviewed by a trained employee. The system must not automatically reject or delay claims based only on its prediction.

## 2. Main Features

- Warranty claim data inspection and preparation.
- Exploratory data analysis (EDA).
- Feature engineering using claim, product, customer, and partner information.
- Comparison of Random Forest, Logistic Regression, and Extra Trees.
- Hyperparameter tuning using grouped cross-validation.
- Fraud-risk scoring for unseen claims.
- FastAPI prediction endpoint.
- Web-based claim review dashboard.
- Risk categories and suggested review actions.

## 3. Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib
- FastAPI
- Pydantic
- Uvicorn
- HTML, CSS, and JavaScript

## 4. Project Structure

```text
kestrel-fraud/
│
├── app/
│   ├── main.py
│   ├── main_backup.py
│   └── static/
│       └── index.html
│
├── data/
│   ├── train.csv
│   ├── test_unlabelled.csv
│   ├── partners.csv
│   ├── products.csv
│   └── sample_submission.csv
│
├── models/
│   └── best_random_forest.pkl
│
├── reports/
│   ├── feature_importance.csv
│   ├── hyperparameter_results.csv
│   ├── model_comparison.csv
│   └── eda/
│
├── src/
│   ├── inspect_data.py
│   ├── prepare_data.py
│   ├── eda.py
│   ├── features.py
│   ├── compare_models.py
│   ├── train_model.py
│   ├── tune_model.py
│   └── predict_test.py
│
├── evidence/
├── predictions.csv
├── submission.csv
├── requirements.txt
└── README.md
```

## 5. Dataset Preparation

The original training dataset contained 12,029 rows and 14 columns.

The target labels included:
- 11,669 genuine claims
- 145 fraud claims
- 215 undecided or missing labels

Data preparation included:
- Inspecting missing values and data types.
- Identifying duplicate claim IDs.
- Removing duplicate records.
- Excluding records without a usable target label.
- Combining claim data with partner and product information.
- Creating additional model features.

After the reported cleaning steps, the prepared dataset contained 11,146 labelled records:
- 11,005 genuine claims
- 141 fraud claims

The partner and product merges had no missing matches in the reported preparation output.

## 6. Feature Engineering

The feature engineering process created features from the available claim, customer, product, and partner information.

Examples include:
- Claim price ratio.
- Claim amount difference.
- Outside-warranty indicator.
- Previous-claim indicator.
- Partner tenure in days.
- Inspector-note availability.
- Claim date features.
- Description character count.

The model used numerical and categorical features through a preprocessing pipeline.

Feature importance is used to understand which features influenced the fitted model. It should not be interpreted as proof that a particular feature causes fraud.

## 7. Model Comparison

Three classification algorithms were compared using the same partner-grouped validation split.

| Model | PR-AUC | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Random Forest | 0.2006 | 0.1206 | 0.6296 | 0.2024 |
| Logistic Regression | 0.1640 | 0.0323 | 0.5556 | 0.0611 |
| Extra Trees | 0.1222 | 0.0656 | 0.6296 | 0.1189 |

The precision, recall, F1 score, and number of flagged claims in this comparison used a common probability threshold of 0.10.

Random Forest achieved the highest PR-AUC among these three comparison models.

## 8. Hyperparameter Tuning

RandomizedSearchCV was used to tune the Random Forest model.

The search used:
- Grouped stratified cross-validation.
- Four folds within the training partition.
- Average precision as the scoring metric.
- 20 parameter combinations.
- Random state 42.

The best reported configuration was:

| Parameter | Value |
|---|---|
| n_estimators | 500 |
| max_depth | 20 |
| min_samples_split | 2 |
| min_samples_leaf | 4 |
| max_features | sqrt |
| class_weight | balanced |

The best reported grouped cross-validation average precision was approximately **0.1855**.

This is a cross-validation result from the tuning experiment. It is separate from the baseline Random Forest PR-AUC of 0.2006 in the model-comparison experiment.

The tuned model was saved as:

`models/best_random_forest.pkl`

## 9. Prediction Output

The test dataset contained 2,252 claims.

The generated prediction files are:
- `predictions.csv`
- `submission.csv`

Both files were verified to be identical:
- 2,252 rows.
- Two columns: `claim_id` and `score`.
- No missing values.
- No duplicate claim IDs.
- Claim order matches the sample submission.
- Maximum score difference between the two files: 0.0.

The test dataset has no supplied labels in this workflow, so these checks validate file structure and consistency, not predictive accuracy on the test set.

## 10. Running the Application

### Install dependencies

Open a terminal in the project root and activate the virtual environment if it is not already active.

```powershell
pip install -r requirements.txt
```

### Start the FastAPI server

```powershell
uvicorn app.main:app --reload
```

### Open the application

Dashboard:

`http://127.0.0.1:8000/`

API documentation:

`http://127.0.0.1:8000/docs`

OpenAPI schema:

`http://127.0.0.1:8000/openapi.json`

## 11. API Usage

The application provides:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Opens the claim review dashboard |
| POST | `/predict` | Generates a risk assessment for a claim |

The `/predict` endpoint accepts claim details in JSON format and returns:
- Claim ID.
- Fraud-risk score.
- Risk category.
- Recommended next step.
- Rule-based risk indicators.
- Experimental threshold note.

### Example request

```json
{
  "claim_id": "WC711348",
  "submitted_at": "2026-12-07",
  "partner_id": "PARTNER001",
  "sku": "SKU001",
  "product_serial": "SERIAL001",
  "days_since_purchase": 120,
  "claim_amount_inr": 5000,
  "photo_attached": "Y",
  "partner_inspected": "N",
  "claim_description": "Product stopped working",
  "inspector_note": "",
  "customer_prior_claims": 1,
  "source": "crmzoho",
  "city": "Pune",
  "onboarded_date": "2025-01-01",
  "partner_type": "franchise",
  "family": "Air Fryer",
  "list_price_inr": 4500,
  "warranty_months": 12
}
```

The example values are illustrative. Use valid values from the supplied data when testing the application.

## 12. Risk Categories

The current API uses the following experimental categories:

- High: score greater than or equal to 0.30.
- Medium: score greater than or equal to 0.15 and below 0.30.
- Low: score below 0.15.

The current recommendations are:
- High: Manual review.
- Medium: Consider additional verification.
- Low: No additional review suggested by the prototype.

These thresholds are experimental and require further validation before operational use.

## 13. Limitations and Responsible Use

- Fraud examples are very limited compared with genuine claims.
- Model scores may produce false positives and false negatives.
- Test-set labels were not available for measuring test-set accuracy.
- Risk thresholds have not been established through operational cost-benefit analysis.
- Rule-based indicators are supplementary explanations, not exact model explanations.
- Partner-grouped validation helps reduce partner leakage but does not establish performance across every future business setting.
- The prototype has been tested locally; production deployment, monitoring, security review, and operational validation remain necessary.

The system should support human review rather than replace claim-review decisions.

## 14. Future Improvements

- Evaluate performance on a separately labelled and representative dataset.
- Calibrate predicted probabilities.
- Select thresholds based on review capacity and the cost of false positives and false negatives.
- Add monitoring for data drift and model performance.
- Improve explanation methods for individual predictions.
- Deploy behind appropriate authentication and security controls.
- Collect feedback from claim reviewers.

## 15. Project Status

The data preparation, model experiments, test predictions, and local API/dashboard smoke tests have been completed. Documentation, evidence collection, and final submission activities are part of the remaining work.

---

**Project:** Kestrel Warranty Claim Review  
**Type:** Experimental machine-learning decision-support prototype  
**Model:** Tuned Random Forest  
**API:** FastAPI