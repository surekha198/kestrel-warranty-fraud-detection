# Memo: Kestrel Warranty Claim Review

**To:** Ritu  
**Subject:** Warranty Claim Fraud-Risk Assessment Prototype

## Executive Summary

I developed an experimental machine-learning prototype to support the review of warranty claims and identify claims that may require additional verification.

The solution combines data preparation, feature engineering, model comparison, hyperparameter tuning, test-claim scoring, and a FastAPI-based review interface.

## Approach

The training data was inspected and cleaned before model development. Duplicate records and records without usable target labels were handled during preparation. Claim information was combined with partner and product information, and additional features were created to represent claim amounts, warranty status, customer claim history, and partner tenure.

Three models were compared: Random Forest, Logistic Regression, and Extra Trees. Random Forest achieved the highest PR-AUC in the reported comparison experiment, at approximately 0.2006.

A separate hyperparameter-tuning experiment selected a Random Forest configuration with 500 estimators, maximum depth 20, minimum leaf size 4, and balanced class weights. Its best reported grouped cross-validation average precision was approximately 0.1855.

Partner-grouped validation was used to reduce the risk of the same partner appearing in both training and validation data.

## Prototype and Outputs

The tuned model was saved as `models/best_random_forest.pkl`.

The test dataset contained 2,252 claims. The generated `predictions.csv` and `submission.csv` files were checked and found to be identical, with matching claim order and no missing or duplicate claim IDs.

A FastAPI application provides:
- A claim review dashboard.
- A `POST /predict` endpoint.
- A risk score and risk category.
- Suggested next steps and supplementary rule-based indicators.

The local API was tested successfully and returned HTTP 200 for a prediction request.

## Business Interpretation

The prototype can help prioritize claims for human review by highlighting claims with higher predicted risk. It may help reviewers decide where additional evidence or verification could be useful.

However, a model score is not proof of fraud. A low score does not guarantee that a claim is genuine, and a high score should not automatically result in rejection or delay.

## Limitations and Next Steps

The fraud class is highly underrepresented in the training data. The reported model metrics show that further validation is necessary. The test dataset does not have labels available in this workflow, so test prediction accuracy could not be measured.

Before operational use, I recommend:
1. Evaluating the model on a larger, independently labelled dataset.
2. Reviewing false positives and false negatives with claim specialists.
3. Selecting thresholds based on review capacity and business costs.
4. Monitoring model performance and data drift.
5. Completing security and deployment reviews.

## Conclusion

The project demonstrates an end-to-end experimental workflow for warranty claim risk assessment, from data preparation and model development to prediction and API-based review. It is intended as a human decision-support tool and requires further business validation before production use.

**Prepared by:** [Your full name]  
**Project:** Kestrel Warranty Claim Review