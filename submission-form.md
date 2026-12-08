# Kestrel Warranty Claim Review – Submission Form

## 1. Candidate Information

- **Candidate Name:  Raavi Lakshmisurekha 
- **Email: lakshmisurekharaavi@gmail.com
- **Assignment:** Kestrel Warranty Claim Review
- **Submission Date: 08-12-2026

## 2. Project Details

- **Project Title:** Kestrel Warranty Claim Review – Experimental Fraud-Risk Assessment
- **Project Type:** Machine Learning and Web API Prototype
- **Programming Language:** Python
- **Primary Model:** Tuned Random Forest
- **Backend Framework:** FastAPI
- **Frontend:** HTML, CSS, and JavaScript

## 3. Dataset and Model Summary

- **Original training records:** 12,029
- **Original labelled distribution:** 11,669 genuine and 145 fraud claims
- **Undecided or missing target labels:** 215
- **Prepared labelled records:** 11,146
- **Prepared genuine claims:** 11,005
- **Prepared fraud claims:** 141
- **Test claims scored:** 2,252

### Model Comparison

| Model | PR-AUC |
|---|---:|
| Random Forest | 0.2006 |
| Logistic Regression | 0.1640 |
| Extra Trees | 0.1222 |

The Random Forest achieved the highest PR-AUC in the reported model comparison.

The separate hyperparameter-tuning experiment achieved a best grouped cross-validation average precision of approximately 0.1855.

## 4. Deliverables

- [x] Data inspection and preparation
- [x] Exploratory data analysis
- [x] Feature engineering
- [x] Model comparison
- [x] Hyperparameter tuning
- [x] Trained model artifact
- [x] Test prediction file
- [x] Prediction file verification
- [x] FastAPI application
- [x] Claim review dashboard
- [x] Local API smoke test
- [ ] README documentation
- [ ] Business memo
- [ ] Evidence screenshots
- [ ] Screen recording, if required
- [ ] Final repository and sharing links

Update the checklist as each item is completed.

## 5. Application and API

- **Dashboard URL (local):** http://127.0.0.1:8000/
- **API documentation (local):** http://127.0.0.1:8000/docs
- **Prediction endpoint:** POST /predict
- **API smoke-test result:** HTTP 200

These are local development URLs and are not public deployment links.

## 6. Prediction Files

- `predictions.csv`
- `submission.csv`

Both files contain 2,252 rows and were verified to be identical, with matching claim order and no missing or duplicate claim IDs.

## 7. Evidence and Links

- **GitHub Repository:** [FILL IN REPOSITORY LINK OR WRITE NOT UPLOADED]
- **Google Drive Evidence/Recording:** [FILL IN SHARE LINK OR WRITE NOT UPLOADED]
- **Dashboard Screenshot:** evidence/dashboard.png
- **API Screenshot:** evidence/api_success.png
- **API Documentation Screenshot:** evidence/api_docs.png

## 8. Development Information

- **Approximate development time:** [FILL IN ACTUAL ESTIMATE]
- **AI tools used:** [LIST THE TOOLS ACTUALLY USED]
- **Third-party paid services or APIs:** [FILL IN; WRITE NONE ONLY IF TRUE]
- **Deployment status:** Local prototype tested; public deployment not confirmed.

## 9. Limitations

The model is experimental and has been trained on an imbalanced dataset. The test dataset does not contain labels in the available workflow, so test-set predictive accuracy could not be verified.

Risk scores are not proof of fraud. The application is intended to support human review and must not automatically reject or delay warranty claims.

## 10. Final Submission Confirmation

I confirm that the information and links supplied in this form are accurate to the best of my knowledge.

**Candidate Name: Raavi Lakshmisurekha 
**Date: 08-12-2026