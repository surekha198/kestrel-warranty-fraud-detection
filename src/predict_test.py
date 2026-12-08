
import pandas as pd
import joblib

from features import add_features


# 1. Load test data and sample submission
test_df = pd.read_csv("data/test_prepared.csv")
sample_submission = pd.read_csv("data/sample_submission.csv")

print("Test data shape:", test_df.shape)
print("Sample submission shape:", sample_submission.shape)


# 2. Load the trained model
model = joblib.load("models/best_random_forest.pkl")

print("\nModel loaded successfully!")


# 3. Apply the same feature engineering used during training
test_features = add_features(test_df)

print("Features created:", test_features.shape)


# 4. Select exactly the columns expected by the model
expected_columns = list(model.feature_names_in_)

missing_columns = [
    col for col in expected_columns
    if col not in test_features.columns
]

if missing_columns:
    raise ValueError(f"Missing model features: {missing_columns}")

X_test = test_features[expected_columns].copy()


# 5. Generate fraud probabilities
fraud_probabilities = model.predict_proba(X_test)[:, 1]

predictions = pd.DataFrame({
    "claim_id": test_df["claim_id"],
    "score": fraud_probabilities
})


# 6. Match predictions to sample submission order
submission = sample_submission[["claim_id"]].merge(
    predictions,
    on="claim_id",
    how="left",
    validate="one_to_one"
)

if submission["score"].isna().any():
    raise ValueError("Some claims do not have predictions!")

# Preserve the exact required column order
submission = submission[sample_submission.columns]


# 7. Save submission file
submission.to_csv("submission.csv", index=False)


# 8. Display results
print("\n========== SUBMISSION SUMMARY ==========")
print("Total predictions:", len(submission))
print("Missing scores:", submission["score"].isna().sum())
print("Minimum score:", submission["score"].min())
print("Maximum score:", submission["score"].max())
print("Average score:", submission["score"].mean())

print("\nFirst 10 predictions:")
print(submission.head(10))

print("\nSubmission saved as submission.csv")
