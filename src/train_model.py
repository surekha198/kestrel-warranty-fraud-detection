
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

from features import add_features


# ==========================================
# 1. LOAD PREPARED DATA
# ==========================================

df = pd.read_csv("data/train_prepared.csv")

print("Original dataset shape:", df.shape)


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

df = add_features(df)

print("After feature engineering:", df.shape)


# ==========================================
# 3. SEPARATE TARGET
# ==========================================

y = df["is_fraud"]


# ==========================================
# 4. REMOVE UNNECESSARY COLUMNS
# ==========================================

drop_columns = [
    "is_fraud",
    "claim_id",
    "product_serial",
    "submitted_at",
    "onboarded_date",
    "outside_warranty",
    "claim_description",
    "inspector_note"
]

X = df.drop(columns=drop_columns, errors="ignore")


# ==========================================
# 5. IDENTIFY CATEGORICAL AND NUMERICAL DATA
# ==========================================

categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical_columns = [
    column for column in X.columns
    if column not in categorical_columns
]

print("\nCategorical columns:")
print(categorical_columns)

print("\nNumerical columns:")
print(numerical_columns)


# ==========================================
# 6. PARTNER-BASED TRAIN-VALIDATION SPLIT
# ==========================================

groups = X["partner_id"]

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_index, valid_index = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_index].copy()
X_valid = X.iloc[valid_index].copy()

y_train = y.iloc[train_index].copy()
y_valid = y.iloc[valid_index].copy()


# ==========================================
# 7. CHECK PARTNER ID OVERLAP
# ==========================================

train_partners = set(X_train["partner_id"])
valid_partners = set(X_valid["partner_id"])

common_partners = train_partners.intersection(
    valid_partners
)

print("\n========== PARTNER ID CHECK ==========")

print("Unique training partners:", len(train_partners))
print("Unique validation partners:", len(valid_partners))
print("Partners present in both:", len(common_partners))


# ==========================================
# 8. DISPLAY DATA SPLIT SUMMARY
# ==========================================

print("\n========== DATA SPLIT SUMMARY ==========")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_valid))

print("\nTraining fraud distribution:")
print(y_train.value_counts())

print("\nValidation fraud distribution:")
print(y_valid.value_counts())


# ==========================================
# 9. NUMERICAL PREPROCESSING
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])


# ==========================================
# 10. CATEGORICAL PREPROCESSING
# ==========================================

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=5
    ))
])


# ==========================================
# 11. COMBINE PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


# ==========================================
# 12. CREATE RANDOM FOREST MODEL
# ==========================================

model = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])


# ==========================================
# 13. TRAIN MODEL
# ==========================================

print("\n========== MODEL TRAINING ==========")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 14. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_valid)

y_scores = model.predict_proba(X_valid)[:, 1]


# ==========================================
# 15. MODEL EVALUATION
# ==========================================

print("\n========== MODEL EVALUATION ==========")

print("\nClassification Report:")

print(classification_report(
    y_valid,
    y_pred,
    labels=[0, 1],
    target_names=["Genuine", "Fraud"],
    zero_division=0
))


print("\nConfusion Matrix:")

print(confusion_matrix(
    y_valid,
    y_pred,
    labels=[0, 1]
))


if y_valid.nunique() == 2:

    print(
        "\nAverage Precision (PR-AUC):",
        round(
            average_precision_score(y_valid, y_scores),
            4
        )
    )

else:
    print(
        "\nPR-AUC cannot be calculated because "
        "validation contains only one class."
    )


# ==========================================
# 16. THRESHOLD COMPARISON
# ==========================================

print("\n========== THRESHOLD COMPARISON ==========")

print(
    "Threshold | Fraud Flagged | Precision | Recall | F1 Score"
)

for threshold in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]:

    threshold_predictions = (
        y_scores >= threshold
    ).astype(int)

    precision = precision_score(
        y_valid,
        threshold_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_valid,
        threshold_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_valid,
        threshold_predictions,
        zero_division=0
    )

    fraud_detected = int(
        threshold_predictions.sum()
    )

    print(
        f"{threshold:9.2f} | "
        f"{fraud_detected:13d} | "
        f"{precision:9.3f} | "
        f"{recall:6.3f} | "
        f"{f1:8.3f}"
    )


# ==========================================
# 17. FEATURE IMPORTANCE ANALYSIS
# ==========================================

print("\n========== FEATURE IMPORTANCE ANALYSIS ==========")

# Get the trained Random Forest classifier
random_forest = model.named_steps["classifier"]

# Get feature names after preprocessing and encoding
feature_names = (
    model.named_steps["preprocessor"]
    .get_feature_names_out()
)

# Get feature importance scores
importance_scores = random_forest.feature_importances_

# Create a DataFrame
feature_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": importance_scores
})

# Sort from highest to lowest importance
feature_importance = feature_importance.sort_values(
    by="importance",
    ascending=False
).reset_index(drop=True)

# Display top 20 features
print("\nTop 20 Important Features:")

print(
    feature_importance.head(20).to_string(index=False)
)

# Save complete feature importance results
Path("reports").mkdir(exist_ok=True)

feature_importance.to_csv(
    "reports/feature_importance.csv",
    index=False
)

print("\nFeature importance saved to:")
print("reports/feature_importance.csv")


# ==========================================
# 18. PROCESS COMPLETED
# ==========================================

print("\n========== PROCESS COMPLETED ==========")

print("Data preparation: SUCCESS")
print("Feature engineering: SUCCESS")
print("Partner-based splitting: SUCCESS")
print("Model training: SUCCESS")
print("Model evaluation: SUCCESS")
print("Threshold comparison: SUCCESS")
print("Feature importance analysis: SUCCESS")
