
import pandas as pd
from pathlib import Path

from sklearn.model_selection import (
    StratifiedGroupKFold,
    RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

from features import add_features


# ==========================================
# 1. LOAD DATA
# ==========================================

print("\n========== LOADING DATA ==========")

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

X = df.drop(
    columns=drop_columns,
    errors="ignore"
)


# ==========================================
# 5. IDENTIFY COLUMN TYPES
# ==========================================

categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical_columns = [
    column for column in X.columns
    if column not in categorical_columns
]

groups = X["partner_id"]


# ==========================================
# 6. CREATE PARTNER-BASED HOLDOUT SPLIT
# ==========================================

print("\n========== CREATING DATA SPLIT ==========")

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

print("Training samples:", len(X_train))
print("Validation samples:", len(X_valid))

print("Training fraud cases:", int(y_train.sum()))
print("Validation fraud cases:", int(y_valid.sum()))

# Check partner separation
train_partners = set(X_train["partner_id"])
valid_partners = set(X_valid["partner_id"])

print(
    "Common partners:",
    len(train_partners.intersection(valid_partners))
)


# ==========================================
# 7. CREATE PREPROCESSING PIPELINE
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=5
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


# ==========================================
# 8. CREATE RANDOM FOREST PIPELINE
# ==========================================

pipeline = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ))
])


# ==========================================
# 9. DEFINE HYPERPARAMETER SEARCH SPACE
# ==========================================

param_distributions = {

    "classifier__n_estimators": [
        300, 500, 700
    ],

    "classifier__max_depth": [
        None, 10, 20, 30
    ],

    "classifier__min_samples_split": [
        2, 5, 10
    ],

    "classifier__min_samples_leaf": [
        1, 2, 4
    ],

    "classifier__max_features": [
        "sqrt", "log2", 0.5
    ],

    "classifier__class_weight": [
        "balanced",
        "balanced_subsample"
    ]
}


# ==========================================
# 10. GROUP CROSS-VALIDATION
# ==========================================

group_cv = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)


# ==========================================
# 11. RANDOMIZED SEARCH
# ==========================================

print("\n========== HYPERPARAMETER TUNING ==========")

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=20,
    scoring="average_precision",
    cv=group_cv,
    random_state=42,
    n_jobs=-1,
    verbose=2,
    refit=True,
    error_score="raise"
)

search.fit(
    X_train,
    y_train,
    groups=X_train["partner_id"]
)


# ==========================================
# 12. DISPLAY BEST PARAMETERS
# ==========================================

print("\n========== BEST MODEL PARAMETERS ==========")

print("Best cross-validation PR-AUC:")
print(round(search.best_score_, 4))

print("\nBest parameters:")

for parameter, value in search.best_params_.items():
    print(parameter, ":", value)


# ==========================================
# 13. EVALUATE ON UNTOUCHED VALIDATION DATA
# ==========================================

print("\n========== FINAL VALIDATION ==========")

best_model = search.best_estimator_

y_scores = best_model.predict_proba(X_valid)[:, 1]

pr_auc = average_precision_score(
    y_valid,
    y_scores
)

print("Validation PR-AUC:", round(pr_auc, 4))


# ==========================================
# 14. THRESHOLD COMPARISON
# ==========================================

print("\n========== THRESHOLD COMPARISON ==========")

print(
    "Threshold | Flagged | Precision | Recall | F1 Score"
)

for threshold in [
    0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50
]:

    predictions = (
        y_scores >= threshold
    ).astype(int)

    precision = precision_score(
        y_valid,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_valid,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_valid,
        predictions,
        zero_division=0
    )

    print(
        f"{threshold:9.2f} | "
        f"{predictions.sum():7d} | "
        f"{precision:9.3f} | "
        f"{recall:6.3f} | "
        f"{f1:8.3f}"
    )


# ==========================================
# 15. SAVE BEST MODEL
# ==========================================

import joblib

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

joblib.dump(
    best_model,
    "models/best_random_forest.pkl"
)

print("\nBest model saved:")
print("models/best_random_forest.pkl")


# ==========================================
# 16. SAVE SEARCH RESULTS
# ==========================================

search_results = pd.DataFrame(
    search.cv_results_
)

search_results = search_results.sort_values(
    by="mean_test_score",
    ascending=False
)

search_results.to_csv(
    "reports/hyperparameter_results.csv",
    index=False
)

print("\nTuning results saved:")
print("reports/hyperparameter_results.csv")


# ==========================================
# 17. COMPLETED
# ==========================================

print("\n========== TUNING COMPLETED ==========")

print("Partner-based validation: SUCCESS")
print("Hyperparameter tuning: SUCCESS")
print("Best model selection: SUCCESS")
print("Model saving: SUCCESS")
