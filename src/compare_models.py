
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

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

df = pd.read_csv("data/train_prepared.csv")

df = add_features(df)

y = df["is_fraud"]


# ==========================================
# 2. PREPARE FEATURES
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
# 3. IDENTIFY COLUMN TYPES
# ==========================================

categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical_columns = [
    col for col in X.columns
    if col not in categorical_columns
]


# ==========================================
# 4. PARTNER-BASED SPLIT
# ==========================================

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_index, valid_index = next(
    splitter.split(X, y, groups=X["partner_id"])
)

X_train = X.iloc[train_index].copy()
X_valid = X.iloc[valid_index].copy()

y_train = y.iloc[train_index].copy()
y_valid = y.iloc[valid_index].copy()


print("Training samples:", len(X_train))
print("Validation samples:", len(X_valid))
print("Training fraud cases:", int(y_train.sum()))
print("Validation fraud cases:", int(y_valid.sum()))


# ==========================================
# 5. CREATE MODELS
# ==========================================

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        class_weight="balanced",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )
}


# ==========================================
# 6. TRAIN AND EVALUATE
# ==========================================

results = []

for model_name, classifier in models.items():

    print("\nTraining:", model_name)

    if model_name == "Logistic Regression":

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

    else:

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

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_valid)[:, 1]

    # Evaluate at a common threshold
    predictions = (probabilities >= 0.10).astype(int)

    precision = precision_score(
        y_valid, predictions, zero_division=0
    )

    recall = recall_score(
        y_valid, predictions, zero_division=0
    )

    f1 = f1_score(
        y_valid, predictions, zero_division=0
    )

    pr_auc = average_precision_score(
        y_valid, probabilities
    )

    results.append({
        "Model": model_name,
        "PR-AUC": pr_auc,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Fraud Flagged": int(predictions.sum())
    })

    print("PR-AUC:", round(pr_auc, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))


# ==========================================
# 7. COMPARE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="PR-AUC",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nResults saved to reports/model_comparison.csv")

print("\nMODEL COMPARISON COMPLETED!")
