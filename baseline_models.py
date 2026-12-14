import pandas as pd

# Load cleaned datasets

kc1 = pd.read_csv("datasets/kc1_cleaned.csv")
cm1 = pd.read_csv("datasets/cm1_cleaned.csv")

# Separate features and target

X_kc1 = kc1.drop("defects", axis=1)
y_kc1 = kc1["defects"].astype(int)

X_cm1 = cm1.drop("defects", axis=1)
y_cm1 = cm1["defects"].astype(int)

print("Cleaned datasets loaded successfully")

print("KC1 features:", X_kc1.shape)
print("CM1 features:", X_cm1.shape)


from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("5-Fold Cross-Validation configured")


# Import machine learning libraries
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from sklearn.metrics import make_scorer
from sklearn.metrics import precision_score, recall_score, f1_score



# Define evaluation metrics
scoring = {
    "Precision": make_scorer(precision_score, zero_division=0),
    "Recall": make_scorer(recall_score, zero_division=0),
    "F1": make_scorer(f1_score, zero_division=0),
    "ROC_AUC": "roc_auc",
    "AP": "average_precision"
}

# Create Logistic Regression model
lr_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Create Random Forest model

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


baseline_results = []

def evaluate_model(model, X, y, dataset_name, model_name):

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        error_score="raise"
    )

    print("\nDataset:", dataset_name)
    print("Model:", model_name)

    result = {
        "Dataset": dataset_name,
        "Model": model_name,
        "Method": "Baseline",
        "Features": X.shape[1]
    }

    for metric in scoring:
        values = scores["test_" + metric]

        print(
            metric,
            "Mean:", round(values.mean(), 4),
            "SD:", round(values.std(), 4)
        )

        result[metric] = values.mean()
        result[metric + "_SD"] = values.std()

    baseline_results.append(result)


# Logistic Regression experiments

evaluate_model(
    lr_model, X_kc1, y_kc1,
    "KC1", "Logistic Regression"
)

evaluate_model(
    lr_model, X_cm1, y_cm1,
    "CM1", "Logistic Regression"
)

# Random Forest experiments

evaluate_model(
    rf_model, X_kc1, y_kc1,
    "KC1", "Random Forest"
)

evaluate_model(
    rf_model, X_cm1, y_cm1,
    "CM1", "Random Forest"
)

print("\nBaseline experiments completed successfully")


# Save baseline results

import os

os.makedirs("results", exist_ok=True)

baseline_df = pd.DataFrame(baseline_results)

baseline_df.to_csv(
    "results/baseline_results.csv",
    index=False
)

print("\nBaseline results saved successfully")