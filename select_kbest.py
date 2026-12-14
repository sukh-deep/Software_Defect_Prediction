import pandas as pd
import os

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer
from sklearn.metrics import precision_score, recall_score, f1_score

# Load cleaned datasets
kc1 = pd.read_csv("datasets/kc1_cleaned.csv")
cm1 = pd.read_csv("datasets/cm1_cleaned.csv")

X_kc1 = kc1.drop("defects", axis=1)
y_kc1 = kc1["defects"].astype(int)

X_cm1 = cm1.drop("defects", axis=1)
y_cm1 = cm1["defects"].astype(int)

print("Cleaned datasets loaded successfully")
print("KC1 features:", X_kc1.shape)
print("CM1 features:", X_cm1.shape)

# Configure cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("5-Fold Cross-Validation configured")

# Define evaluation metrics
scoring = {
    "Precision": make_scorer(precision_score, zero_division=0),
    "Recall": make_scorer(recall_score, zero_division=0),
    "F1": make_scorer(f1_score, zero_division=0),
    "ROC_AUC": "roc_auc",
    "AP": "average_precision"
}

# Define feature subset sizes
feature_sizes = [5, 10, 15]

selectkbest_results = []

print("Feature subset sizes:", feature_sizes)


# Create evaluation function
def evaluate_model(model, X, y, dataset_name, model_name, k):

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
    print("Selected Features:", k)

    result = {
        "Dataset": dataset_name,
        "Model": model_name,
        "Method": "SelectKBest",
        "Features": k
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

    selectkbest_results.append(result)


# Create and run SelectKBest models
for k in feature_sizes:

    lr_model = Pipeline([
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(f_classif, k=k)),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    rf_model = Pipeline([
        ("selector", SelectKBest(f_classif, k=k)),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    evaluate_model(
        lr_model, X_kc1, y_kc1,
        "KC1", "Logistic Regression", k
    )

    evaluate_model(
        lr_model, X_cm1, y_cm1,
        "CM1", "Logistic Regression", k
    )

    evaluate_model(
        rf_model, X_kc1, y_kc1,
        "KC1", "Random Forest", k
    )

    evaluate_model(
        rf_model, X_cm1, y_cm1,
        "CM1", "Random Forest", k
    )


# Save SelectKBest results
os.makedirs("results", exist_ok=True)

selectkbest_df = pd.DataFrame(selectkbest_results)

selectkbest_df.to_csv(
    "results/selectkbest_results.csv",
    index=False
)

print("\nTotal experiments:", len(selectkbest_results))
print("SelectKBest experiments completed successfully")
print("SelectKBest results saved successfully")