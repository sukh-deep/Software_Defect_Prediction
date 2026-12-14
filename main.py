import pandas as pd

kc1 = pd.read_csv("datasets/kc1.csv")
cm1 = pd.read_csv("datasets/cm1.csv")

print("Datasets loaded successfully")

print("KC1 dataset shape:", kc1.shape)
print("CM1 dataset shape:", cm1.shape)

print("\nKC1 first five rows:")
print(kc1.head())

print("\nCM1 first five rows:")
print(cm1.head())

print("\nKC1 Dataset Information:")
kc1.info()

print("\nCM1 Dataset Information:")
cm1.info()

print("\nKC1 Missing Values:")
print(kc1.isnull().sum())

print("\nCM1 Missing Values:")
print(cm1.isnull().sum())

print("\nDuplicate Records:")

print("KC1 duplicates:", kc1.duplicated().sum())
print("CM1 duplicates:", cm1.duplicated().sum())

print("\nKC1 Class Distribution:")
print(kc1["defects"].value_counts())

print("\nCM1 Class Distribution:")
print(cm1["defects"].value_counts())

print("\nKC1 Class Percentage:")
print(kc1["defects"].value_counts(normalize=True) * 100)

print("\nCM1 Class Percentage:")
print(cm1["defects"].value_counts(normalize=True) * 100)



import matplotlib.pyplot as plt
import os

os.makedirs("results", exist_ok=True)


# Generate class distribution graph
kc1_counts = kc1["defects"].value_counts()
cm1_counts = cm1["defects"].value_counts()

plt.figure(figsize=(8, 5))

plt.bar(
    ["KC1 Non-defective", "KC1 Defective",
     "CM1 Non-defective", "CM1 Defective"],
    [kc1_counts[False], kc1_counts[True],
     cm1_counts[False], cm1_counts[True]],
    color=["steelblue", "orange", "steelblue", "orange"]
)

plt.title("Class Distribution of KC1 and CM1")
plt.xlabel("Dataset and Class")
plt.ylabel("Number of Records")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("results/class_distribution.png", dpi=300)
plt.show()

# Generate duplicate records graph
kc1_duplicates = kc1.duplicated().sum()
cm1_duplicates = cm1.duplicated().sum()

plt.figure(figsize=(7, 5))

plt.bar(
    ["KC1", "CM1"],
    [kc1_duplicates, cm1_duplicates],
    color=["steelblue", "orange"]
)

plt.title("Duplicate Records in KC1 and CM1")
plt.xlabel("Dataset")
plt.ylabel("Number of Duplicate Records")
plt.tight_layout()

plt.savefig("results/duplicate_records.png", dpi=300)
plt.show()



# Check conflicting labels
print("\nConflicting Labels:")

kc1_features = kc1.columns.drop("defects").tolist()
cm1_features = cm1.columns.drop("defects").tolist()

kc1_conflicts = kc1.groupby(kc1_features)["defects"].nunique()
cm1_conflicts = cm1.groupby(cm1_features)["defects"].nunique()

print("KC1 conflicting groups:", (kc1_conflicts > 1).sum())
print("CM1 conflicting groups:", (cm1_conflicts > 1).sum())




# Remove exact duplicate records

kc1_clean = kc1.drop_duplicates().copy()
cm1_clean = cm1.drop_duplicates().copy()

print("\nAfter Removing Duplicates:")

print("KC1 shape:", kc1_clean.shape)
print("CM1 shape:", cm1_clean.shape)



# Identify conflicting records

kc1_conflict_mask = kc1_clean.groupby(
    kc1_features
)["defects"].transform("nunique") > 1

cm1_conflict_mask = cm1_clean.groupby(
    cm1_features
)["defects"].transform("nunique") > 1

# Remove conflicting records

kc1_clean = kc1_clean[~kc1_conflict_mask].copy()
cm1_clean = cm1_clean[~cm1_conflict_mask].copy()

print("\nAfter Removing Conflicting Records:")

print("KC1 shape:", kc1_clean.shape)
print("CM1 shape:", cm1_clean.shape)



# Check final class distribution
print("\nCleaned KC1 Class Distribution:")
print(kc1_clean["defects"].value_counts())

print("\nCleaned CM1 Class Distribution:")
print(cm1_clean["defects"].value_counts())

print("\nRemaining Duplicates:")

print("KC1:", kc1_clean.duplicated().sum())
print("CM1:", cm1_clean.duplicated().sum())


# Save cleaned datasets

kc1_clean.to_csv("datasets/kc1_cleaned.csv", index=False)
cm1_clean.to_csv("datasets/cm1_cleaned.csv", index=False)

print("\nCleaned datasets saved successfully")



# Separate input features and target variable

X_kc1 = kc1_clean.drop("defects", axis=1)
y_kc1 = kc1_clean["defects"].astype(int)

X_cm1 = cm1_clean.drop("defects", axis=1)
y_cm1 = cm1_clean["defects"].astype(int)

print("\nFeature and Target Shapes:")

print("KC1 features:", X_kc1.shape)
print("KC1 target:", y_kc1.shape)

print("CM1 features:", X_cm1.shape)
print("CM1 target:", y_cm1.shape)


from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\n5-Fold Cross-Validation configured")



from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from sklearn.metrics import make_scorer, precision_score
from sklearn.metrics import recall_score, f1_score