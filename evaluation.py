import pandas as pd
import matplotlib.pyplot as plt

# Load experimental results
baseline = pd.read_csv("results/baseline_results.csv")
selectkbest = pd.read_csv("results/selectkbest_results.csv")
rfe = pd.read_csv("results/rfe_results.csv")

# Combine all results
results = pd.concat(
    [baseline, selectkbest, rfe],
    ignore_index=True
)

print("All results loaded successfully")

# Check experimental results
print("\nBaseline experiments:", len(baseline))
print("SelectKBest experiments:", len(selectkbest))
print("RFE experiments:", len(rfe))
print("Total experiments:", len(results))

duplicates = results.duplicated(
    subset=["Dataset", "Model", "Method", "Features"]
).sum()

print("Duplicate experiments:", duplicates)

if len(results) != 28 or duplicates != 0:
    raise ValueError("Please check the experimental results")

# Save combined results
results.to_csv("results/final_results.csv", index=False)

# Display performance results
columns = [
    "Dataset", "Model", "Method", "Features",
    "Precision", "Recall", "F1", "ROC_AUC", "AP"
]

print("\nFinal Performance Results:")
print(results[columns].round(4).to_string(index=False))

# Identify best configurations by F1-score
print("\nBest Configurations by F1-score:")

for dataset in ["KC1", "CM1"]:
    for model in ["Logistic Regression", "Random Forest"]:

        subset = results[
            (results["Dataset"] == dataset) &
            (results["Model"] == model)
        ]

        best = subset.loc[subset["F1"].idxmax()]

        print("\nDataset:", dataset)
        print("Model:", model)
        print("Best Method:", best["Method"])
        print("Features:", best["Features"])
        print("F1-score:", round(best["F1"], 4))
        print("ROC-AUC:", round(best["ROC_AUC"], 4))
        print("AP:", round(best["AP"], 4))

# Create performance comparison graphs
metrics = ["F1", "ROC_AUC", "AP"]

for dataset in ["KC1", "CM1"]:
    for metric in metrics:

        subset = results[results["Dataset"] == dataset].copy()

        subset["Configuration"] = (
            subset["Method"] + " (" +
            subset["Features"].astype(str) + ")"
        )

        comparison = subset.pivot(
            index="Configuration",
            columns="Model",
            values=metric
        )

        comparison = comparison.reindex([
            "Baseline (21)",
            "SelectKBest (5)",
            "SelectKBest (10)",
            "SelectKBest (15)",
            "RFE (5)",
            "RFE (10)",
            "RFE (15)"
        ])

        comparison.plot(
            kind="bar",
            figsize=(10, 5)
        )

        plt.title(dataset + " - " + metric + " Comparison")
        plt.xlabel("Feature Selection Configuration")
        plt.ylabel(metric)
        plt.ylim(0, 1)
        plt.xticks(rotation=30)
        plt.tight_layout()

        plt.savefig(
            "results/" + dataset + "_" + metric + ".png",
            dpi=300
        )

        plt.close()

print("\nFinal results saved successfully")
print("Performance graphs created successfully")
print("Evaluation completed successfully")