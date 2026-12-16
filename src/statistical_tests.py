
import numpy as np
import pandas as pd

from scipy.stats import wilcoxon

data = pd.read_csv(
    "data/processed/combined_results.csv"
)

clean = data[data["Condition"] == "Clean"]
noise = data[data["Condition"] == "Random Noise"]

results = []

for epsilon in sorted(noise["Epsilon"].unique()):

    subset = noise[noise["Epsilon"] == epsilon]

    paired = subset.merge(
        clean[["Seed", "Model", "Recall"]],
        on=["Seed", "Model"],
        suffixes=("_noise", "_clean"),
        validate="one_to_one"
    )

    paired["Recall_Loss"] = (
        paired["Recall_clean"]
        - paired["Recall_noise"]
    )

    table = paired.pivot(
        index="Seed",
        columns="Model",
        values="Recall_Loss"
    ).dropna()

    if len(table) != 10:
        raise ValueError("Expected 10 paired seeds")

    xgb = table["XGBoost"]
    rf = table["Random Forest"]

    difference = (xgb - rf).to_numpy()

    if np.all(difference == 0):
        p_value = 1.0
    else:
        _, p_value = wilcoxon(xgb, rf)

    rng = np.random.default_rng(42)

    samples = rng.choice(
        difference,
        size=(2000, len(difference)),
        replace=True
    )

    lower, upper = np.percentile(
        samples.mean(axis=1), [2.5, 97.5]
    )

    results.append({
        "Epsilon": epsilon,
        "XGB_Recall_Loss": xgb.mean(),
        "RF_Recall_Loss": rf.mean(),
        "Mean_Difference": difference.mean(),
        "CI_Lower": lower,
        "CI_Upper": upper,
        "P_Value": p_value
    })

report = pd.DataFrame(results)

p = report["P_Value"].to_numpy()
order = np.argsort(p)

adjusted = np.empty(len(p))

adjusted[order] = np.minimum(
    1,
    np.maximum.accumulate(
        p[order] * (len(p) - np.arange(len(p)))
    )
)

report["Holm_P_Value"] = adjusted
report["Significant"] = adjusted < 0.05

report.to_csv(
    "data/processed/statistical_tests.csv",
    index=False
)

print(report.round(6).to_string(index=False))
print("\nSTATISTICAL ANALYSIS COMPLETE")
