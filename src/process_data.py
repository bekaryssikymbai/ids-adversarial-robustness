
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path("data/processed/experiment_results.csv")
OUTPUT = Path("data/processed/metrics_summary.csv")


def bootstrap_ci(values, iterations=2000):
    values = np.asarray(values, dtype=float)

    if len(values) < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(42)

    samples = rng.choice(
        values,
        size=(iterations, len(values)),
        replace=True
    )

    means = samples.mean(axis=1)

    return np.percentile(means, [2.5, 97.5])


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            "Run the experiments first."
        )

    data = pd.read_csv(INPUT)

    results = []

    for model, group in data.groupby("Model"):

        for metric in [
            "Recall",
            "Accuracy",
            "Macro_F1",
            "FPR"
        ]:
            values = group[metric].dropna().to_numpy()

            if len(values) == 0:
                continue

            lower, upper = bootstrap_ci(values)

            results.append({
                "Model": model,
                "Metric": metric,
                "N": len(values),
                "Mean": np.mean(values),
                "Median": np.median(values),
                "SD": np.std(values, ddof=1)
                if len(values) > 1 else np.nan,
                "CI_Lower": lower,
                "CI_Upper": upper
            })

    summary = pd.DataFrame(results)

    OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    summary.to_csv(OUTPUT, index=False)

    print(summary.to_string(index=False))
    print(f"\nSaved to {OUTPUT}")


if __name__ == "__main__":
    main()
