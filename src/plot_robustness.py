from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv(
    "data/processed/combined_results.csv"
)

output = Path("reports/figures")
output.mkdir(parents=True, exist_ok=True)

epsilons = [0, 0.01, 0.05, 0.10, 0.20]
labels = ["Clean", "0.01", "0.05", "0.10", "0.20"]

positions = np.arange(len(epsilons))

models = {
    "XGBoost": ("#0072B2", "o", "-"),
    "Random Forest": ("#D55E00", "s", "--")
}

plt.rcParams.update({
    "font.size": 9
})

fig, ax = plt.subplots(figsize=(4.2, 2.8))

for model, (color, marker, style) in models.items():

    means = []
    lower_errors = []
    upper_errors = []

    for epsilon in epsilons:

        values = data.loc[
            (data["Model"] == model)
            & np.isclose(data["Epsilon"], epsilon),
            "Recall"
        ].to_numpy() * 100

        rng = np.random.default_rng(42)

        samples = rng.choice(
            values,
            size=(2000, len(values)),
            replace=True
        )

        mean = values.mean()

        low, high = np.percentile(
            samples.mean(axis=1),
            [2.5, 97.5]
        )

        means.append(mean)
        lower_errors.append(mean - low)
        upper_errors.append(high - mean)

    ax.errorbar(
        positions,
        means,
        yerr=[lower_errors, upper_errors],
        label=model,
        color=color,
        marker=marker,
        linestyle=style,
        capsize=3,
        linewidth=1.5
    )

ax.set_xticks(positions, labels)
ax.set_xlabel("Random noise budget (categorical)")
ax.set_ylabel("Malicious-class recall (%)")

ax.set_ylim(0, 105)
ax.set_yticks([0, 25, 50, 75, 100])

ax.grid(axis="y", alpha=0.25)
ax.legend(loc="upper right")

fig.tight_layout()

fig.savefig(
    output / "robustness_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    output / "robustness_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("IMPROVED FIGURE COMPLETE")