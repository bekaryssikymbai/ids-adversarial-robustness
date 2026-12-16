
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv(
    "data/processed/combined_results.csv"
)

output = Path("reports/figures")
output.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

plt.figure(figsize=(7, 4.5))

sns.lineplot(
    data=data,
    x="Epsilon",
    y="Recall",
    hue="Model",
    style="Model",
    markers=True,
    dashes=True,
    errorbar=("ci", 95),
    n_boot=2000,
    seed=42,
    palette="colorblind"
)

plt.xlabel("Random Noise Budget (Epsilon)")
plt.ylabel("Malicious-class Recall")
plt.title("Model Robustness under Random Noise")
plt.ylim(0, 1.05)
plt.xticks([0, 0.01, 0.05, 0.1, 0.2])
plt.legend(title="Model")
plt.tight_layout()

plt.savefig(
    output / "robustness_comparison.png",
    dpi=300
)

plt.savefig(
    output / "robustness_comparison.pdf"
)

plt.close()

print("ROBUSTNESS FIGURE COMPLETE")
