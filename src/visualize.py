
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT = Path("reports/figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
sns.set_palette("colorblind")


def save_figure(name):
    plt.tight_layout()
    plt.savefig(OUTPUT / f"{name}.png", dpi=300)
    plt.savefig(OUTPUT / f"{name}.pdf")
    plt.close()


def main():
    data = pd.read_csv(
        "data/processed/experiment_results.csv"
    )

    metrics = [
        ("Recall", "Malicious-class Recall"),
        ("Macro_F1", "Macro F1-score"),
        ("Accuracy", "Accuracy"),
        ("FPR", "False Positive Rate")
    ]

    for metric, label in metrics:
        plt.figure(figsize=(7, 5))

        sns.boxplot(
            data=data,
            x="Model",
            y=metric
        )

        plt.xlabel("Model")
        plt.ylabel(label)
        plt.title(f"{label} by Model")

        save_figure(metric.lower())

    print("Scientific figures saved successfully.")


if __name__ == "__main__":
    main()
