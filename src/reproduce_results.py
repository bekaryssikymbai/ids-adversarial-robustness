from pathlib import Path
import subprocess
import sys

import pandas as pd

folder = Path("data/processed")

clean = pd.read_csv(folder / "clean_results_10seeds.csv")
noise = pd.read_csv(folder / "noise_results.csv")
resources = pd.read_csv(folder / "resource_results.csv")

assert len(clean) == 20, "Expected 20 clean results"
assert len(noise) == 80, "Expected 80 noise results"
assert len(resources) == 20, "Expected 20 resource results"

combined = pd.concat(
    [clean, noise],
    ignore_index=True
)

assert not combined.duplicated(
    subset=["Seed", "Model", "Condition", "Epsilon"]
).any(), "Duplicate results found"

combined.to_csv(
    folder / "combined_results.csv",
    index=False
)

metrics = [
    "Training_Time_sec",
    "Mean_Latency_ms",
    "P95_Latency_ms",
    "Peak_RAM_MiB"
]

summary = resources.groupby("Model")[metrics].agg(
    ["mean", "std"]
)

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary.to_csv(folder / "resource_summary.csv")

scripts = [
    "src/statistical_tests.py",
    "src/plot_robustness.py"
]

for script in scripts:
    subprocess.run(
        [sys.executable, script],
        check=True
    )

print("\nRESOURCE SUMMARY")
print(summary.round(4).to_string())

print("\nREPRODUCTION COMPLETE")