import sys
import time
import json
import subprocess
import os

import numpy as np
import pandas as pd
import psutil
import yaml

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier


def benchmark(seed, model_name):

    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data = pd.read_csv(
        config["dataset"]["processed_path"]
    )

    X = data.drop(columns=["Label"])
    y = data["Label"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        stratify=y,
        random_state=seed
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=seed
    )

    scaler = MinMaxScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    if model_name == "XGBoost":
        model = XGBClassifier(
            **config["models"]["xgboost"],
            random_state=seed
        )
    else:
        model = RandomForestClassifier(
            **config["models"]["random_forest"],
            random_state=seed
        )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    # Warm-up
    for i in range(10):
        model.predict(X_test[i:i + 1])

    rng = np.random.default_rng(seed)

    indices = rng.choice(
        len(X_test),
        size=500,
        replace=False
    )

    latencies = []

    for i in indices:

        start = time.perf_counter_ns()

        model.predict(X_test[i:i + 1])

        elapsed = time.perf_counter_ns() - start

        latencies.append(elapsed / 1_000_000)

    process = psutil.Process(os.getpid())

    memory = process.memory_info()

    peak_ram = getattr(memory, "peak_wset", None)

    if peak_ram is None:
        raise RuntimeError(
            "Windows peak working set unavailable"
        )

    return {
        "Seed": seed,
        "Model": model_name,
        "Training_Time_sec": training_time,
        "Mean_Latency_ms": float(np.mean(latencies)),
        "P95_Latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "Peak_RAM_MiB": peak_ram / (1024 ** 2),
        "Inference_Count": 500
    }


if __name__ == "__main__":

    if len(sys.argv) == 3:

        result = benchmark(
            int(sys.argv[1]),
            sys.argv[2]
        )

        print(json.dumps(result))

    else:

        results = []

        for seed in range(10):

            for model in ["XGBoost", "Random Forest"]:

                print(
                    f"Seed {seed} | {model}",
                    flush=True
                )

                output = subprocess.check_output(
                    [
                        sys.executable,
                        __file__,
                        str(seed),
                        model
                    ],
                    text=True
                )

                result = json.loads(
                    output.strip().splitlines()[-1]
                )

                results.append(result)

                pd.DataFrame(results).to_csv(
                    "data/processed/resource_results.csv",
                    index=False
                )

                print(result, flush=True)

        report = pd.DataFrame(results)

        print("\nSUMMARY")

        print(
            report.groupby("Model")[
                [
                    "Training_Time_sec",
                    "Mean_Latency_ms",
                    "P95_Latency_ms",
                    "Peak_RAM_MiB"
                ]
            ].mean()
        )

        print("\nRESOURCE BENCHMARK COMPLETE")