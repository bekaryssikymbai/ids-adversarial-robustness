
from pathlib import Path
import time

import pandas as pd
import yaml

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from xgboost import XGBClassifier


def main():
    with open("config.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    data = pd.read_csv(
        config["dataset"]["processed_path"]
    )

    X = data.drop(columns=["Label"])
    y = data["Label"]

    results = []

    for seed in config["experiment"]["seeds"]:

        print(f"\nRunning seed {seed}")

        X_train, X_temp, y_train, y_temp = (
            train_test_split(
                X, y,
                test_size=0.30,
                stratify=y,
                random_state=seed
            )
        )

        X_val, X_test, y_val, y_test = (
            train_test_split(
                X_temp, y_temp,
                test_size=0.50,
                stratify=y_temp,
                random_state=seed
            )
        )

        scaler = MinMaxScaler()

        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        models = {
            "XGBoost": XGBClassifier(
                **config["models"]["xgboost"],
                random_state=seed
            ),
            "Random Forest": RandomForestClassifier(
                **config["models"]["random_forest"],
                random_state=seed
            )
        }

        for name, model in models.items():

            print(f"Training {name}")

            model.fit(X_train, y_train)

            start = time.perf_counter()
            predictions = model.predict(X_test)
            elapsed = time.perf_counter() - start

            tn, fp, fn, tp = confusion_matrix(
                y_test, predictions,
                labels=[0, 1]
            ).ravel()

            result = {
                "Seed": seed,
                "Model": name,
                "Condition": "Clean",
                "Epsilon": 0.0,
                "Accuracy": accuracy_score(
                    y_test, predictions
                ),
                "Recall": recall_score(
                    y_test, predictions
                ),
                "Macro_F1": f1_score(
                    y_test, predictions,
                    average="macro"
                ),
                "FPR": fp / (fp + tn),
                "Latency_ms": (
                    elapsed * 1000 / len(X_test)
                )
            }

            results.append(result)
            print(result)

    output = Path(
        "data/processed/experiment_results.csv"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    pd.DataFrame(results).to_csv(
        output, index=False
    )

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
