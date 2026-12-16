
from pathlib import Path

import numpy as np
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


def evaluate(model, X, y, seed, name, epsilon):
    predictions = model.predict(X)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "Seed": seed,
        "Model": name,
        "Condition": "Random Noise",
        "Epsilon": epsilon,
        "Accuracy": accuracy_score(y, predictions),
        "Recall": recall_score(y, predictions),
        "Macro_F1": f1_score(
            y, predictions, average="macro"
        ),
        "FPR": fp / (fp + tn)
    }


def main():
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data = pd.read_csv(
        config["dataset"]["processed_path"]
    )

    X = data.drop(columns=["Label"])
    y = data["Label"]

    results = []

    for seed in config["experiment"]["seeds"]:
        print(f"\nRunning seed {seed}", flush=True)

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

        for model in models.values():
            model.fit(X_train, y_train)

        rng = np.random.default_rng(seed)

        for epsilon in config["robustness"]["epsilon_values"]:

            noise = rng.uniform(
                -epsilon,
                epsilon,
                size=X_test.shape
            )

            X_noisy = X_test + noise

            for name, model in models.items():
                result = evaluate(
                    model,
                    X_noisy,
                    y_test,
                    seed,
                    name,
                    epsilon
                )

                results.append(result)
                print(result, flush=True)

    output = Path(
        "data/processed/noise_results.csv"
    )

    pd.DataFrame(results).to_csv(
        output, index=False
    )

    print(f"\nResults saved to {output}")
    print("ROBUSTNESS EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
