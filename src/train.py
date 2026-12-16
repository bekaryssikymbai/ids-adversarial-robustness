
from pathlib import Path

import pandas as pd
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
    data = pd.read_csv("data/processed/dataset.csv")

    X = data.drop(columns=["Label"])
    y = data["Label"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30,
        random_state=42, stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50,
        random_state=42, stratify=y_temp
    )

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=2
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=2
        )
    }

    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        result = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Recall": recall_score(y_test, predictions),
            "Macro_F1": f1_score(
                y_test, predictions, average="macro"
            ),
            "FPR": fp / (fp + tn)
        }

        results.append(result)
        print(result)

    output = Path("data/processed/clean_baseline.csv")
    pd.DataFrame(results).to_csv(output, index=False)

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
