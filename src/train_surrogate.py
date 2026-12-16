
import pandas as pd
import yaml

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score
)


def main():
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data = pd.read_csv(
        config["dataset"]["processed_path"]
    )

    X = data.drop(columns=["Label"])
    y = data["Label"]

    X_train, X_temp, y_train, y_temp = (
        train_test_split(
            X, y,
            test_size=0.30,
            stratify=y,
            random_state=42
        )
    )

    X_val, X_test, y_val, y_test = (
        train_test_split(
            X_temp, y_temp,
            test_size=0.50,
            stratify=y_temp,
            random_state=42
        )
    )

    scaler = MinMaxScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=100,
        early_stopping=True,
        random_state=42,
        verbose=True
    )

    print("Training MLP model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    print("\nMLP Validation Results")

    print("Accuracy:",
          accuracy_score(y_val, predictions))

    print("Recall:",
          recall_score(y_val, predictions))

    print("Macro F1:",
          f1_score(
              y_val,
              predictions,
              average="macro"
          ))
    results = pd.DataFrame([{
        "Model": "MLP",
        "Seed": 42,
        "Split": "Validation",
        "Accuracy": accuracy_score(y_val, predictions),
        "Recall": recall_score(y_val, predictions),
        "Macro_F1": f1_score(
            y_val, predictions, average="macro"
        )
    }])

    results.to_csv(
        "data/processed/surrogate_results.csv",
        index=False
    )
    print("\nMLP TRAINING COMPLETE")


if __name__ == "__main__":
    main()
