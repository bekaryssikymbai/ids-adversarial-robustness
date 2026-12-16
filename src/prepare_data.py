
from pathlib import Path
import pandas as pd
import numpy as np
import yaml

from sklearn.model_selection import train_test_split


def main():
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    raw_dir = Path(config["dataset"]["raw_dir"])
    output = Path(config["dataset"]["processed_path"])
    sample_size = config["dataset"]["sample_size"]

    files = sorted(raw_dir.rglob("*.csv"))

    if not files:
        raise FileNotFoundError("No CSV files found")

    print(f"Found {len(files)} CSV files")

    frames = []
    rng = np.random.default_rng(42)

    total_rows = 0
    valid_rows = 0

    metadata = [
        "Flow ID",
        "Source IP",
        "Destination IP",
        "Timestamp",
        "Source Port",
        "Destination Port",
        "Protocol",
        "Src IP",
        "Dst IP",
        "Src Port",
        "Dst Port"
    ]

    for file in files:
        print(f"Processing: {file.name}", flush=True)

        for chunk in pd.read_csv(
            file,
            chunksize=25000,
            low_memory=False,
            encoding="latin1"
        ):
            total_rows += len(chunk)

            chunk.columns = chunk.columns.str.strip()

            if "Label" not in chunk.columns:
                raise ValueError("Label column missing")

            chunk = chunk.dropna(subset=["Label"])

            labels = chunk.pop("Label")

            chunk = chunk.drop(
                columns=metadata,
                errors="ignore"
            )

            chunk = chunk.apply(
                pd.to_numeric,
                errors="coerce"
            )

            chunk["Label"] = (
                labels.str.strip().str.upper()
                != "BENIGN"
            ).astype(int)

            chunk = chunk.replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            chunk = chunk.drop_duplicates()

            valid_rows += len(chunk)

            if not chunk.empty:
                sample = chunk.sample(
                    frac=0.10,
                    random_state=int(
                        rng.integers(0, 1000000)
                    )
                )

                frames.append(sample)

    if not frames:
        raise ValueError(
            "No valid rows after cleaning"
        )

    data = pd.concat(frames, ignore_index=True)

    data = data.dropna().drop_duplicates()

    if data["Label"].nunique() != 2:
        raise ValueError("Both classes are required")

    if len(data) > sample_size:
        data, _ = train_test_split(
            data,
            train_size=sample_size,
            stratify=data["Label"],
            random_state=42
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(output, index=False)

    print("\nTotal raw rows:", total_rows)
    print("Valid rows:", valid_rows)
    print("Final dataset shape:", data.shape)

    print("\nClass distribution:")
    print(data["Label"].value_counts())

    print(f"\nSaved to: {output}")
    print("DATA PREPARATION COMPLETE")


if __name__ == "__main__":
    main()
