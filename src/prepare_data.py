
from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

RANDOM_SEED = 42
SAMPLE_SIZE = 100000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    files = sorted(RAW_DIR.rglob("*.csv"))

    if not files:
        print("ERROR: No CSV files found in data/raw")
        return

    print(f"Found {len(files)} CSV files")

    frames = []

    for file in files:
        print(f"Processing: {file.name}")

        for df in pd.read_csv(
            file, chunksize=50000, low_memory=False
        ):
            df.columns = df.columns.str.strip()

            if "Label" not in df.columns:
                raise ValueError(f"Missing Label: {file.name}")

            df["Label"] = (
                df["Label"].astype(str).str.strip()
            )

            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.dropna()

            frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    del frames

    data = data.drop_duplicates()

    print("Original class distribution:")
    print(data["Label"].value_counts())

    data["Label"] = (
        data["Label"].str.upper() != "BENIGN"
    ).astype(int)

    if len(data) > SAMPLE_SIZE:
        from sklearn.model_selection import train_test_split

        data, _ = train_test_split(
            data,
            train_size=SAMPLE_SIZE,
            stratify=data["Label"],
            random_state=RANDOM_SEED
        )

    output = OUTPUT_DIR / "dataset.csv"
    data.to_csv(output, index=False)

    print("\nFinal dataset shape:", data.shape)
    print("\nClass distribution:")
    print(data["Label"].value_counts())
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
