from pathlib import Path
from copy import deepcopy

import pandas as pd
import numpy as np
import torch
import joblib

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, recall_score, f1_score

from gradient_model import SurrogateMLP

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(2)

data = pd.read_csv("data/processed/dataset.csv")

X = data.drop(columns=["Label"])
y = data["Label"].astype(int)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30,
    stratify=y, random_state=SEED
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    stratify=y_temp, random_state=SEED
)

scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)

y_train = torch.tensor(y_train.to_numpy(), dtype=torch.long)
y_val = torch.tensor(y_val.to_numpy(), dtype=torch.long)

loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=512,
    shuffle=True
)

model = SurrogateMLP(X_train.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

best_loss = float("inf")
best_state = None
patience = 8
wait = 0

for epoch in range(100):
    model.train()

    for features, labels in loader:
        optimizer.zero_grad()

        outputs = model(features)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

    model.eval()

    with torch.no_grad():
        val_loss = criterion(model(X_val), y_val).item()

    print(f"Epoch {epoch + 1}: Validation loss = {val_loss:.6f}")

    if val_loss < best_loss - 0.00001:
        best_loss = val_loss
        best_state = deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1

    if wait >= patience:
        print("Early stopping")
        break

model.load_state_dict(best_state)
model.eval()

with torch.no_grad():
    predictions = model(X_val).argmax(dim=1).numpy()

labels = y_val.numpy()

results = {
    "Model": "PyTorch MLP",
    "Seed": SEED,
    "Split": "Validation",
    "Accuracy": accuracy_score(labels, predictions),
    "Recall": recall_score(labels, predictions),
    "Macro_F1": f1_score(labels, predictions, average="macro")
}

output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

torch.save(
    model.state_dict(),
    output / "gradient_model_seed42.pt"
)

joblib.dump(
    scaler,
    output / "gradient_scaler_seed42.joblib"
)

pd.DataFrame([results]).to_csv(
    output / "gradient_validation.csv",
    index=False
)

print("\nVALIDATION RESULTS")

for key, value in results.items():
    print(f"{key}: {value}")

print("\nTRAINING COMPLETE")