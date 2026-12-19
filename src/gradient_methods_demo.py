import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import FastGradientMethod
from art.attacks.evasion import ProjectedGradientDescent

torch.manual_seed(42)
torch.set_num_threads(2)
np.random.seed(42)

X, y = load_digits(return_X_y=True)

X = X.astype(np.float32) / 16.0
y = y.astype(np.int64)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = nn.Sequential(
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 10)
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

classifier = PyTorchClassifier(
    model=model,
    loss=nn.CrossEntropyLoss(),
    optimizer=optimizer,
    input_shape=(64,),
    nb_classes=10,
    clip_values=(0.0, 1.0),
    device_type="cpu"
)

classifier.fit(
    X_train,
    np.eye(10, dtype=np.float32)[y_train],
    batch_size=64,
    nb_epochs=30
)

results = []

def evaluate(name, epsilon, samples):
    predictions = classifier.predict(samples).argmax(axis=1)

    results.append({
        "Method": name,
        "Epsilon": epsilon,
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro_F1": f1_score(
            y_test, predictions, average="macro"
        )
    })

evaluate("Clean", 0.0, X_test)

rng = np.random.default_rng(42)

for eps in [0.01, 0.05, 0.10, 0.20]:

    print(f"Testing epsilon = {eps}")

    noise = rng.uniform(
        -eps, eps, X_test.shape
    )

    noisy = np.clip(
        X_test + noise, 0, 1
    ).astype(np.float32)

    evaluate("Random Noise", eps, noisy)

    fgsm = FastGradientMethod(
        estimator=classifier,
        eps=eps,
        eps_step=eps
    )

    fgsm_samples = fgsm.generate(x=X_test)

    evaluate("FGSM", eps, fgsm_samples)

    pgd = ProjectedGradientDescent(
        estimator=classifier,
        eps=eps,
        eps_step=eps / 4,
        max_iter=10,
        verbose=False
    )

    pgd_samples = pgd.generate(x=X_test)

    evaluate("PGD", eps, pgd_samples)

report = pd.DataFrame(results)

report.to_csv(
    "data/processed/gradient_methods_demo.csv",
    index=False
)

print(report.to_string(index=False))
print("\nEXPERIMENT COMPLETE")