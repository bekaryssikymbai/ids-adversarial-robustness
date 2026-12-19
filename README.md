# Robustness of Tree-Based Intrusion Detection Models

## Author

Bekarys Sikymbay  
Narxoz University  
Cybersecurity — Research Methods

## Research Objective

This study evaluates the clean classification performance,
random-noise sensitivity and computational efficiency of
XGBoost and Random Forest using the CIC-IDS2017 dataset.

## Research Questions

- RQ1: What is the clean-data detection performance of
  XGBoost and Random Forest?
- RQ2: Do transferred FGSM and PGD perturbations produce
  greater recall losses than random noise?
- RQ3: Which model exhibits smaller recall losses under
  comparable gradient-based adversarial conditions?

RQ1 was experimentally addressed.
The original RQ2 and RQ3 remain unresolved.

## Dataset

CIC-IDS2017 — Canadian Institute for Cybersecurity.

Official dataset:
https://www.unb.ca/cic/datasets/ids-2017.html

The experiments used eight CSV files obtained from a
Kaggle distribution of CIC-IDS2017.

Place the CSV files inside `data/raw/`.

Experimental dataset:

- 100,000 network flows
- 76 numerical features
- 85,726 benign records
- 14,274 malicious records

Raw and full processed datasets are not included.

## Experimental Methodology

- Binary classification
- Stratified 70/15/15 split
- Training-only MinMax scaling
- Ten random seeds: 0–9
- XGBoost and Random Forest
- Four random feature-noise budgets
- Paired Wilcoxon signed-rank tests
- Holm correction
- Bootstrap confidence intervals (2,000 resamples)

## Hardware and Software

- Windows
- Intel Core i3-1220P
- 8 GB RAM
- Python 3.11.9
- PyTorch 2.16.0+cpu
- ART 1.20.1

## Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the CPU version of PyTorch and dependencies:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-windows.txt
```

## Reproduce Published Results

The repository includes saved experimental results.

Run:

```powershell
python src/reproduce_results.py
```

This command validates result counts, combines experimental
records, reproduces statistical tests, summarizes resource
measurements and regenerates the robustness figure.

## Reproduce Experiments from Data

After placing the original CSV files inside `data/raw/`,
run the following commands from the repository root:

```powershell
python src/prepare_data.py
python src/benchmark.py
Copy-Item data/processed/experiment_results.csv data/processed/clean_results_10seeds.csv -Force
python src/robustness.py
python src/resource_benchmark.py
python src/process_data.py
python src/visualize.py
python src/reproduce_results.py
```

Timing and memory measurements may vary between machines.

## Clean Classification Results

| Metric | XGBoost | Random Forest |
|---|---:|---:|
| Accuracy | 99.85% | 99.44% |
| Recall | 99.27% | 96.37% |
| Macro F1 | 99.68% | 98.83% |
| FPR | 0.0591% | 0.0529% |

## Random Noise Evaluation

Malicious-class recall:

| Epsilon | XGBoost | Random Forest |
|---|---:|---:|
| Clean | 99.27% | 96.37% |
| 0.01 | 3.24% | 24.19% |
| 0.05 | 2.97% | 18.40% |
| 0.10 | 2.62% | 14.24% |
| 0.20 | 2.20% | 8.71% |

![Robustness comparison](reports/figures/robustness_comparison.png)

Holm-adjusted p-value: 0.0078125 for all four comparisons.

## Computational Efficiency

Mean values across ten seeds:

| Metric | XGBoost | Random Forest |
|---|---:|---:|
| Training time (s) | 0.981 | 4.171 |
| Mean latency (ms) | 0.254 | 14.267 |
| Mean p95 latency (ms) | 0.299 | 19.370 |
| Peak RAM (MiB) | 374.99 | 374.60 |

Latency was measured using 500 single-record predictions
per model and seed following warm-up.

Peak RAM represents the entire benchmark process,
including libraries, preprocessing and training.

## Auxiliary MLP Validation

A PyTorch MLP was trained using seed 42.

- Validation accuracy: 98.64%
- Validation recall: 91.50%
- Validation macro F1: 97.13%

Run:

```powershell
python src/train_gradient_model.py
```

## Gradient Methods Demonstration

FGSM and PGD were demonstrated independently using
the Scikit-learn Digits educational dataset.

```powershell
python src/gradient_methods_demo.py
```

These demonstration results are not CIC-IDS2017 results
and do not demonstrate adversarial transfer to IDS models.

## Limitations

- Evaluation uses one historical intrusion detection dataset.
- Repeated experimental splits may overlap.
- Random noise was applied without clipping or realistic
  network-flow feature constraints.
- Statistical results are exploratory.
- FGSM and PGD transfer to IDS models was not evaluated.
- Exact Kaggle archive provenance requires confirmation.

## License

See LICENSE.
