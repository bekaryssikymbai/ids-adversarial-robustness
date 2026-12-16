
# Adversarial Robustness of Network Intrusion Detection Systems

## Author
Bekarys Sikymbay
Narxoz University
Course: Research Methods
Track: Cybersecurity

## Research Objective

This project investigates the robustness of XGBoost
and Random Forest intrusion detection models using
the CIC-IDS2017 dataset.

## Research Questions

- RQ1: What is the clean-data detection performance
  of XGBoost and Random Forest?
- RQ2: How sensitive are the models to input
  perturbations compared with random noise?
- RQ3: Which model demonstrates greater robustness?

## Dataset

CIC-IDS2017
Canadian Institute for Cybersecurity

https://www.unb.ca/cic/datasets/ids-2017.html

Download MachineLearningCSV.zip and extract
the CSV files into data/raw/.

## Methodology

- Binary classification
- Stratified sampling
- 70/15/15 train-validation-test split
- MinMax normalization fitted on training data
- XGBoost and Random Forest
- 10 random seeds

## Evaluation Metrics

- Malicious-class Recall (primary metric)
- Accuracy
- Macro F1-score
- False Positive Rate
- Inference Latency

## Installation

Python 3.11 is recommended.

```bash
python -m pip install -r requirements.txt
```

## Reproduction

Run from the repository root:

```bash
python src/prepare_data.py
python src/benchmark.py
python src/process_data.py
python src/visualize.py
```


## Results

The experiments were conducted on 100,000 records
from CIC-IDS2017 using 10 random seeds.

### Clean Baseline

| Model | Accuracy | Recall | Macro F1 | FPR |
|---|---:|---:|---:|---:|
| XGBoost | 0.998453 | 0.992714 | 0.996835 | 0.000591 |
| Random Forest | 0.994360 | 0.963662 | 0.988314 | 0.000529 |

### Random Noise Evaluation

| Epsilon | XGBoost Recall | Random Forest Recall |
|---|---:|---:|
| 0.00 | 0.992714 | 0.963662 |
| 0.01 | 0.032368 | 0.241850 |
| 0.05 | 0.029659 | 0.184026 |
| 0.10 | 0.026203 | 0.142410 |
| 0.20 | 0.021952 | 0.087109 |

![Robustness Comparison](reports/figures/robustness_comparison.png)

### Statistical Analysis

- Paired Wilcoxon signed-rank test
- Holm correction for multiple comparisons
- Bootstrap 95% confidence intervals
- Significance level: 0.05
- Adjusted p-value: 0.0078125

Random Forest exhibited a smaller recall loss
under the evaluated random feature perturbations.

### Experimental Limitations

Random noise was applied to all test records
without clipping to the normalized feature range.
The results represent feature-space sensitivity,
not real-world network attack effectiveness.

FGSM and PGD experiments were not completed.


## Surrogate MLP Validation

The MLP classifier was trained using random seed 42.

Architecture:
- Input features: 76
- Hidden layers: 64 and 32 neurons
- Activation: ReLU
- Optimizer: Adam
- Early stopping: enabled

Validation results:

| Metric | Value |
|---|---:|
| Accuracy | 0.987467 |
| Recall | 0.933676 |
| Macro F1 | 0.973903 |

The surrogate model was successfully validated.
FGSM and PGD transfer experiments remain incomplete.


## License

See LICENSE.
