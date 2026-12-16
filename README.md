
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

Experimental validation is in progress.
Final results will be reported after execution
and verification of the benchmark pipeline.

## Limitations

- CPU-only experimental environment
- Limited computational resources (8 GB RAM)
- Evaluation on a subset of CIC-IDS2017
- Feature-space evaluation does not establish
  real-world packet-level evasion

## Project Status

Under revision for the final examination.
The current benchmark evaluates clean-data performance.
Full robustness evaluation is not yet completed.

## License

See LICENSE.
