
# Domain Model

## Research Objective

Comparative evaluation of XGBoost and Random Forest
intrusion detection models under random feature
perturbations on CIC-IDS2017.

## Experimental Pipeline

1. CIC-IDS2017 raw CSV files
2. Data cleaning and metadata removal
3. Sampling of 100,000 records
4. Stratified 70/15/15 data split
5. MinMax normalization
6. Model training
7. Clean baseline evaluation
8. Random noise evaluation
9. Statistical analysis
10. Scientific visualization

## Dataset

- Original records: 2,830,743
- Experimental records: 100,000
- Numerical features: 76
- Benign records: 85,726
- Malicious records: 14,274

## Mathematical Definitions

### Recall

$$R = \frac{TP}{TP+FN}$$

### Precision

$$P = \frac{TP}{TP+FP}$$

### F1-score

$$F1 = 2\frac{P \cdot R}{P+R}$$

### False Positive Rate

$$FPR = \frac{FP}{FP+TN}$$

### Recall Loss

$$\Delta R = R_{clean}-R_{noise}$$

## Statistical Methodology

- 10 random seeds
- Paired Wilcoxon signed-rank test
- Holm correction
- Bootstrap 95% confidence intervals
- Significance level: 0.05

## Limitations

Random noise was applied to all test records
without clipping to the normalized range.

FGSM and PGD were not evaluated.

Feature-space sensitivity does not establish
real-world packet-level evasion.
