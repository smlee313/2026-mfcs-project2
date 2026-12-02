# Project 2-1: Weather-Aware Energy Outlier Detection

**EL2001 — Mathematical Foundation of Computer Science**

## Overview

This project implements Gaussian Naïve Bayes from scratch to classify daily energy data as normal (0) or outlier (1). It compares average weather conditions and daily weather ranges to investigate their usefulness in energy outlier detection.

## Feature Engineering

| Set | Features | Purpose |
|---|---|---|
| F1 | Power | Baseline |
| F2 | Power, average temperature | Heating and cooling demand |
| F3 | Power, average humidity | Dehumidification demand |
| F4 | Power, temperature range | Daily temperature variation |
| F5 | Power, humidity range | Daily humidity variation |
| F6 | Power, average temperature, average humidity | Combined average conditions |
| F7 | Power, temperature range, humidity range | Combined daily variation |
| F8 | All seven original numerical features | Full-feature comparison |
| F9 | Power, both averages, both ranges | Combined weather information |
| F10 | Automatically selected features | Data-driven feature selection |

Temperature and humidity ranges are calculated as the daily maximum minus the daily minimum.

## Method

- Calculate class priors, class-specific means and variances, Gaussian likelihoods, and posterior probabilities directly using NumPy.
- Use stratified 5-fold cross-validation on the 2021 training dataset, with outlier F1-score as the selection metric.
- **Bonus:** Automatically evaluate all 256 feature combinations with Power fixed.
- Tune the decision threshold and variance smoothing across 171 configurations.
- Evaluate the fixed models on the independent 2022 testing dataset using accuracy, precision, recall, and F1-score.

## Results

The automatically selected and tuned model (F10) uses Power, average temperature, maximum temperature, average humidity, and temperature range. Its decision threshold is 0.60 and variance smoothing is 1e-9.

| Accuracy | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 94.52% | 80.00% | 76.60% | 0.7826 |

The full-feature model (F8) achieved the highest test F1-score (0.7850), while F10 was selected using training data only.

## Usage

Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn
```

Place `training.csv` and `testing.csv` (or the original `2026-mfcs-project2-main.zip`) next to `Project2_Naive_Bayes.ipynb`. Open the notebook and select **Run All**. Evaluation tables, tuning plots, and detection results are saved in `project2_results/`.

To run the standalone classifier, place the extracted CSV files next to `bayes.py` and execute:

```bash
python bayes.py -t training.csv -u testing.csv
```

## Files

- `project2.ipynb`: Complete implementation and experiments
- `bayes.py`: Completed skeleton code for the final model
- `training.csv`, `testing.csv`: Provided datasets (2021 and 2022)
- `project2_results/`: Generated metrics, predictions, and plots
