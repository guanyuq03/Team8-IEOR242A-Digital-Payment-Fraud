# IEOR 242A — Cost-Aware Decisions for Digital Payment Fraud

UC Berkeley IEOR 242A Machine Learning — Team 8

## Project Overview

This project uses the IEEE-CIS Fraud Detection dataset to predict fraudulent online transactions and support cost-aware payment decisions.

We plan to compare Logistic Regression, CART Decision Trees, and Random Forests. Predicted fraud probabilities will be used to evaluate three possible actions: Approve, Verify, and Block.

The project also includes decision-cost analysis, sensitivity analysis, and an interactive Streamlit dashboard.

## Dataset

**Source:** [IEEE-CIS Fraud Detection — Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data)

We primarily use `train_transaction.csv`, which contains 590,540 transactions and 394 columns, including the binary target `isFraud`.

The full dataset is not included in this GitHub repository because of its size.

## Data Preparation & EDA

The notebook `notebooks/01_EDA.ipynb` includes:

- Dataset inspection and data-quality checks.
- Missing-value analysis and duplicate ID checks.
- Fraud distribution and transaction amount analysis.
- Fraud rates by product category and card-related attributes.
- Missingness and relative-time visualizations.
- Selection of 30 initial candidate features.
- Chronological training (70%), validation (15%), and testing (15%) splits.

The notebook generates EDA figures in `figures/` and summary files in `results/`.

### Reproducing the Data Preparation

1. Download the IEEE-CIS Fraud Detection dataset from Kaggle.
2. Place `ieee-fraud-detection.zip` inside the local `data/` folder.
3. Install the Python dependencies:

   `pip install -r requirements.txt`

4. Open `notebooks/01_EDA.ipynb` in VS Code or Jupyter Notebook.
5. Run all cells.

The notebook generates the following files locally:

- `data/train_selected.csv`
- `data/validation_selected.csv`
- `data/test_selected.csv`

These large generated CSV files are excluded from version control.

## Preprocessing

The module `src/preprocessing.py` provides a reusable scikit-learn preprocessing function.

It supports numerical missing-value imputation, categorical encoding, and optional feature scaling.

All learned preprocessing transformations should be fitted on training data only to prevent data leakage.

## Modeling Handoff

The initial feature definitions are saved in:

`results/selected_features.json`

The chronological dataset summary is saved in:

`results/split_summary.csv`

All models should use the same chronological split boundaries and feature definitions for a fair comparison.

The selected features are an initial modeling configuration rather than a validated optimal feature set.