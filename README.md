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

All models should use the same chronological split boundaries for a fair comparison. The original EDA notebook documents 30 initial candidate features; the model-training script uses a revised transformation of those input fields, implemented in `src/data_utils.py`.

The selected features are an initial modeling configuration rather than a validated optimal feature set.

## Models, Decision Analysis, and Prototype

A summary of the results is in `RESULTS_DRAFT.md`; the final report is in `report/`.

The modeling pipeline replaces the raw relative `TransactionDT` with a 24-hour cyclic phase. Because the origin of `TransactionDT` is not published, this phase should **not** be interpreted as a verified local clock hour. High-cardinality card/address codes are frequency-encoded using training data only. The final labeled test partition was inspected during an earlier modeling iteration; see `RESULTS_DRAFT.md` for the evaluation caveat.

### Reproducing the results

1. Place `ieee-fraud-detection.zip` in `data/` and run `pip install -r requirements.txt`.
2. `python src/train_models.py --data data/ieee-fraud-detection.zip` trains the baselines, logistic regression, CART, and random forest (about 7 minutes) and writes `results/model_*.csv`, `results/predictions_*.csv`, and figures 07-09.
3. `python src/decision_analysis.py` runs the approve / verify / block cost analysis and the sensitivity analysis (`results/decision_*.csv`, figures 10-13).
4. `python src/robustness_checks.py` runs the bootstrap intervals, wrong-assumption, segment, weekly, and calibration checks (`results/robust_*.csv`, figures 14-15).

Cost assumptions and their sources are listed in `results/cost_assumptions.csv`.

### Running the prototype

**Main prototype:** open `dashboard.html` in any web browser (double-click the file). It is a single self-contained page with the saved model predictions built in, so it needs no installation, no Kaggle data, and no training. Use the sliders on the left to change the cost assumptions; every view updates live.

**Streamlit version (same calculations):** `pip install -r requirements.txt`, then `streamlit run app.py` (on macOS you can also double-click `run_prototype.command`). It uses the saved predictions in `results/`, so it also runs without the Kaggle data and without training.

### Final report

The final report is in `report/Team8_Final_Report_v2.docx`.

### AI use

Claude (Anthropic) was used to write and run much of the modeling, decision-analysis, and prototype code and to draft the results summary and report. The team reviews the code and results and is responsible for the content.
