# Draft results: models and decision analysis (reviewed locally, not pushed)

Reproduce: `python src/train_models.py --data data/ieee-fraud-detection.zip` (about 7 min), then `python src/decision_analysis.py`, then `python src/robustness_checks.py`.
Prototype: `streamlit run app.py` (uses the saved predictions in `results/`; no training).
Split: chronological 70/15/15 as in `notebooks/01_EDA.ipynb` (test = last ~31 days, 88,581 transactions, 3.48% fraud). Seed 242.

## Changes from the EDA feature setup
- Raw `TransactionDT` is replaced by hour of day, because raw time cannot generalize under a chronological split.
- ID-like codes (`card1`, `card2`, `card3`, `card5`, `addr1`, `addr2`) are frequency-encoded instead of one-hot encoded (card1 alone has 12,242 levels in the training set). Tree models also receive the raw codes.
- Count and time-delta features are log-transformed; missing values get median imputation plus missing indicators.
- These choices were made on validation PR AUC. The models were run end to end twice (before and after this revision), so the test set has been evaluated twice, not once.

## Models (test set)
| Model | ROC AUC | PR AUC |
|---|---|---|
| Baseline: overall fraud rate | 0.500 | 0.035 |
| Baseline: product x card-type rate | 0.719 | 0.102 |
| Logistic regression (C = 0.01) | 0.831 | 0.329 |
| CART (depth 20, min leaf 50) | 0.796 | 0.358 |
| Random forest (300 trees, max_features 0.3, min leaf 2) | 0.874 | 0.468 |

Settings were chosen by validation PR AUC (`results/model_tuning.csv`).

Model choice: the random forest ranks best and gives the lowest decision cost, so it is the model we use. Logistic regression is the easiest to explain and was the most stable between validation and test (PR AUC 0.341 to 0.329), but its policy costs more ($3.94 vs $3.35 per transaction). CART is readable only in principle (1,755 leaves) and its probabilities are poor (test log loss 0.168, worse than the constant base rate at 0.151). The random forest lost some accuracy from validation to test (PR AUC 0.505 to 0.468), which points to drift over time.

## Decision analysis (test set)
Base assumptions, with sources and ranges in `results/cost_assumptions.csv`: s = 0.75, d = 0.15, m = 0.30, c = $0.06, L = $20.

| Group | Policy | Cost per transaction | Approve / verify / block (%) |
|---|---|---|---|
| No model | Approve everything | $5.30 | 100 / 0 / 0 |
| No model | Verify when amount > $774 | $5.43 | 97.9 / 2.1 / 0 |
| One threshold on RF probability | Block when p > 0.5 | $4.50 | 98.9 / 0 / 1.1 |
| One threshold on RF probability | Block when p > 0.23 | $4.13 | 97.5 / 0 / 2.5 |
| One threshold on RF probability | Verify when p > 0.07 | $3.49 | 85.9 / 14.1 / 0 |
| Cost-aware | Baseline rates | $5.04 | 87.5 / 12.5 / 0 |
| Cost-aware | Logistic regression | $3.94 | 85.3 / 14.6 / 0.1 |
| Cost-aware | CART | $3.77 | 87.6 / 11.7 / 0.8 |
| Cost-aware | Random forest | $3.35 | 83.8 / 15.6 / 0.6 |

Thresholds ($774, 0.23, 0.07) were tuned on the validation set.

What the comparison shows (95% bootstrap intervals in brackets, `results/robust_bootstrap_ci.csv`):
- Against the best policy that uses no model (approve everything), the cost-aware random-forest policy costs 36.8% less [33.7%, 39.7%]. An amount-only rule does not help: verifying large transactions costs more than approving everything.
- Against the naive rule "block when p > 0.5", it costs 25.5% less [22.2%, 28.8%]. This rule already uses the random forest, so this number measures the value of the decision rule, not of the model.
- Against a single well-tuned rule, "verify when p > 0.07", it costs only 4.0% less [2.2%, 6.0%]. Most of the gain comes from having a good probability and a verification option; choosing among three actions per transaction adds a small, consistent improvement.
- A better model matters: with the same decision rule, random-forest probabilities give a 14.9% lower cost than logistic-regression probabilities [11.4%, 18.4%].
- Where the saving comes from (`results/robust_saving_by_action.csv`): verification, used on 15.6% of transactions, gives about two-thirds of the saving ($114,447); blocking, used on 0.6%, gives about one-third ($58,160).

## Sensitivity to the cost assumptions
- One parameter at a time over its range (`figures/12`): the saving versus approving everything stays between 24.5% and 59.1%. Results depend mainly on s, d, and m and hardly on c or L.
- d and L together (`figures/13`): the saving versus approving everything is 25.6% to 53.0%.
- Against the best one-threshold rule, re-tuned for each setting, the cost-aware policy is between 1.8% worse and 9.2% better (one-way) and between 0.4% worse and 5.6% better (d and L). The two are close everywhere.
- Wrong assumptions (`results/robust_wrong_assumptions.csv`): if we build the policy with the base values but the truth is at the end of a range, the policy still beats approving everything by 15% to 53%. It costs up to 15% more than a policy built with the true value (worst cases: true d = 0.30, or m at either end). Errors in c or L cost under 1%.

## Negative consequences (`results/robust_segment_impact.csv`, `figures/15`)
- 11,997 of 85,498 legitimate test transactions (14.0%) are sent to verification; at d = 0.15 about 1,800 of those sales are expected to be lost. 61 legitimate transactions are blocked. 808 of 3,083 frauds are still approved (25.8% of fraud dollars).
- Friction is uneven. Legitimate customers are verified in 60% of product S transactions, 29% of product C, and 10% of product W; 29% for credit cards versus 9% for debit cards. Product S is over-predicted by the model (8.2% predicted, 4.8% observed), so its customers carry more friction than their risk justifies.

## Stability and calibration
- By week of the test period (`figures/14`): the random-forest policy is the cheapest policy in every week. The saving versus approving everything ranges from 27% to 47%. Costs rise for all policies in weeks 4 and 5 as the fraud rate rises from 3.1% to 4.2%.
- Calibration (`results/robust_calibration_rf.csv`): the approve/verify break-even is near p = 0.057, and the random forest over-predicts there (for p between 0.03 and 0.05, mean prediction 3.9%, observed 2.5%), so it verifies somewhat too often. Isotonic recalibration fitted on validation did not lower test cost ($3.37 vs $3.35), which suggests drift, not a fixed miscalibration.

## Limitations
1. Verification outcomes are not in the data. The verify cost is an expected value under s and d, not an observed outcome.
2. The cost parameters come from vendor reports and surveys, mostly about European 3-D Secure; they are assumptions, not measurements for this merchant.
3. One chronological split; no rolling re-training. The model would need regular re-training and monitoring.
4. The approve cost charges the full amount A for a fraud; chargeback fees and recovered goods are not modeled. Amounts are in US dollars according to the data provider; one cost formula is applied to all product categories.
5. Labels (Vesta's data description on Kaggle): a transaction is fraud if a chargeback was reported on the card, and later transactions linked to the same account, email, or billing address are also marked fraud; no report within 120 days means legitimate. Unreported fraud is therefore counted as legitimate, and some labels describe a compromised account more than a single transaction.
