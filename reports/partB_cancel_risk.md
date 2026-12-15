# Part B, Stage 2 — Cancellation-Risk Classifier

## 1. Framing & Imbalance Diagnostics
- **Positive Class:** `cancelled == 1` (Train: 626 positive / 8,942 negative; Test: 157 positive / 2,235 negative).
- **Never-Cancelled Dummy Accuracy:** **0.9344** (93.44%).
- **No-Skill Precision-Recall AUC:** **0.0656** (equal to the test positive rate).
- **Why PR-AUC over Accuracy & ROC-AUC:** Because ~93.5% of orders are not cancelled, accuracy rewards a trivial all-zero model and ROC-AUC stays artificially high when true negatives dominate the false-positive rate. Precision-recall AUC focuses strictly on the minority positive class and directly reflects how cleanly we catch cancellations without flooding operations with false alarms.

## 2. Leakage Audit with Evidence
- **Leaky Baseline:** Training Logistic Regression with `refund_issued` and `delivery_time_min` yields an inflated test ROC-AUC of **0.9975**.
- **Why Excluded:** `refund_issued` is recorded only after an order cancels or fails, and `delivery_time_min` is realized only after delivery; neither exists at order placement time. Both are removed for all downstream models (`prep_time_min` and `rider_load` are kept as live order-time operational estimates, matching Stage 1).

## 3. Logistic Regression: Default vs. Class-Weighted (Threshold = 0.50)
- **Default LR:** Precision = 0.6500, Recall = 0.0828, F1 = 0.1469; CM = `[[2228, 7], [144, 13]]` (manual CM calculations verified identical to scikit-learn).
- **Balanced LR:** Precision = 0.1657, Recall = 0.7325, F1 = 0.2703; CM = `[[1656, 579], [42, 115]]`.

### Sample Predictions vs. Probabilities (First 5 Test Orders, Default LR)

| Order ID | Actual | Predicted Prob | Class Pred (0.5) |
| ---: | ---: | ---: | ---: |
| 100376 | 0 | 0.0195 | 0 |
| 105045 | 0 | 0.2047 | 0 |
| 105272 | 0 | 0.0116 | 0 |
| 104708 | 0 | 0.0072 | 0 |
| 101619 | 1 | 0.5317 | 1 |

## 4. Five-Approach Stratified 5-Fold CV Comparison (Seed 42)

| Approach | Precision | Recall | F1 | PR-AUC Mean | PR-AUC Std | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LR (default) | 0.5052 | 0.0495 | 0.0896 | 0.2632 | 0.0349 | 0.7795 |
| LR (balanced) | 0.1526 | 0.6854 | 0.2495 | 0.2496 | 0.0296 | 0.7769 |
| LR + SMOTE | 0.1566 | 0.6950 | 0.2556 | 0.2506 | 0.0299 | 0.7747 |
| RF (balanced) | 0.2132 | 0.4729 | 0.2937 | 0.2455 | 0.0342 | 0.7719 |
| XGBoost (scale_pos_weight) | 0.1835 | 0.5672 | 0.2771 | 0.2531 | 0.0253 | 0.7669 |

- **Selection:** **LR (default)** wins by highest mean CV PR-AUC (0.2632). Note: the top two approaches (LR (default) vs. XGBoost (scale_pos_weight)) are within one fold SD (0.0349), representing a statistical near-tie; we still select strictly by the stated criterion.

## 5. Interpretable Decision Tree & Pruning
- **Unpruned Tree:** Train PR-AUC = 1.0000, Test PR-AUC = 0.0780 (gap = 0.9220).
- **Pruned Tree (`max_depth=4, min_samples_leaf=20`):** Train PR-AUC = 0.2157, Test PR-AUC = 0.2228 (gap = -0.0071). Pruning sharply reduced overfitting and improved test PR-AUC.
- **Root Gini Impurity Verification:** Manual = `0.122291610`, scikit-learn = `0.122291610` (asserted equal within `1e-9`).

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |--- num__order_value_inr <= -0.27
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.27
|   |   |   |   |--- class: 0
|   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |--- class: 1
```

## 6. Cost-Sensitive Threshold Tuning (FN = INR 120, FP = INR 15)
- **Chosen Threshold (from training OOF sweep 0.05..0.95):** **0.13** (OOF cost = **INR 5693.98** / 1,000 orders).
- **Test PR-AUC (LR (default)):** **0.3390**.

| Threshold | Test Cost (INR / 1,000) | Recall | Precision | Confusion Matrix [[TN, FP], [FN, TP]] |
| ---: | ---: | ---: | ---: | :--- |
| 0.13 (Optimal) | 5311.45 | 0.5096 | 0.2572 | `[[2004, 231], [77, 80]]` |
| 0.50 (Default) | 7267.98 | 0.0828 | 0.6500 | `[[2228, 7], [144, 13]]` |

## 7. SHAP Explanations (XGBoost TreeExplainer)
### Top 5 Global Features by Mean |SHAP|

| Rank | Feature | Mean |SHAP| |
| ---: | :--- | ---: |
| 1 | `num__rider_load` | 0.4967 |
| 2 | `num__distance_km` | 0.4628 |
| 3 | `num__order_value_inr` | 0.4583 |
| 4 | `cat__payment_mode_cod` | 0.4030 |
| 5 | `num__promo_used` | 0.2325 |

### Individual Test Order Explanations (Additivity Asserted Within `1e-4`)

- **Highest Risk (Order 107570, prob=0.9482):** Base value = 0.1382, Raw margin = 2.9076, Base + sum(SHAP) = 2.9076. Top 3 drivers: `num__distance_km` (+0.8703), `cat__weather_heavy_rain` (+0.7425), `cat__payment_mode_cod` (+0.4948).
  - *Ops interpretation:* For Order 107570, the strongest push on cancellation risk comes from `num__distance_km` (+0.87 log-odds), guiding whether dispatch should proactively call the customer.
- **Median Risk (Order 101877, prob=0.2456):** Base value = 0.1382, Raw margin = -1.1221, Base + sum(SHAP) = -1.1221. Top 3 drivers: `num__promo_used` (-0.4654), `cat__payment_mode_cod` (-0.4087), `num__order_value_inr` (-0.1718).
  - *Ops interpretation:* For Order 101877, the strongest push on cancellation risk comes from `num__promo_used` (-0.47 log-odds), guiding whether dispatch should proactively call the customer.
- **Lowest Risk (Order 108288, prob=0.0085):** Base value = 0.1382, Raw margin = -4.7607, Base + sum(SHAP) = -4.7607. Top 3 drivers: `num__order_value_inr` (-1.7310), `num__rating` (-0.7907), `num__distance_km` (-0.5439).
  - *Ops interpretation:* For Order 108288, the strongest push on cancellation risk comes from `num__order_value_inr` (-1.73 log-odds), guiding whether dispatch should proactively call the customer.

## 8. Saved Artefacts
- `models/cancel_pipeline.joblib` (0.004 MB) and `models/cancel_threshold.json` (threshold = `0.13`).
