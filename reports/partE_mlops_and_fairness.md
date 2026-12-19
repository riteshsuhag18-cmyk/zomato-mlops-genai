# Part E — MLOps Monitoring, Drift Detection & Fairness Audit

## 1. Feature Drift Report (Train vs. Test)

| Feature | KS Stat | KS p-value | PSI | Status |
| :--- | ---: | ---: | ---: | :--- |
| `distance_km` | 0.0142 | 0.8471 | 0.0031 | OK |
| `prep_time_min` | 0.0144 | 0.8324 | 0.0030 | OK |
| `order_value_inr` | 0.0133 | 0.8861 | 0.0017 | OK |
| `rider_load` | 0.0048 | 1.0000 | 0.0009 | OK |

## 2. City-Wise Fairness & Disparity Audit
- **Max-Min City ETA RMSE Gap:** **0.784 min**.

| City | Test Orders | ETA RMSE (min) | Cancel Recall (at Optimal Thr) |
| :--- | ---: | ---: | ---: |
| Bengaluru | 518 | 4.6801 | 0.4242 |
| Delhi | 450 | 4.6679 | 0.4400 |
| Hyderabad | 426 | 4.9187 | 0.5862 |
| Mumbai | 525 | 4.8122 | 0.6207 |
| Pune | 473 | 5.4523 | 0.4878 |

## 3. Release Gates & Operational Safeguards
- **Latency Gate:** P99 `/predict/eta` latency asserted `< 500 ms` in `tests/api_checks.py`.
- **Safety Gate:** Prompt-injection requests blocked and PII redacted before retrieval/response.
- **Retraining Trigger:** Automated retraining recommended if any feature PSI exceeds `0.25` or city RMSE disparity exceeds `1.5 min`.
