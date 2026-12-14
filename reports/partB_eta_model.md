# Part B, Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing & Baseline
- **Business Goal:** Show customers a reliable delivery-time estimate at checkout.
- **ML Formulation:** Supervised regression predicting `delivery_time_min` (minutes), evaluated by RMSE.
- **Baseline (Training Mean = 53.92 min):** Test RMSE = **14.7496 min** (reporting figure only).
- **Success Criterion:** Reduce test RMSE by at least 30% (target <= **10.3247 min**).
- **Outcome:** Final `Lasso` achieves Test RMSE = **4.9104 min** (**66.71%** reduction), MAE = **3.5372 min**, R2 = **0.8892** — target **MET**.

## 2. Feature Engineering, Rank Check & Leakage Register
- `build_features(df, freq_counts)` is wrapped in a `FunctionTransformer` as step 1 of every saved pipeline. Restaurant frequency counts are computed once on `train.csv` (target-free) and serialized inside the pipeline.
- **Linear Design Matrix Rank Check:** Rank = **33** out of **33** columns (including intercept) with `OneHotEncoder(drop='first')` — full column rank confirmed.
- **Baseline Categories Dropped:** {"city": "Bengaluru", "weather": "clear", "payment_mode": "card", "cuisine": "Biryani", "distance_band": "long"}.

### Leakage Register

| Column | Decision | Reason |
| :--- | :--- | :--- |
| `order_id` | Excluded | Arbitrary identifier; no predictive signal |
| `customer_id` | Excluded | High-cardinality ID; not used as raw feature |
| `delivery_time_min` | Excluded | Target variable |
| `cancelled` | Excluded | Post-order outcome; unknown at ETA prediction time |
| `refund_issued` | Excluded | Post-delivery/post-cancellation outcome; severe leakage |
| `is_value_outlier` | Excluded | Derived audit flag; raw `order_value_inr` is already provided |
| `prep_time_min` | Kept | Known at quote time from the restaurant's live kitchen prep estimate |
| `rider_load` | Kept | Known at quote time from the dispatch system's real-time fleet load |

## 3. Linear & KNN Models
### Top 3 Linear Regression Coefficients (by |coef|)

| Feature | Coefficient (min) | Interpretation |
| :--- | ---: | :--- |
| `cat__weather_heavy_rain` | +13.9293 | Change in predicted ETA per unit/category shift relative to baseline |
| `num__distance_km` | +11.1040 | Change in predicted ETA per unit/category shift relative to baseline |
| `cat__weather_rain` | +5.8615 | Change in predicted ETA per unit/category shift relative to baseline |

### KNN 5-Fold Cross-Validation RMSE (Odd k = 3 to 31)

| k | CV RMSE Mean (min) | CV RMSE Std (min) |
| ---: | ---: | ---: |
| 3 | 7.7511 | 0.1801 |
| 5 | 7.3517 | 0.2044 |
| 7 | 7.2053 | 0.2657 |
| 9 | 7.1362 | 0.2433 |
| 11 | 7.1087 | 0.2343 |
| 13 | 7.1137 | 0.2347 |
| 15 | 7.1056 | 0.2337 |
| 17 | 7.1142 | 0.2404 |
| 19 | 7.1145 | 0.2486 |
| 21 | 7.1253 | 0.2399 |
| 23 | 7.1413 | 0.2408 |
| 25 | 7.1611 | 0.2378 |
| 27 | 7.1702 | 0.2432 |
| 29 | 7.1853 | 0.2450 |
| 31 | 7.2046 | 0.2341 |

## 4. Regularisation (Ridge, Lasso, ElasticNet)
- **Ridge Best Alpha:** 2.15443 (CV RMSE = 4.7815 +/- 0.1403).
- **Lasso Best Alpha:** 0.01292 (CV RMSE = 4.7799 +/- 0.1425).
- **ElasticNet Best Params:** {'alpha': 0.00359, 'l1_ratio': 0.8} (CV RMSE = 4.7808 +/- 0.1413).
- **Lasso Zeroed Coefficients (10):** `num__items`, `num__price_tier`, `num__hour_sin`, `num__hour_cos`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`, `cat__cuisine_South Indian`.
- **Why Lasso zeroes coefficients while Ridge does not:** Lasso's L1 penalty has sharp corners on the coordinate axes where the loss contours frequently intersect, driving weak coefficients to exactly zero, whereas Ridge's smooth L2 sphere shrinks coefficients asymptotically toward zero without eliminating them.

## 5. Tree Ensembles (Fixed 80/20 Validation Split)
- **Random Forest:** OOB R2 = **0.8681** vs. Validation R2 = **0.8649** (Test R2 reporting figure = 0.8654).
- **XGBoost Early Stopping:** Best iteration = **173**, Validation RMSE = **4.9449 min**.

### Random Forest Top 5 Features: Impurity vs. Permutation Importance

| Rank | Impurity-Based Feature | Impurity Score | Permutation Feature | Permutation Score |
| ---: | :--- | ---: | :--- | ---: |
| 1 | `num__distance_km` | 0.6563 | `num__distance_km` | 1.0344 |
| 2 | `num__prep_time_min` | 0.1492 | `num__prep_time_min` | 0.2269 |
| 3 | `num__distance_x_rain` | 0.0583 | `num__distance_x_rain` | 0.0947 |
| 4 | `num__rider_load` | 0.0271 | `num__rider_load` | 0.0414 |
| 5 | `num__is_peak` | 0.0228 | `num__is_peak` | 0.0398 |

Impurity importance is computed on training splits and favors high-cardinality or continuous features, whereas permutation importance measures actual validation-set degradation when a feature is shuffled.

## 6. Residual & Segment Analysis (Test Set)
- **Overall Residuals (actual - predicted):** Mean = **-0.0429 min**, Std = **4.9113 min**.
- **Business Translation:** A typical ETA estimate is off by about **3.5 minutes** (MAE), with a root-mean-square error of **4.9 minutes**.

### RMSE by City

| City | Orders | Test RMSE (min) | Residual Std (min) |
| :--- | ---: | ---: | ---: |
| Bengaluru | 518 | 4.6801 | 4.6845 |
| Delhi | 450 | 4.6679 | 4.6716 |
| Hyderabad | 426 | 4.9187 | 4.9245 |
| Mumbai | 525 | 4.8122 | 4.8167 |
| Pune | 473 | 5.4523 | 5.4433 |

### RMSE by Distance Band

| Distance Band | Orders | Test RMSE (min) | Residual Std (min) |
| :--- | ---: | ---: | ---: |
| Short (<= 3.0 km) | 950 | 3.5915 | 3.5933 |
| Medium (3.0 - 7.0 km) | 1,021 | 4.1909 | 4.1917 |
| Long (> 7.0 km) | 330 | 5.5773 | 5.5812 |
| Distance missing | 91 | 13.7582 | 13.8252 |

- **Error Spread vs. Distance:** Residual standard deviation widens with distance (heteroscedasticity), meaning long-distance orders carry greater arrival uncertainty and should be displayed as wider ETA ranges (e.g., 45–55 min) rather than a single point minute.
- **Limitations:** The model is least reliable on orders with missing `distance_km` (imputed to the training median) and long-distance deliveries (> 7 km) where traffic and weather variability compound.

## 7. Saved Artefact & Security Note
- **Path:** `models/eta_pipeline.joblib` (0.003 MB, under 25 MB limit).
- **SHA-256:** `180b95572569579c0924ee909e17ede1ae3dbd26ff777848676f0c95da8c036a`.
- **Security Warning:** `joblib` uses Python `pickle` under the hood, which can execute arbitrary code on load; never load a `.joblib` model file from an untrusted source.
