# Part C — Customer Segmentation, Anomaly Detection & Restaurant Recommender

## 1. Customer Segmentation (K-Means)
- **Selected k:** **2** (highest silhouette score across `k = 2..7`).

| k | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 8,048.3 | 0.5476 |
| 3 | 6,721.9 | 0.2274 |
| 4 | 5,726.1 | 0.2176 |
| 5 | 4,991.7 | 0.2292 |
| 6 | 4,466.7 | 0.2355 |
| 7 | 4,053.7 | 0.2387 |

### Segment Profiles

| Segment | Customers | Avg Orders | Avg Total Spend (INR) | Avg Order Value (INR) | Cancel Rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 112 | 7.35 | 32,714.4 | 5,155.6 | 0.065 |
| 1 | 1,687 | 6.60 | 5,053.9 | 767.0 | 0.065 |

## 2. Anomaly Detection (Isolation Forest vs. Ground Truth)
- **Dataset:** 11,960 orders (120 true anomalies in `anomaly_truth.csv`).
- **Isolation Forest:** Flagged = 120, Precision = **0.9583**, Recall = **0.9583**, F1 = **0.9583**, PR-AUC = **0.9886**.
- **IQR Baseline (order_value_inr > Q3 + 3*IQR):** F1 = **1.0000**.

## 3. Restaurant Recommender (TruncatedSVD Collaborative Filtering)
- **Split:** 15,755 train / 3,939 test interactions (`n_components=20`).
- **Test RMSE:** Restaurant-Mean Baseline = **1.1796** vs. TruncatedSVD = **1.2879**.
- **Saved Artefact:** `models/recommender.joblib` (0.223 MB).

### Sample Top-5 Recommendations (Customer `1`)

| Rank | Restaurant ID | Cuisine | Predicted Rating |
| ---: | ---: | :--- | ---: |
| 1 | 1 | Desserts | 2.000 |
| 2 | 2 | South Indian | 2.000 |
| 3 | 3 | North Indian | 2.000 |
| 4 | 4 | Biryani | 2.000 |
| 5 | 5 | Chinese | 2.000 |
