# Part A — Data Foundation and Statistical Audit

All exploratory statistics, outlier fences, imputation parameters, and hypothesis tests below were computed strictly on the 80% training split (`data/train.csv` / `data/train_imputed.csv`).

## 1. Cleaning & Preparation Log

| Stage | Rows | Missing Cells (4 cols) | Notes |
| :--- | ---: | ---: | :--- |
| Raw loaded (orders.csv) | 12,400 | 1,245 | Loaded with keep_default_na=False, na_values=[''] |
| Step 1: Remove exact duplicates | 12,000 | 1,200 | Removed 400 exact duplicate rows |
| Step 2: Standardise strings | 12,000 | 1,440 | Normalised city names; converted 240 'NA' weather strings to NaN |
| Step 3: Correct data types | 12,000 | 1,440 | Parsed order_value_inr to float and both order_ts formats explicitly |
| Step 4: Remove impossible values | 11,960 | 1,437 | Removed 40 rows with items == 0 or distance_km < 0 |
| Outlier flagging (IQR on train) | 11,960 | 1,437 | Train flagged: 124, Test flagged: 30 (kept intact) |
| Imputation (train medians/mode) | 11,960 | 0 | Zero missing values in train_imputed (9568) & test_imputed (2392) |

- **IQR Fences (train only):** Q1 = 404.00, Q3 = 1066.00, IQR = 662.00, Lower = -589.00, Upper = 2059.00.
- **Imputation Values (train only):** `distance_km` median = 3.56, `prep_time_min` median = 18.20, `rider_load` median = 2.00, `weather` mode = `clear`.

## 2. Pandas vs. Vectorised NumPy Verification

Left joins with `restaurants.csv` and `customers.csv` succeeded with zero unmatched rows (`_merge_restaurant` and `_merge_customer` all `both`). Maximum absolute difference between pandas and loop-free NumPy: **1.42e-14** (threshold `< 1e-6`).

### Mean Delivery Time (min), Order Count & Cancellation Rate by City and Weather

| City | Weather | Mean ETA (min) | Order Count | Cancel Rate |
| :--- | :--- | ---: | ---: | ---: |
| Bengaluru | clear | 51.68 | 1,332 | 0.0593 |
| Bengaluru | heavy_rain | 65.62 | 140 | 0.1643 |
| Bengaluru | rain | 57.99 | 420 | 0.0524 |
| Delhi | clear | 51.39 | 1,304 | 0.0521 |
| Delhi | heavy_rain | 64.71 | 149 | 0.1342 |
| Delhi | rain | 57.21 | 409 | 0.0465 |
| Hyderabad | clear | 51.42 | 1,249 | 0.0568 |
| Hyderabad | heavy_rain | 65.84 | 119 | 0.1176 |
| Hyderabad | rain | 56.65 | 365 | 0.0630 |
| Mumbai | clear | 51.50 | 1,502 | 0.0732 |
| Mumbai | heavy_rain | 64.61 | 186 | 0.1344 |
| Mumbai | rain | 58.15 | 431 | 0.0742 |
| Pune | clear | 51.62 | 1,372 | 0.0510 |
| Pune | heavy_rain | 67.69 | 162 | 0.1605 |
| Pune | rain | 57.22 | 428 | 0.0561 |

### Percentage of Orders with Delivery Time > 60 min by City

| City | % Orders > 60 min |
| :--- | ---: |
| Bengaluru | 30.29% |
| Delhi | 30.72% |
| Hyderabad | 29.20% |
| Mumbai | 30.11% |
| Pune | 30.02% |

## 3. Exploratory Analysis (Training Set)

### Skewness Before and After `log1p` Transform

| Feature | Raw Skewness | Post-Log Skewness |
| :--- | ---: | ---: |
| `delivery_time_min` | 0.7173 | -0.0730 |
| `order_value_inr` | 10.5778 | 0.6741 |

### Top 3 Features Correlated with `delivery_time_min`

| Feature | Pearson Correlation |
| :--- | ---: |
| `distance_km` | 0.7820 |
| `prep_time_min` | 0.3703 |
| `rider_load` | 0.1915 |

### Data Quality Dimensions Audit

| Dimension | Concrete Defect Found | Affected Rows | Cleaning Step |
| :--- | :--- | ---: | :--- |
| Accuracy | Impossible `items == 0` (25) and `distance_km == -1.0` (15) | 40 | Step 4 |
| Completeness | Missing `distance_km`, `prep_time_min`, `rider_load` + `'NA'` string in `weather` (240) | 1,437 cells (after Step 4) | Step 2 + Imputation |
| Consistency | Mixed `order_ts` formats (2,400), city case/spaces/`Bangalore` (1,800), `'INR '` text values (1,200), exact duplicates (400) | 400 dup + 5,400 format defects | Steps 1, 2, 3 |
| Timeliness | Timestamps outside `2026-01-01` to `2026-04-30` or in the future | 0 (none found) | Verified in Task 3 |

## 4. Hypothesis Tests (Imputed Training Set, alpha = 0.05)

### Test 1: Clear vs. Rain Delivery Time
- **Shapiro-Wilk Normality (n = 500 each):** Clear W = 0.9619 (p = 4.3140e-10); Rain W = 0.9763 (p = 3.0709e-07).
- **Test Chosen:** Mann-Whitney U test (selected because Shapiro-Wilk rejects normality at alpha = 0.05).
- **H0:** Delivery time distributions are identical under clear and rain weather.
- **H1:** Delivery time distributions differ between clear and rain weather.
- **Result:** Statistic = 5216525.0000, p-value = 3.2699e-65, alpha = 0.05.
- **Business Decision:** Reject H0—rain significantly increases delivery times (mean clear 51.52 min vs. rain 57.47 min), so ETA promises must add a weather buffer during rain.

### Test 2: Delivery Time Across the Five Cities
- **Test Chosen:** Kruskal-Wallis H test (consistent with the non-normality finding in Test 1).
- **H0:** Delivery time distributions are equal across all five cities.
- **H1:** At least one city has a different delivery time distribution.
- **Result:** Statistic = 2.9936, p-value = 5.5890e-01, alpha = 0.05.
- **Business Decision:** Fail to reject H0—delivery times do not differ significantly across cities, so a unified national ETA baseline is appropriate without city-specific offsets.

### Test 3: Independence of `payment_mode` and `cancelled`
- **Test Chosen:** Chi-square test of independence.
- **H0:** `payment_mode` and `cancelled` are statistically independent.
- **H1:** `payment_mode` and `cancelled` are associated.
- **Result:** Chi2 = 182.2249, dof = 3, p-value = 2.9172e-39, alpha = 0.05.
- **Business Decision:** Reject H0—cancellation rates vary strongly by payment mode (especially COD), though statistical association does not prove causation because confounders such as higher order value or lower customer commitment on COD orders may drive the cancellations.

#### Observed Frequencies (`payment_mode` x `cancelled`)

| payment_mode | 0 (Completed) | 1 (Cancelled) |
| :--- | ---: | ---: |
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

#### Expected Frequencies (`payment_mode` x `cancelled`)

| payment_mode | 0 (Completed) | 1 (Cancelled) |
| :--- | ---: | ---: |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

### Test 4: 95% Confidence Interval & Error Definitions
- **95% CI for Mean `delivery_time_min`:** 53.92 +/- 0.29 min -> **[53.62, 54.21] min** (n = 9,568, s = 14.56).
- **Interpretation:** If we repeatedly drew independent samples of this size and built intervals the same way, 95% of those intervals would contain the true population mean delivery time.
- **Type I Error (Test 1):** Concluding that rain changes delivery time when it actually does not, leading to unnecessary padding of customer ETAs.
- **Type II Error (Test 1):** Failing to detect that rain increases delivery time when it actually does, causing systematic late deliveries and customer complaints during rain.
