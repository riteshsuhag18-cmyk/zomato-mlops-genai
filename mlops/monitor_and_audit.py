"""Part E: Data Drift (KS & PSI) Monitoring and City-Wise Fairness Audit."""

import json
import os
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import recall_score, root_mean_squared_error


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    eps = 1e-6
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_cnt, _ = np.histogram(expected, bins=edges)
    act_cnt, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_cnt / max(1, len(expected)), eps, 1.0)
    act_pct = np.clip(act_cnt / max(1, len(actual)), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def main() -> None:
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
        thr = float(json.load(f)["threshold"])

    # 1. Drift check (KS + PSI) on key numerical features
    drift_cols = ["distance_km", "prep_time_min", "order_value_inr", "rider_load"]
    drift_rows = []
    for col in drift_cols:
        tr_v = train_df[col].dropna().to_numpy()
        te_v = test_df[col].dropna().to_numpy()
        ks_stat, ks_p = ks_2samp(tr_v, te_v)
        psi = compute_psi(tr_v, te_v)
        status = "OK" if psi < 0.10 else ("WARN" if psi < 0.25 else "ALERT")
        drift_rows.append((col, float(ks_stat), float(ks_p), psi, status))

    # 2. City-wise fairness audit (ETA RMSE & Cancellation Recall)
    test_eval = test_df.copy()
    test_eval["eta_pred"] = eta_pipe.predict(test_df)
    test_eval["cancel_pred"] = (cancel_pipe.predict_proba(test_df)[:, 1] >= thr).astype(int)

    fair_rows = []
    for city, grp in test_eval.groupby("city"):
        rmse = float(root_mean_squared_error(grp["delivery_time_min"], grp["eta_pred"]))
        rec = float(recall_score(grp["cancelled"], grp["cancel_pred"], zero_division=0))
        fair_rows.append((str(city), len(grp), rmse, rec))

    rmses = [r[2] for r in fair_rows]
    rmse_gap = max(rmses) - min(rmses)
    print(f"Drift check complete across {len(drift_rows)} features. City ETA RMSE gap: {rmse_gap:.3f} min")

    lines = [
        "# Part E — MLOps Monitoring, Drift Detection & Fairness Audit",
        "",
        "## 1. Feature Drift Report (Train vs. Test)",
        "",
        "| Feature | KS Stat | KS p-value | PSI | Status |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for col, ks, p, psi, st in drift_rows:
        lines.append(f"| `{col}` | {ks:.4f} | {p:.4f} | {psi:.4f} | {st} |")

    lines += [
        "",
        "## 2. City-Wise Fairness & Disparity Audit",
        f"- **Max-Min City ETA RMSE Gap:** **{rmse_gap:.3f} min**.",
        "",
        "| City | Test Orders | ETA RMSE (min) | Cancel Recall (at Optimal Thr) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for city, n, rmse, rec in fair_rows:
        lines.append(f"| {city} | {n:,} | {rmse:.4f} | {rec:.4f} |")

    lines += [
        "",
        "## 3. Release Gates & Operational Safeguards",
        "- **Latency Gate:** P99 `/predict/eta` latency asserted `< 500 ms` in `tests/api_checks.py`.",
        "- **Safety Gate:** Prompt-injection requests blocked and PII redacted before retrieval/response.",
        "- **Retraining Trigger:** Automated retraining recommended if any feature PSI exceeds `0.25` or city RMSE disparity exceeds `1.5 min`.",
    ]
    with open("reports/partE_mlops_and_fairness.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote reports/partE_mlops_and_fairness.md successfully.")


if __name__ == "__main__":
    main()
