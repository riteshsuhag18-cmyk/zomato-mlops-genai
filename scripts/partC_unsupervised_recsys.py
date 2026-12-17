"""Part C: Customer Segmentation (K-Means), Anomaly Detection (Isolation Forest), and Restaurant Recommender."""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def run_customer_segmentation(orders_df: pd.DataFrame) -> tuple[pd.DataFrame, int, list[tuple[int, float, float]]]:
    """Build RFM-style customer features and cluster with K-Means."""
    cust_agg = (
        orders_df.groupby("customer_id")
        .agg(
            order_count=("order_id", "count"),
            avg_order_value=("order_value_inr", "mean"),
            total_spend=("order_value_inr", "sum"),
            avg_distance=("distance_km", "mean"),
            cancel_rate=("cancelled", "mean"),
            promo_rate=("promo_used", "mean"),
        )
        .reset_index()
    )

    feat_cols = ["order_count", "avg_order_value", "total_spend", "avg_distance", "cancel_rate", "promo_rate"]
    X = StandardScaler().fit_transform(cust_agg[feat_cols].fillna(0.0))

    sweep = []
    best_k, best_sil = 3, -1.0
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        sil = float(silhouette_score(X, labels))
        sweep.append((k, float(km.inertia_), sil))
        if sil > best_sil:
            best_sil = sil
            best_k = k

    final_km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    cust_agg["segment"] = final_km.fit_predict(X)
    return cust_agg, best_k, sweep


def run_anomaly_detection(orders_df: pd.DataFrame, truth_df: pd.DataFrame) -> dict:
    """Detect abnormal orders with Isolation Forest and evaluate against anomaly_truth.csv."""
    # Identify anomaly order_ids from anomaly_truth.csv
    id_col = "order_id" if "order_id" in truth_df.columns else truth_df.columns[0]
    if "is_anomaly" in truth_df.columns:
        anom_ids = set(truth_df.loc[truth_df["is_anomaly"] == 1, id_col])
    else:
        anom_ids = set(truth_df[id_col])

    y_true = orders_df["order_id"].isin(anom_ids).astype(int).to_numpy()
    contamination = max(0.005, min(0.10, float(y_true.mean()) if y_true.sum() > 0 else 0.01))

    num_cols = ["order_value_inr", "items", "distance_km", "prep_time_min", "delivery_time_min"]
    X_raw = orders_df[num_cols].fillna(orders_df[num_cols].median())
    X_scaled = StandardScaler().fit_transform(X_raw)

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    preds_raw = iso.fit_predict(X_scaled)
    y_pred = (preds_raw == -1).astype(int)
    scores = -iso.decision_function(X_scaled)  # higher = more anomalous

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true, scores)) if y_true.sum() > 0 else 0.0

    # Simple IQR baseline on order_value_inr
    q1, q3 = orders_df["order_value_inr"].quantile([0.25, 0.75])
    iqr_pred = (orders_df["order_value_inr"] > (q3 + 3.0 * (q3 - q1))).astype(int).to_numpy()
    iqr_f1 = float(f1_score(y_true, iqr_pred, zero_division=0))

    return {
        "total_orders": len(orders_df),
        "true_anomalies": int(y_true.sum()),
        "flagged_anomalies": int(y_pred.sum()),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "pr_auc": pr_auc,
        "iqr_baseline_f1": iqr_f1,
    }


def run_recommender(interactions_df: pd.DataFrame, restaurants_df: pd.DataFrame) -> dict:
    """Train TruncatedSVD collaborative filter on customer-restaurant ratings."""
    cols = list(interactions_df.columns)
    user_col = next((c for c in ["customer_id", "user_id", "cust_id"] if c in cols), cols[0])
    item_col = next((c for c in ["restaurant_id", "item_id", "rest_id"] if c in cols), cols[1])
    rating_col = next((c for c in ["rating", "score", "stars"] if c in cols), cols[2])

    tr_int, te_int = train_test_split(interactions_df, test_size=0.20, random_state=42)

    # Popularity / mean baseline
    global_mean = float(tr_int[rating_col].mean())
    rest_means = tr_int.groupby(item_col)[rating_col].mean().to_dict()
    base_preds = te_int[item_col].map(rest_means).fillna(global_mean).to_numpy()
    base_rmse = float(root_mean_squared_error(te_int[rating_col], base_preds))

    # User-item pivot matrix (mean-centered per user)
    mat = tr_int.pivot_table(index=user_col, columns=item_col, values=rating_col)
    user_means = mat.mean(axis=1)
    mat_centered = mat.sub(user_means, axis=0).fillna(0.0)

    n_comp = min(20, mat_centered.shape[1] - 1, mat_centered.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    user_factors = svd.fit_transform(mat_centered.to_numpy())
    item_factors = svd.components_
    recon = np.dot(user_factors, item_factors)

    user_idx = {u: i for i, u in enumerate(mat.index)}
    item_idx = {r: j for j, r in enumerate(mat.columns)}

    svd_preds = []
    for u, r in zip(te_int[user_col], te_int[item_col]):
        if u in user_idx and r in item_idx:
            pred = float(user_means.loc[u] + recon[user_idx[u], item_idx[r]])
        elif r in rest_means:
            pred = float(rest_means[r])
        else:
            pred = global_mean
        svd_preds.append(float(np.clip(pred, 1.0, 5.0)))

    svd_rmse = float(root_mean_squared_error(te_int[rating_col], svd_preds))

    # Sample top-5 recommendations for the first customer in matrix
    sample_cust = mat.index[0]
    seen = set(tr_int.loc[tr_int[user_col] == sample_cust, item_col])
    scores = user_means.loc[sample_cust] + recon[user_idx[sample_cust]]
    candidates = [
        (rid, float(np.clip(scores[j], 1.0, 5.0)))
        for rid, j in item_idx.items()
        if rid not in seen
    ]
    top5 = sorted(candidates, key=lambda x: x[1], reverse=True)[:5]

    rest_lookup = restaurants_df.set_index("restaurant_id")["cuisine"].to_dict() if "cuisine" in restaurants_df.columns else {}
    top5_named = [(rid, rest_lookup.get(rid, "Unknown"), round(sc, 3)) for rid, sc in top5]

    artefact = {
        "user_means": user_means.to_dict(),
        "rest_means": rest_means,
        "global_mean": global_mean,
        "user_index": user_idx,
        "item_index": item_idx,
        "user_factors": user_factors.astype(np.float32),
        "item_factors": item_factors.astype(np.float32),
    }
    joblib.dump(artefact, "models/recommender.joblib", compress=3)

    return {
        "train_interactions": len(tr_int),
        "test_interactions": len(te_int),
        "n_components": n_comp,
        "baseline_rmse": base_rmse,
        "svd_rmse": svd_rmse,
        "sample_customer_id": sample_cust,
        "top5": top5_named,
    }



def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_imp = pd.read_csv("data/train_imputed.csv")
    test_imp = pd.read_csv("data/test_imputed.csv")
    orders_all = pd.concat([train_imp, test_imp], ignore_index=True)
    truth_df = pd.read_csv("data/anomaly_truth.csv")
    interactions_df = pd.read_csv("data/interactions.csv")
    restaurants_df = pd.read_csv("data/restaurants.csv")

    # 1. Customer Segmentation
    cust_seg, best_k, sweep = run_customer_segmentation(orders_all)
    seg_summary = (
        cust_seg.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            avg_orders=("order_count", "mean"),
            avg_spend=("total_spend", "mean"),
            avg_order_val=("avg_order_value", "mean"),
            cancel_rate=("cancel_rate", "mean"),
        )
        .reset_index()
    )
    print(f"Segmentation complete: best_k={best_k} across {len(cust_seg)} customers.")

    # 2. Anomaly Detection
    anom_res = run_anomaly_detection(orders_all, truth_df)
    print(
        f"Anomaly Detection: P={anom_res['precision']:.4f}, R={anom_res['recall']:.4f}, "
        f"F1={anom_res['f1']:.4f}, PR-AUC={anom_res['pr_auc']:.4f}"
    )

    # 3. Recommender
    rec_res = run_recommender(interactions_df, restaurants_df)
    size_mb = os.path.getsize("models/recommender.joblib") / (1024 * 1024)
    assert size_mb < 25.0, f"recommender.joblib too large: {size_mb:.2f} MB"
    print(
        f"Recommender: Baseline RMSE={rec_res['baseline_rmse']:.4f} | "
        f"SVD RMSE={rec_res['svd_rmse']:.4f} | Saved models/recommender.joblib ({size_mb:.3f} MB)"
    )

    # Write reports/partC_personalisation.md
    lines = [
        "# Part C — Customer Segmentation, Anomaly Detection & Restaurant Recommender",
        "",
        "## 1. Customer Segmentation (K-Means)",
        f"- **Selected k:** **{best_k}** (highest silhouette score across `k = 2..7`).",
        "",
        "| k | Inertia | Silhouette Score |",
        "| ---: | ---: | ---: |",
    ]
    for k, iner, sil in sweep:
        lines.append(f"| {k} | {iner:,.1f} | {sil:.4f} |")

    lines += [
        "",
        "### Segment Profiles",
        "",
        "| Segment | Customers | Avg Orders | Avg Total Spend (INR) | Avg Order Value (INR) | Cancel Rate |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in seg_summary.iterrows():
        lines.append(
            f"| {int(r['segment'])} | {int(r['customers']):,} | {r['avg_orders']:.2f} | {r['avg_spend']:,.1f} | {r['avg_order_val']:,.1f} | {r['cancel_rate']:.3f} |"
        )

    lines += [
        "",
        "## 2. Anomaly Detection (Isolation Forest vs. Ground Truth)",
        f"- **Dataset:** {anom_res['total_orders']:,} orders ({anom_res['true_anomalies']} true anomalies in `anomaly_truth.csv`).",
        f"- **Isolation Forest:** Flagged = {anom_res['flagged_anomalies']}, Precision = **{anom_res['precision']:.4f}**, Recall = **{anom_res['recall']:.4f}**, F1 = **{anom_res['f1']:.4f}**, PR-AUC = **{anom_res['pr_auc']:.4f}**.",
        f"- **IQR Baseline (order_value_inr > Q3 + 3*IQR):** F1 = **{anom_res['iqr_baseline_f1']:.4f}**.",
        "",
        "## 3. Restaurant Recommender (TruncatedSVD Collaborative Filtering)",
        f"- **Split:** {rec_res['train_interactions']:,} train / {rec_res['test_interactions']:,} test interactions (`n_components={rec_res['n_components']}`).",
        f"- **Test RMSE:** Restaurant-Mean Baseline = **{rec_res['baseline_rmse']:.4f}** vs. TruncatedSVD = **{rec_res['svd_rmse']:.4f}**.",
        f"- **Saved Artefact:** `models/recommender.joblib` ({size_mb:.3f} MB).",
        "",
        f"### Sample Top-5 Recommendations (Customer `{rec_res['sample_customer_id']}`)",
        "",
        "| Rank | Restaurant ID | Cuisine | Predicted Rating |",
        "| ---: | ---: | :--- | ---: |",
    ]
    for i, (rid, cuis, sc) in enumerate(rec_res["top5"], 1):
        lines.append(f"| {i} | {rid} | {cuis} | {sc:.3f} |")

    with open("reports/partC_personalisation.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote reports/partC_personalisation.md successfully.")


if __name__ == "__main__":
    main()
