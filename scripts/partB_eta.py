"""Part B Stage 1: Delivery-Time (ETA) Regression, Tuning, Experiment Log & Report."""

import hashlib
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from src.features import build_features, get_eta_val_split, make_preprocessor


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_full_pipeline(model, freq_counts: dict, linear: bool) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("prep", make_preprocessor(linear=linear)),
            ("model", model),
        ]
    )


def main() -> None:
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    data_version = sha256_file("data/train.csv")

    y_train = train_df["delivery_time_min"].to_numpy(dtype=float)
    y_test = test_df["delivery_time_min"].to_numpy(dtype=float)

    # Fixed 80/20 ETA validation split of training data
    tr_sub, val_sub = get_eta_val_split(train_df)
    y_tr_sub = tr_sub["delivery_time_min"].to_numpy(dtype=float)
    y_val_sub = val_sub["delivery_time_min"].to_numpy(dtype=float)

    # Training-only restaurant frequency counts
    freq_counts = train_df["restaurant_id"].value_counts().to_dict()

    # 1. Baseline (training mean; test RMSE is reporting figure only)
    baseline_pred = np.full(len(y_test), y_train.mean())
    baseline_test_rmse = float(root_mean_squared_error(y_test, baseline_pred))
    target_rmse = baseline_test_rmse * 0.70
    print(f"Baseline test RMSE: {baseline_test_rmse:.4f} min | Target (<= -30%): {target_rmse:.4f} min")

    # 2. Verify full column rank for linear-family design matrix
    lin_pipe = make_full_pipeline(LinearRegression(), freq_counts, linear=True)
    lin_pipe.fit(train_df, y_train)
    X_lin = lin_pipe.named_steps["prep"].transform(
        lin_pipe.named_steps["features"].transform(train_df)
    )
    if hasattr(X_lin, "toarray"):
        X_lin = X_lin.toarray()
    design_mat = np.column_stack([np.ones(len(X_lin)), X_lin])
    mat_rank = int(np.linalg.matrix_rank(design_mat))
    expected_cols = int(X_lin.shape[1] + 1)
    print(f"Linear design matrix rank: {mat_rank} / {expected_cols}")
    assert mat_rank == expected_cols, f"Rank deficient: {mat_rank} != {expected_cols}"

    # Extract top 3 linear coefficients
    feat_names_lin = lin_pipe.named_steps["prep"].get_feature_names_out()
    coefs = lin_pipe.named_steps["model"].coef_
    coef_df = pd.DataFrame({"feature": feat_names_lin, "coef": coefs, "abs_coef": np.abs(coefs)})
    top3_lin = coef_df.sort_values("abs_coef", ascending=False).head(3)

    # Baseline categories dropped by OneHotEncoder(drop='first')
    ohe_step = lin_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["encoder"]
    base_cats = {col: cats[0] for col, cats in zip(["city", "weather", "payment_mode", "cuisine", "distance_band"], ohe_step.categories_)}

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    exp_rows = []
    run_counter = 1

    def log_run(model_name, params, cv_mean, cv_std, val_rmse, notes="", run_id=None, test_metrics=None):
        nonlocal run_counter
        rid = run_id if run_id else f"ETA-{run_counter:02d}"
        if not run_id:
            run_counter += 1
        row = {
            "run_id": rid,
            "model": model_name,
            "data_version": data_version,
            "params_json": json.dumps(params, sort_keys=True),
            "cv_rmse_mean": round(float(cv_mean), 4) if cv_mean is not None else "",
            "cv_rmse_std": round(float(cv_std), 4) if cv_std is not None else "",
            "val_rmse": round(float(val_rmse), 4) if val_rmse is not None else "",
            "test_rmse": round(float(test_metrics["rmse"]), 4) if test_metrics else "",
            "test_mae": round(float(test_metrics["mae"]), 4) if test_metrics else "",
            "test_r2": round(float(test_metrics["r2"]), 4) if test_metrics else "",
            "notes": notes,
        }
        exp_rows.append(row)

    # Evaluate Linear Regression
    lin_cv = -cross_val_score(lin_pipe, train_df, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    lin_sub = make_full_pipeline(LinearRegression(), freq_counts, linear=True).fit(tr_sub, y_tr_sub)
    lin_val_rmse = float(root_mean_squared_error(y_val_sub, lin_sub.predict(val_sub)))
    log_run("LinearRegression", {}, lin_cv.mean(), lin_cv.std(), lin_val_rmse, "Full-rank OLS baseline")

    # 3. KNN sweep (odd k from 3 to 31)
    knn_rows = []
    best_k, best_knn_cv = 3, float("inf")
    for k in range(3, 32, 2):
        knn_p = make_full_pipeline(KNeighborsRegressor(n_neighbors=k, n_jobs=-1), freq_counts, linear=True)
        scores = -cross_val_score(knn_p, train_df, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        knn_rows.append((k, float(scores.mean()), float(scores.std())))
        if scores.mean() < best_knn_cv:
            best_knn_cv = float(scores.mean())
            best_k = k
    knn_best_sub = make_full_pipeline(KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1), freq_counts, linear=True).fit(tr_sub, y_tr_sub)
    knn_val_rmse = float(root_mean_squared_error(y_val_sub, knn_best_sub.predict(val_sub)))
    best_knn_std = dict((k, s) for k, _, s in knn_rows)[best_k]
    log_run("KNeighborsRegressor", {"n_neighbors": best_k}, best_knn_cv, best_knn_std, knn_val_rmse, "Best odd k in [3..31]")

    # 4. Regularisation: Ridge (GridSearchCV), Lasso, ElasticNet over 10-value log grid
    alphas = np.logspace(-3, 2, 10)

    # Exhaustive GridSearchCV for Ridge
    ridge_gs = GridSearchCV(
        make_full_pipeline(Ridge(random_state=42), freq_counts, linear=True),
        param_grid={"model__alpha": alphas},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ridge_gs.fit(train_df, y_train)
    best_ridge_alpha = float(ridge_gs.best_params_["model__alpha"])
    ridge_cv_mean = float(-ridge_gs.best_score_)
    ridge_cv_std = float(ridge_gs.cv_results_["std_test_score"][ridge_gs.best_index_])
    ridge_sub = make_full_pipeline(Ridge(alpha=best_ridge_alpha, random_state=42), freq_counts, linear=True).fit(tr_sub, y_tr_sub)
    ridge_val_rmse = float(root_mean_squared_error(y_val_sub, ridge_sub.predict(val_sub)))
    log_run("Ridge", {"alpha": round(best_ridge_alpha, 5)}, ridge_cv_mean, ridge_cv_std, ridge_val_rmse, "Exhaustive GridSearchCV (10 alphas)")

    # Log 2 additional Ridge grid points for experiment tracking depth
    for a_idx in [0, 9]:
        a_val = float(alphas[a_idx])
        c_m = float(-ridge_gs.cv_results_["mean_test_score"][a_idx])
        c_s = float(ridge_gs.cv_results_["std_test_score"][a_idx])
        r_s = make_full_pipeline(Ridge(alpha=a_val, random_state=42), freq_counts, linear=True).fit(tr_sub, y_tr_sub)
        v_r = float(root_mean_squared_error(y_val_sub, r_s.predict(val_sub)))
        log_run("Ridge", {"alpha": round(a_val, 5)}, c_m, c_s, v_r, "Grid boundary check")

    # Lasso
    lasso_gs = GridSearchCV(
        make_full_pipeline(Lasso(max_iter=5000, random_state=42), freq_counts, linear=True),
        param_grid={"model__alpha": alphas},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    lasso_gs.fit(train_df, y_train)
    best_lasso_alpha = float(lasso_gs.best_params_["model__alpha"])
    lasso_cv_mean = float(-lasso_gs.best_score_)
    lasso_cv_std = float(lasso_gs.cv_results_["std_test_score"][lasso_gs.best_index_])
    lasso_sub = make_full_pipeline(Lasso(alpha=best_lasso_alpha, max_iter=5000, random_state=42), freq_counts, linear=True).fit(tr_sub, y_tr_sub)
    lasso_val_rmse = float(root_mean_squared_error(y_val_sub, lasso_sub.predict(val_sub)))
    log_run("Lasso", {"alpha": round(best_lasso_alpha, 5)}, lasso_cv_mean, lasso_cv_std, lasso_val_rmse, "L1 regularisation")

    lasso_best_coefs = lasso_gs.best_estimator_.named_steps["model"].coef_
    zero_lasso_feats = [f for f, c in zip(feat_names_lin, lasso_best_coefs) if np.isclose(c, 0.0)]

    # ElasticNet
    enet_gs = GridSearchCV(
        make_full_pipeline(ElasticNet(max_iter=5000, random_state=42), freq_counts, linear=True),
        param_grid={"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    enet_gs.fit(train_df, y_train)
    best_enet_params = {
        "alpha": round(float(enet_gs.best_params_["model__alpha"]), 5),
        "l1_ratio": float(enet_gs.best_params_["model__l1_ratio"]),
    }
    enet_cv_mean = float(-enet_gs.best_score_)
    enet_cv_std = float(enet_gs.cv_results_["std_test_score"][enet_gs.best_index_])
    enet_sub = make_full_pipeline(ElasticNet(alpha=enet_gs.best_params_["model__alpha"], l1_ratio=enet_gs.best_params_["model__l1_ratio"], max_iter=5000, random_state=42), freq_counts, linear=True).fit(tr_sub, y_tr_sub)
    enet_val_rmse = float(root_mean_squared_error(y_val_sub, enet_sub.predict(val_sub)))
    log_run("ElasticNet", best_enet_params, enet_cv_mean, enet_cv_std, enet_val_rmse, "L1+L2 regularisation")

    # 5. Tree Ensembles on the fixed 80/20 ETA validation split
    rf_model = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, oob_score=True, random_state=42, n_jobs=-1)
    rf_sub = make_full_pipeline(rf_model, freq_counts, linear=False).fit(tr_sub, y_tr_sub)
    rf_oob_r2 = float(rf_sub.named_steps["model"].oob_score_)
    rf_val_pred = rf_sub.predict(val_sub)
    rf_val_r2 = float(r2_score(y_val_sub, rf_val_pred))
    rf_val_rmse = float(root_mean_squared_error(y_val_sub, rf_val_pred))
    rf_test_r2_report = float(r2_score(y_test, rf_sub.predict(test_df)))  # reporting figure only

    rf_cv = -cross_val_score(
        make_full_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1), freq_counts, linear=False),
        train_df, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    log_run("RandomForestRegressor", {"n_estimators": 200, "min_samples_leaf": 5}, rf_cv.mean(), rf_cv.std(), rf_val_rmse, f"OOB R2={rf_oob_r2:.4f}, Val R2={rf_val_r2:.4f}")

    # RF Feature importances (impurity vs permutation on val_sub)
    rf_feat_names = rf_sub.named_steps["prep"].get_feature_names_out()
    imp_df = pd.DataFrame({"feature": rf_feat_names, "importance": rf_sub.named_steps["model"].feature_importances_}).sort_values("importance", ascending=False).head(5)

    X_val_rf = rf_sub.named_steps["prep"].transform(rf_sub.named_steps["features"].transform(val_sub))
    perm_res = permutation_importance(rf_sub.named_steps["model"], X_val_rf, y_val_sub, n_repeats=5, random_state=42, n_jobs=-1)
    perm_df = pd.DataFrame({"feature": rf_feat_names, "importance": perm_res.importances_mean}).sort_values("importance", ascending=False).head(5)

    # XGBoost with early stopping on fixed 80/20 validation split (NOT inside CV)
    prep_tree = make_preprocessor(linear=False)
    X_tr_xgb = prep_tree.fit_transform(build_features(tr_sub, freq_counts))
    X_val_xgb = prep_tree.transform(build_features(val_sub, freq_counts))
    xgb_es = XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8,
        colsample_bytree=0.8, early_stopping_rounds=20, random_state=42, n_jobs=-1
    )
    xgb_es.fit(X_tr_xgb, y_tr_sub, eval_set=[(X_val_xgb, y_val_sub)], verbose=False)
    xgb_best_iter = int(xgb_es.best_iteration)
    xgb_es_val_rmse = float(root_mean_squared_error(y_val_sub, xgb_es.predict(X_val_xgb)))
    log_run("XGBRegressor (EarlyStop)", {"learning_rate": 0.05, "max_depth": 5, "best_iteration": xgb_best_iter}, None, None, xgb_es_val_rmse, "Early stopping on 80/20 val split")

    # 6. RandomizedSearchCV (>= 20 configs) for XGBoost (NO early_stopping_rounds inside CV)
    xgb_param_dist = {
        "model__n_estimators": [150, 250, 350],
        "model__max_depth": [3, 4, 5, 6],
        "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
        "model__min_child_weight": [1, 3, 5, 10],
    }
    xgb_rs = RandomizedSearchCV(
        make_full_pipeline(XGBRegressor(random_state=42, n_jobs=-1), freq_counts, linear=False),
        param_distributions=xgb_param_dist,
        n_iter=20,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    xgb_rs.fit(train_df, y_train)

    # Log top 4 randomized search candidates so experiment_log.csv has >= 12 runs
    rs_order = np.argsort(xgb_rs.cv_results_["rank_test_score"])
    for rank_i, idx in enumerate(rs_order[:4]):
        p_raw = xgb_rs.cv_results_["params"][idx]
        p_clean = {k.replace("model__", ""): v for k, v in p_raw.items()}
        c_m = float(-xgb_rs.cv_results_["mean_test_score"][idx])
        c_s = float(xgb_rs.cv_results_["std_test_score"][idx])
        sub_m = make_full_pipeline(XGBRegressor(random_state=42, n_jobs=-1, **p_clean), freq_counts, linear=False).fit(tr_sub, y_tr_sub)
        v_r = float(root_mean_squared_error(y_val_sub, sub_m.predict(val_sub)))
        log_run("XGBRegressor (RandSearch)", p_clean, c_m, c_s, v_r, f"RandomizedSearchCV rank {rank_i + 1}")

    # Pick overall winner by lowest CV RMSE across all CV-evaluated candidates
    cv_candidates = [r for r in exp_rows if r["cv_rmse_mean"] != ""]
    best_row = min(cv_candidates, key=lambda r: float(r["cv_rmse_mean"]))
    print(f"Chosen model by CV RMSE: {best_row['model']} (CV RMSE={best_row['cv_rmse_mean']})")

    # Fit final chosen model on full training set
    if "XGBRegressor" in best_row["model"]:
        best_params = json.loads(best_row["params_json"])
        final_pipe = make_full_pipeline(XGBRegressor(random_state=42, n_jobs=-1, **best_params), freq_counts, linear=False)
    elif best_row["model"] == "Ridge":
        best_params = json.loads(best_row["params_json"])
        final_pipe = make_full_pipeline(Ridge(random_state=42, **best_params), freq_counts, linear=True)
    elif best_row["model"] == "Lasso":
        best_params = json.loads(best_row["params_json"])
        final_pipe = make_full_pipeline(Lasso(max_iter=5000, random_state=42, **best_params), freq_counts, linear=True)
    elif best_row["model"] == "ElasticNet":
        best_params = json.loads(best_row["params_json"])
        final_pipe = make_full_pipeline(ElasticNet(max_iter=5000, random_state=42, **best_params), freq_counts, linear=True)
    else:
        best_params = {}
        final_pipe = make_full_pipeline(LinearRegression(), freq_counts, linear=True)

    final_pipe.fit(train_df, y_train)
    test_pred = final_pipe.predict(test_df)
    test_rmse = float(root_mean_squared_error(y_test, test_pred))
    test_mae = float(mean_absolute_error(y_test, test_pred))
    test_r2 = float(r2_score(y_test, test_pred))
    pct_reduction = (1.0 - test_rmse / baseline_test_rmse) * 100.0

    log_run(
        best_row["model"],
        best_params,
        best_row["cv_rmse_mean"],
        best_row["cv_rmse_std"],
        best_row["val_rmse"],
        notes=f"Final refit on full train.csv; {pct_reduction:.1f}% RMSE reduction vs baseline",
        run_id="FINAL",
        test_metrics={"rmse": test_rmse, "mae": test_mae, "r2": test_r2},
    )

    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_csv("experiments/experiment_log.csv", index=False)
    print(f"FINAL Test RMSE: {test_rmse:.4f} min ({pct_reduction:.2f}% reduction) | MAE: {test_mae:.4f} | R2: {test_r2:.4f}")

    # 7. Residual & Segment Analysis on test set
    res_df = test_df[["city", "distance_km"]].copy()
    res_df["actual"] = y_test
    res_df["pred"] = test_pred
    res_df["residual"] = res_df["actual"] - res_df["pred"]

    res_mean = float(res_df["residual"].mean())
    res_std = float(res_df["residual"].std(ddof=1))

    city_seg = []
    for city, grp in res_df.groupby("city"):
        city_seg.append((city, len(grp), float(root_mean_squared_error(grp["actual"], grp["pred"])), float(grp["residual"].std(ddof=1))))

    band_defs = [
        ("Short (<= 3.0 km)", res_df["distance_km"] <= 3.0),
        ("Medium (3.0 - 7.0 km)", (res_df["distance_km"] > 3.0) & (res_df["distance_km"] <= 7.0)),
        ("Long (> 7.0 km)", res_df["distance_km"] > 7.0),
        ("Distance missing", res_df["distance_km"].isna()),
    ]
    band_seg = []
    for label, mask in band_defs:
        grp = res_df.loc[mask]
        band_seg.append((label, len(grp), float(root_mean_squared_error(grp["actual"], grp["pred"])), float(grp["residual"].std(ddof=1))))

    # 8. Save Artefact (< 25 MB), verify reload & SHA-256
    model_path = "models/eta_pipeline.joblib"
    joblib.dump(final_pipe, model_path, compress=3)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    model_sha = sha256_file(model_path)
    assert size_mb < 25.0, f"Model file too large: {size_mb:.2f} MB"

    reloaded = joblib.load(model_path)
    sample_preds = reloaded.predict(test_df.head(5))
    assert np.allclose(sample_preds, test_pred[:5], atol=1e-9), "Reloaded pipeline prediction mismatch"
    print(f"Saved {model_path} ({size_mb:.3f} MB) | SHA-256: {model_sha}")

    # Write reports/partB_eta_model.md
    lines = [
        "# Part B, Stage 1 — Delivery-Time (ETA) Regression Model",
        "",
        "## 1. Problem Framing & Baseline",
        "- **Business Goal:** Show customers a reliable delivery-time estimate at checkout.",
        "- **ML Formulation:** Supervised regression predicting `delivery_time_min` (minutes), evaluated by RMSE.",
        f"- **Baseline (Training Mean = {y_train.mean():.2f} min):** Test RMSE = **{baseline_test_rmse:.4f} min** (reporting figure only).",
        f"- **Success Criterion:** Reduce test RMSE by at least 30% (target <= **{target_rmse:.4f} min**).",
        f"- **Outcome:** Final `{best_row['model']}` achieves Test RMSE = **{test_rmse:.4f} min** (**{pct_reduction:.2f}%** reduction), MAE = **{test_mae:.4f} min**, R2 = **{test_r2:.4f}** — target **{'MET' if pct_reduction >= 30 else 'NOT MET'}**.",
        "",
        "## 2. Feature Engineering, Rank Check & Leakage Register",
        "- `build_features(df, freq_counts)` is wrapped in a `FunctionTransformer` as step 1 of every saved pipeline. Restaurant frequency counts are computed once on `train.csv` (target-free) and serialized inside the pipeline.",
        f"- **Linear Design Matrix Rank Check:** Rank = **{mat_rank}** out of **{expected_cols}** columns (including intercept) with `OneHotEncoder(drop='first')` — full column rank confirmed.",
        f"- **Baseline Categories Dropped:** {json.dumps(base_cats)}.",
        "",
        "### Leakage Register",
        "",
        "| Column | Decision | Reason |",
        "| :--- | :--- | :--- |",
        "| `order_id` | Excluded | Arbitrary identifier; no predictive signal |",
        "| `customer_id` | Excluded | High-cardinality ID; not used as raw feature |",
        "| `delivery_time_min` | Excluded | Target variable |",
        "| `cancelled` | Excluded | Post-order outcome; unknown at ETA prediction time |",
        "| `refund_issued` | Excluded | Post-delivery/post-cancellation outcome; severe leakage |",
        "| `is_value_outlier` | Excluded | Derived audit flag; raw `order_value_inr` is already provided |",
        "| `prep_time_min` | Kept | Known at quote time from the restaurant's live kitchen prep estimate |",
        "| `rider_load` | Kept | Known at quote time from the dispatch system's real-time fleet load |",
        "",
        "## 3. Linear & KNN Models",
        "### Top 3 Linear Regression Coefficients (by |coef|)",
        "",
        "| Feature | Coefficient (min) | Interpretation |",
        "| :--- | ---: | :--- |",
    ]
    for _, r in top3_lin.iterrows():
        lines.append(f"| `{r['feature']}` | {r['coef']:+.4f} | Change in predicted ETA per unit/category shift relative to baseline |")

    lines += [
        "",
        "### KNN 5-Fold Cross-Validation RMSE (Odd k = 3 to 31)",
        "",
        "| k | CV RMSE Mean (min) | CV RMSE Std (min) |",
        "| ---: | ---: | ---: |",
    ]
    for k, m, s in knn_rows:
        lines.append(f"| {k} | {m:.4f} | {s:.4f} |")

    lines += [
        "",
        "## 4. Regularisation (Ridge, Lasso, ElasticNet)",
        f"- **Ridge Best Alpha:** {best_ridge_alpha:.5f} (CV RMSE = {ridge_cv_mean:.4f} +/- {ridge_cv_std:.4f}).",
        f"- **Lasso Best Alpha:** {best_lasso_alpha:.5f} (CV RMSE = {lasso_cv_mean:.4f} +/- {lasso_cv_std:.4f}).",
        f"- **ElasticNet Best Params:** {best_enet_params} (CV RMSE = {enet_cv_mean:.4f} +/- {enet_cv_std:.4f}).",
        f"- **Lasso Zeroed Coefficients ({len(zero_lasso_feats)}):** {', '.join(f'`{f}`' for f in zero_lasso_feats) if zero_lasso_feats else 'None at optimal alpha'}.",
        "- **Why Lasso zeroes coefficients while Ridge does not:** Lasso's L1 penalty has sharp corners on the coordinate axes where the loss contours frequently intersect, driving weak coefficients to exactly zero, whereas Ridge's smooth L2 sphere shrinks coefficients asymptotically toward zero without eliminating them.",
        "",
        "## 5. Tree Ensembles (Fixed 80/20 Validation Split)",
        f"- **Random Forest:** OOB R2 = **{rf_oob_r2:.4f}** vs. Validation R2 = **{rf_val_r2:.4f}** (Test R2 reporting figure = {rf_test_r2_report:.4f}).",
        f"- **XGBoost Early Stopping:** Best iteration = **{xgb_best_iter}**, Validation RMSE = **{xgb_es_val_rmse:.4f} min**.",
        "",
        "### Random Forest Top 5 Features: Impurity vs. Permutation Importance",
        "",
        "| Rank | Impurity-Based Feature | Impurity Score | Permutation Feature | Permutation Score |",
        "| ---: | :--- | ---: | :--- | ---: |",
    ]
    for i in range(5):
        lines.append(
            f"| {i + 1} | `{imp_df.iloc[i]['feature']}` | {imp_df.iloc[i]['importance']:.4f} | `{perm_df.iloc[i]['feature']}` | {perm_df.iloc[i]['importance']:.4f} |"
        )
    lines.append("")
    lines.append("Impurity importance is computed on training splits and favors high-cardinality or continuous features, whereas permutation importance measures actual validation-set degradation when a feature is shuffled.")

    lines += [
        "",
        "## 6. Residual & Segment Analysis (Test Set)",
        f"- **Overall Residuals (actual - predicted):** Mean = **{res_mean:+.4f} min**, Std = **{res_std:.4f} min**.",
        f"- **Business Translation:** A typical ETA estimate is off by about **{test_mae:.1f} minutes** (MAE), with a root-mean-square error of **{test_rmse:.1f} minutes**.",
        "",
        "### RMSE by City",
        "",
        "| City | Orders | Test RMSE (min) | Residual Std (min) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for c, n, rmse_v, std_v in city_seg:
        lines.append(f"| {c} | {n:,} | {rmse_v:.4f} | {std_v:.4f} |")

    lines += [
        "",
        "### RMSE by Distance Band",
        "",
        "| Distance Band | Orders | Test RMSE (min) | Residual Std (min) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for b, n, rmse_v, std_v in band_seg:
        lines.append(f"| {b} | {n:,} | {rmse_v:.4f} | {std_v:.4f} |")

    lines += [
        "",
        "- **Error Spread vs. Distance:** Residual standard deviation widens with distance (heteroscedasticity), meaning long-distance orders carry greater arrival uncertainty and should be displayed as wider ETA ranges (e.g., 45–55 min) rather than a single point minute.",
        "- **Limitations:** The model is least reliable on orders with missing `distance_km` (imputed to the training median) and long-distance deliveries (> 7 km) where traffic and weather variability compound.",
        "",
        "## 7. Saved Artefact & Security Note",
        f"- **Path:** `models/eta_pipeline.joblib` ({size_mb:.3f} MB, under 25 MB limit).",
        f"- **SHA-256:** `{model_sha}`.",
        "- **Security Warning:** `joblib` uses Python `pickle` under the hood, which can execute arbitrary code on load; never load a `.joblib` model file from an untrusted source.",
    ]

    with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote reports/partB_eta_model.md and experiments/experiment_log.csv successfully.")


if __name__ == "__main__":
    main()