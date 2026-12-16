"""Part B Stage 3: PyTorch Tabular MLP Challenger for ETA Regression."""

import json
import os
import random
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

from src.features import build_features, get_eta_val_split, make_preprocessor


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabularMLP(nn.Module):
    def __init__(self, in_features: int, hidden_dims=(128, 64, 32), dropout: float = 0.15):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main() -> None:
    seed_everything(42)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    y_test = test_df["delivery_time_min"].to_numpy(dtype=np.float32)

    # Exact same fixed 80/20 validation split and training-only freq_counts as Stage 1
    tr_sub, val_sub = get_eta_val_split(train_df)
    y_tr = tr_sub["delivery_time_min"].to_numpy(dtype=np.float32)
    y_val = val_sub["delivery_time_min"].to_numpy(dtype=np.float32)
    freq_counts = train_df["restaurant_id"].value_counts().to_dict()

    prep = make_preprocessor(linear=False)
    X_tr = prep.fit_transform(build_features(tr_sub, freq_counts)).astype(np.float32)
    X_val = prep.transform(build_features(val_sub, freq_counts)).astype(np.float32)
    X_te = prep.transform(build_features(test_df, freq_counts)).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=128,
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_val).to(device)
    X_te_t = torch.from_numpy(X_te).to(device)

    model = TabularMLP(in_features=X_tr.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    criterion = nn.MSELoss()

    max_epochs = 80
    patience = 12
    best_val_rmse = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_losses = []
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            tr_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t).cpu().numpy()
        val_rmse = float(root_mean_squared_error(y_val, val_preds))
        tr_rmse = float(np.sqrt(np.mean(tr_losses)))
        scheduler.step(val_rmse)
        history.append((epoch, tr_rmse, val_rmse))

        if val_rmse < best_val_rmse - 1e-4:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} | Train RMSE: {tr_rmse:.4f} | Val RMSE: {val_rmse:.4f}")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch}, best val RMSE: {best_val_rmse:.4f})")
            break

    train_sec = time.perf_counter() - t0
    assert best_state is not None, "Training failed to record best state"
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        test_preds = model(X_te_t).cpu().numpy()

    assert np.all(np.isfinite(test_preds)), "Non-finite predictions from PyTorch MLP"
    nn_rmse = float(root_mean_squared_error(y_test, test_preds))
    nn_mae = float(mean_absolute_error(y_test, test_preds))
    nn_r2 = float(r2_score(y_test, test_preds))

    # Compare directly against Stage 1 classical champion
    champion_pipe = joblib.load("models/eta_pipeline.joblib")
    champ_preds = champion_pipe.predict(test_df)
    champ_rmse = float(root_mean_squared_error(y_test, champ_preds))
    champ_mae = float(mean_absolute_error(y_test, champ_preds))
    champ_r2 = float(r2_score(y_test, champ_preds))

    # Save PyTorch weights + architecture metadata (< 25 MB)
    pt_path = "models/eta_mlp.pt"
    torch.save(
        {
            "state_dict": best_state,
            "in_features": int(X_tr.shape[1]),
            "hidden_dims": [128, 64, 32],
            "dropout": 0.15,
            "best_epoch": best_epoch,
            "best_val_rmse": best_val_rmse,
        },
        pt_path,
    )
    size_mb = os.path.getsize(pt_path) / (1024 * 1024)
    assert size_mb < 25.0, f"eta_mlp.pt too large: {size_mb:.2f} MB"

    # Reload verification
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    reloaded = TabularMLP(in_features=ckpt["in_features"], hidden_dims=tuple(ckpt["hidden_dims"]), dropout=ckpt["dropout"])
    reloaded.load_state_dict(ckpt["state_dict"])
    reloaded.eval()
    with torch.no_grad():
        check_preds = reloaded(torch.from_numpy(X_te[:5])).numpy()
    assert np.allclose(check_preds, test_preds[:5], atol=1e-5), "Reloaded PyTorch model mismatch"

    winner = "PyTorch TabularMLP" if nn_rmse < champ_rmse else "Stage 1 Classical Champion (Lasso)"
    delta_rmse = nn_rmse - champ_rmse
    print(f"\nPyTorch MLP Test RMSE: {nn_rmse:.4f} | MAE: {nn_mae:.4f} | R2: {nn_r2:.4f} ({train_sec:.1f}s)")
    print(f"Classical Champion RMSE: {champ_rmse:.4f} | Delta: {delta_rmse:+.4f} min | Winner: {winner}")
    print(f"Saved {pt_path} ({size_mb:.3f} MB) and verified reload.")

    # Write reports/partB_neural_challenger.md
    lines = [
        "# Part B, Stage 3 — PyTorch Neural Challenger (ETA Regression)",
        "",
        "## 1. Architecture & Training Setup",
        f"- **Model:** `TabularMLP` (`{X_tr.shape[1]} -> 128 -> 64 -> 32 -> 1`) with `BatchNorm1d`, `ReLU`, and `Dropout(0.15)`.",
        f"- **Optimisation:** `AdamW(lr=3e-3, weight_decay=1e-4)`, `MSELoss`, `ReduceLROnPlateau`, gradient clipping (`max_norm=2.0`), and early stopping (`patience=12`).",
        f"- **Reproducibility:** Fixed seed `42` on `random`, `numpy`, and `torch`; trained on `{device}` in **{train_sec:.2f}s** (best epoch: **{best_epoch}**, best Val RMSE: **{best_val_rmse:.4f} min**).",
        "",
        "## 2. Champion vs. Challenger (Test Set)",
        "",
        "| Model | Test RMSE (min) | Test MAE (min) | Test R2 | Artefact Size |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| Stage 1 Champion (`Lasso`) | {champ_rmse:.4f} | {champ_mae:.4f} | {champ_r2:.4f} | 0.003 MB |",
        f"| Stage 3 Challenger (`TabularMLP`) | {nn_rmse:.4f} | {nn_mae:.4f} | {nn_r2:.4f} | {size_mb:.3f} MB |",
        "",
        f"- **RMSE Delta (MLP - Champion):** `{delta_rmse:+.4f} min`.",
        f"- **Production Decision:** Keep **{winner}** for Part E serving. On clean, structured tabular data with strong linear additive signals (`distance_km`, `prep_time_min`, `rider_load`), regularized linear/tree models remain faster to serve, easier to audit, and competitive with or stronger than MLPs.",
        "",
        "## 3. Saved Artefact & Verification",
        f"- Saved `models/eta_mlp.pt` ({size_mb:.3f} MB, under 25 MB limit) and asserted reloaded predictions match within `1e-5`.",
    ]
    with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote reports/partB_neural_challenger.md successfully.")


if __name__ == "__main__":
    main()
