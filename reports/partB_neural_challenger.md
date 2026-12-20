# Part B, Stage 3 — PyTorch Neural Challenger (ETA Regression)

## 1. Architecture & Training Setup
- **Model:** `TabularMLP` (`37 -> 128 -> 64 -> 32 -> 1`) with `BatchNorm1d`, `ReLU`, and `Dropout(0.15)`.
- **Optimisation:** `AdamW(lr=3e-3, weight_decay=1e-4)`, `MSELoss`, `ReduceLROnPlateau`, gradient clipping (`max_norm=2.0`), and early stopping (`patience=12`).
- **Reproducibility:** Fixed seed `42` on `random`, `numpy`, and `torch`; trained on `cpu` in **7.68s** (best epoch: **18**, best Val RMSE: **4.9847 min**).

## 2. Champion vs. Challenger (Test Set)

| Model | Test RMSE (min) | Test MAE (min) | Test R2 | Artefact Size |
| :--- | ---: | ---: | ---: | ---: |
| Stage 1 Champion (`Lasso`) | 4.9104 | 3.5372 | 0.8892 | 0.003 MB |
| Stage 3 Challenger (`TabularMLP`) | 5.1068 | 3.6933 | 0.8801 | 0.068 MB |

- **RMSE Delta (MLP - Champion):** `+0.1963 min`.
- **Production Decision:** Keep **Stage 1 Classical Champion (Lasso)** for Part E serving. On clean, structured tabular data with strong linear additive signals (`distance_km`, `prep_time_min`, `rider_load`), regularized linear/tree models remain faster to serve, easier to audit, and competitive with or stronger than MLPs.

## 3. Saved Artefact & Verification
- Saved `models/eta_mlp.pt` (0.068 MB, under 25 MB limit) and asserted reloaded predictions match within `1e-5`.
