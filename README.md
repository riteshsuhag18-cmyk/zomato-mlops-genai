# Food Delivery End-to-End ML, GenAI & MLOps Platform

An end-to-end production machine learning and guardrailed GenAI platform for a food delivery marketplace, covering data engineering, supervised ETA & cancellation modeling, PyTorch neural benchmarking, customer segmentation, anomaly detection, collaborative filtering, hybrid RAG support, FastAPI serving, and drift/fairness monitoring.

## Architecture & Repository Structure

```text
zomato/
├── app/                # FastAPI production service (main.py)
├── data/               # Deterministic synthetic datasets & splits
├── docs/               # Verification logs and documentation
├── experiments/        # Experiment tracking logs (experiment_log.csv)
├── guardrails/         # Input/output safety guardrails (PII & prompt injection)
├── mlops/              # Drift detection (KS/PSI) & city-wise fairness audit
├── models/             # Serialized production artefacts (.joblib, .pt, .json)
├── reports/            # Automated markdown evaluation reports (Parts A–E)
├── scripts/            # Modular training & evaluation pipelines (Parts A–D)
├── src/                # Reusable data cleaning & feature engineering modules
├── tests/              # Automated API smoke tests & latency benchmarks
├── Dockerfile          # Production container image definition
└── requirements.txt    # Python dependencies
