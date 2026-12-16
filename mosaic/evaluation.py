from __future__ import annotations
from sklearn.metrics import accuracy_score, f1_score
from .ai_engine import load_examples, baseline_predict


def compare_model_to_baseline():
    rows = load_examples()
    # A deterministic stratified holdout, matching the training evaluation split.
    from sklearn.model_selection import train_test_split
    from .ai_engine import build_pipeline
    X = [x for x, _ in rows]
    y = [label for _, label in rows]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    # The baseline uses the same raw reference/response fields from the corresponding held-out indices.
    import numpy as np
    indices = np.arange(len(rows))
    train_idx, test_idx = train_test_split(indices, test_size=0.25, random_state=42, stratify=y)
    model = build_pipeline().fit([X[i] for i in train_idx], [y[i] for i in train_idx])
    predictions = model.predict(X_test)
    # For reproducibility, extract pairs from the original rows.
    import csv
    from pathlib import Path
    csv_path = Path(__file__).resolve().parents[1] / "data" / "response_examples.csv"
    with csv_path.open(encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f))
    baseline = [baseline_predict(raw[i]["reference"], raw[i]["response"]) for i in test_idx]
    return {
        "examples": len(rows), "test_examples": len(y_test),
        "model_accuracy": float(accuracy_score(y_test, predictions)),
        "model_macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "baseline_accuracy": float(accuracy_score(y_test, baseline)),
        "baseline_macro_f1": float(f1_score(y_test, baseline, average="macro", zero_division=0)),
    }
