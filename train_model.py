from __future__ import annotations
import json
from pathlib import Path
from mosaic.ai_engine import train_and_evaluate
from mosaic.evaluation import compare_model_to_baseline

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    trained = train_and_evaluate(model_path=ROOT / "data" / "mosaic_response_model.joblib")
    comparison = compare_model_to_baseline()
    report = {"holdout_evaluation": trained["metrics"], "baseline_comparison": comparison}
    (ROOT / "data" / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))
    print("Saved local model and evaluation_report.json")
