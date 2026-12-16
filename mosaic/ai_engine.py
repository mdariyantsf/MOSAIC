from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "response_examples.csv"
MODEL_PATH = ROOT / "data" / "mosaic_response_model.joblib"
LABELS = ("strong", "developing", "misconception")


def pair_text(reference: str, response: str) -> dict[str, float]:
    """Create transparent lexical features from a reference/response pair."""
    import re
    stop = {"the", "a", "an", "and", "or", "is", "are", "of", "to", "in", "it", "that", "this", "for", "with", "as", "be", "by", "on", "into", "from"}
    ref_tokens = {t for t in re.findall(r"[a-z0-9]+", reference.lower()) if t not in stop}
    ans_tokens = {t for t in re.findall(r"[a-z0-9]+", response.lower()) if t not in stop}
    common = ref_tokens & ans_tokens
    overlap = len(common) / max(1, len(ref_tokens))
    precision = len(common) / max(1, len(ans_tokens))
    union = ref_tokens | ans_tokens
    text = response.lower()
    return {
        "reference_coverage": overlap,
        "response_precision": precision,
        "jaccard": len(common) / max(1, len(union)),
        "response_token_count": float(len(ans_tokens)),
        "response_to_reference_length": len(ans_tokens) / max(1, len(ref_tokens)),
        "has_negation": float(any(x in text for x in ("not", "never", "cannot", "can't", "doesn't", "isn't", "no "))),
        "has_uncertainty": float(any(x in text for x in ("maybe", "perhaps", "unsure", "i think", "not sure", "forget"))),
        "has_causal_word": float(any(x in text for x in ("because", "therefore", "so that", "which means", "therefore"))),
    }


def load_examples(path: Path = DATA_PATH):
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["label"] not in LABELS:
                raise ValueError(f"Unknown label: {row['label']}")
            rows.append((pair_text(row["reference"], row["response"]), row["label"]))
    if len(rows) < 18 or len({y for _, y in rows}) != 3:
        raise ValueError("Training data must contain at least 18 examples across all 3 labels")
    return rows


def build_pipeline() -> Pipeline:
    # Small, interpretable supervised model; features are lexical signals, not semantic embeddings.
    return Pipeline([
        ("features", DictVectorizer()),
        ("classifier", DecisionTreeClassifier(max_depth=4, min_samples_leaf=2, class_weight="balanced", random_state=42)),
    ])


def train_and_evaluate(path: Path = DATA_PATH, model_path: Path | None = None) -> dict:
    rows = load_examples(path)
    X = [x for x, _ in rows]
    y = [y for _, y in rows]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = build_pipeline().fit(X_train, y_train)
    predicted = model.predict(X_test)
    metrics = {
        "examples": len(rows), "train_examples": len(X_train), "test_examples": len(X_test),
        "accuracy": float(accuracy_score(y_test, predicted)),
        "macro_f1": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
        "labels": list(LABELS),
        "classification_report": classification_report(y_test, predicted, labels=list(LABELS), output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=list(LABELS)).tolist(),
    }
    # Refit on all labelled examples only after recording held-out evaluation.
    final_model = build_pipeline().fit(X, y)
    if model_path:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_model, model_path)
    return {"model": final_model, "metrics": metrics}


@dataclass
class Diagnosis:
    label: str
    confidence: float
    similarity: float
    feedback: str
    caveat: str = "Automated estimate; check the explanation and your own reasoning."


class MosaicAI:
    def __init__(self, model: Pipeline):
        self.model = model

    @classmethod
    def load_or_train(cls, force_train: bool = False):
        if force_train or not MODEL_PATH.exists():
            result = train_and_evaluate(model_path=MODEL_PATH)
            return cls(result["model"]), result["metrics"]
        return cls(joblib.load(MODEL_PATH)), None

    def diagnose(self, reference: str, response: str) -> Diagnosis:
        response = response.strip()
        if len(response.split()) < 3:
            return Diagnosis("developing", 0.0, 0.0,
                "Try writing a complete explanation in your own words. A very short answer is not enough evidence to diagnose understanding.")
        features = pair_text(reference, response)
        probabilities = self.model.predict_proba([features])[0]
        label = str(self.model.classes_[int(np.argmax(probabilities))])
        confidence = float(np.max(probabilities))
        # Similarity is a transparent lexical overlap signal, not a semantic score.
        similarity = float(features["jaccard"])
        feedback = {
            "strong": "Your response appears to contain several ideas associated with the reference explanation. Try applying the idea to a new situation.",
            "developing": "Some relevant ideas may be present, but the explanation appears incomplete. Add the key relationship or explain why it happens.",
            "misconception": "Your response may reflect a misconception or a different idea. Revisit the concept explanation, then try again in your own words.",
        }[label]
        if confidence < 0.50:
            feedback = "The model is uncertain. Compare your response with the concept explanation and use the practice question as a check. " + feedback
        return Diagnosis(label, confidence, similarity, feedback)


def baseline_predict(reference: str, response: str) -> str:
    """Simple lexical baseline used in tests and transparent model comparison."""
    score = pair_text(reference, response)["reference_coverage"]
    if score >= 0.45:
        return "strong"
    if score >= 0.18:
        return "developing"
    return "misconception"
