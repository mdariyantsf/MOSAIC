from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime, timezone

DATA_DIR = Path(__file__).resolve().parents[1] / "user_data"


def save_progress(learner_id: str, lesson_id: str, score: int, total: int, mastery: dict[str, float] | None = None) -> None:
    """Save only pseudonymous progress locally; no name, email, or network transfer."""
    if not learner_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in learner_id):
        raise ValueError("Learner ID must be a short pseudonymous alphanumeric value")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{learner_id}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"attempts": []}
    except (json.JSONDecodeError, OSError):
        record = {"attempts": []}
    record["attempts"].append({"lesson_id": lesson_id, "score": int(score), "total": int(total), "timestamp": datetime.now(timezone.utc).isoformat()})
    if mastery is not None:
        record["mastery"] = mastery
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def load_progress(learner_id: str) -> dict:
    if not learner_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in learner_id):
        raise ValueError("Invalid learner ID")
    path = DATA_DIR / f"{learner_id}.json"
    if not path.exists():
        return {"attempts": [], "mastery": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"attempts": [], "mastery": {}}
