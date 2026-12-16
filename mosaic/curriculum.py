from __future__ import annotations
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CURRICULUM_PATH = ROOT / "data" / "curriculum.json"

def load_curriculum(path: Path = CURRICULUM_PATH) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        items = json.load(f)
    if not isinstance(items, list) or not items:
        raise ValueError("Curriculum must be a non-empty JSON list")
    ids = [x.get("id") for x in items]
    if len(ids) != len(set(ids)) or any(not x for x in ids):
        raise ValueError("Every lesson must have a unique, non-empty id")
    known = set(ids)
    for item in items:
        if not item.get("title") or not item.get("concepts") or not item.get("questions"):
            raise ValueError(f"Lesson {item.get('id')} is missing required content")
        for q in item["questions"]:
            if len(q.get("options", [])) < 2 or q.get("answer_index") not in range(len(q["options"])):
                raise ValueError(f"Invalid question in lesson {item['id']}")
        for concept in item["concepts"]:
            for prereq in concept.get("prerequisites", []):
                if prereq not in known:
                    raise ValueError(f"Unknown prerequisite lesson id: {prereq}")
    return items
