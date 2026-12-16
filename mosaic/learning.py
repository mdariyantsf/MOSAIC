from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from .ai_engine import MosaicAI

@dataclass
class QuizResult:
    score: int
    total: int
    concept_scores: dict[str, tuple[int, int]]
    review_concepts: list[str]


def grade_quiz(lesson: dict[str, Any], answers: dict[int, int]) -> QuizResult:
    scores = defaultdict(lambda: [0, 0])
    score = 0
    for idx, question in enumerate(lesson["questions"]):
        concept = question["concept"]
        scores[concept][1] += 1
        if answers.get(idx) == question["answer_index"]:
            score += 1
            scores[concept][0] += 1
    review = [name for name, (correct, total) in scores.items() if correct < total]
    return QuizResult(score, len(lesson["questions"]), {k: (v[0], v[1]) for k, v in scores.items()}, review)


def build_learning_path(lessons: list[dict], history: dict[str, float] | None = None) -> list[dict]:
    """Prioritise weak lessons while always placing declared prerequisites first."""
    history = history or {}
    by_id = {x["id"]: x for x in lessons}
    dependencies = {
        lesson["id"]: {p for concept in lesson["concepts"] for p in concept.get("prerequisites", [])}
        for lesson in lessons
    }
    ordered: list[dict] = []
    completed: set[str] = set()
    while len(completed) < len(lessons):
        ready = [lesson_id for lesson_id, deps in dependencies.items()
                 if lesson_id not in completed and deps.issubset(completed)]
        if not ready:
            raise ValueError("Curriculum prerequisite graph contains a cycle or missing dependency")
        # Choose the weakest available lesson; prerequisite constraints remain satisfied.
        chosen = min(ready, key=lambda lesson_id: (history.get(lesson_id, 0.0), [x["id"] for x in lessons].index(lesson_id)))
        completed.add(chosen)
        ordered.append(by_id[chosen])
    return ordered


def diagnose_notes(text: str, concepts: list[dict], ai: MosaicAI) -> list[dict]:
    """Find the closest curriculum concepts in user notes; report lexical evidence transparently."""
    words = set(text.lower().split())
    results = []
    for concept in concepts:
        reference = concept["explanation"]
        ref_words = set(reference.lower().split())
        overlap = len(words & ref_words) / max(1, len(ref_words))
        results.append({"name": concept["name"], "overlap": overlap, "explanation": reference})
    return sorted(results, key=lambda x: x["overlap"], reverse=True)

