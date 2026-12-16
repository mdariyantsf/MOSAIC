from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class BKTParameters:
    learn: float = 0.15
    guess: float = 0.20
    slip: float = 0.10
    initial_mastery: float = 0.20

    def validate(self) -> None:
        for name, value in (("learn", self.learn), ("guess", self.guess), ("slip", self.slip), ("initial_mastery", self.initial_mastery)):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.guess + self.slip >= 1:
            raise ValueError("guess + slip must be less than 1")


def update_mastery(prior: float, correct: bool, params: BKTParameters = BKTParameters()) -> float:
    """Bayesian Knowledge Tracing update for one binary practice observation."""
    params.validate()
    if not 0 <= prior <= 1:
        raise ValueError("prior mastery must be between 0 and 1")
    if correct:
        likelihood_mastered = 1 - params.slip
        likelihood_unmastered = params.guess
    else:
        likelihood_mastered = params.slip
        likelihood_unmastered = 1 - params.guess
    denominator = prior * likelihood_mastered + (1 - prior) * likelihood_unmastered
    posterior = prior if denominator == 0 else prior * likelihood_mastered / denominator
    # Learning may occur after the observation, even when the answer was wrong.
    return posterior + (1 - posterior) * params.learn


def update_concept_map(current: dict[str, float], outcomes: dict[str, bool], params: BKTParameters = BKTParameters()) -> dict[str, float]:
    updated = dict(current)
    for concept, correct in outcomes.items():
        prior = updated.get(concept, params.initial_mastery)
        updated[concept] = round(update_mastery(prior, correct, params), 4)
    return updated


def recommend_concepts(mastery: dict[str, float], limit: int = 5) -> list[tuple[str, float]]:
    return sorted(mastery.items(), key=lambda item: item[1])[:limit]

