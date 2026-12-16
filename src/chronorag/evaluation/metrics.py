"""Deterministic document ranking and HotpotQA-style answer metrics."""

import math
import random
import re
import string
from collections import Counter
from collections.abc import Sequence
from statistics import mean


def ranking(predicted: list[str], gold: dict[str, int], k: int) -> dict[str, float | None]:
    selected = list(dict.fromkeys(predicted))[:k]
    relevant = {key for key, grade in gold.items() if grade > 0}
    if not relevant:
        return dict.fromkeys(("recall", "mrr", "ndcg"))
    gains = [gold.get(key, 0) for key in selected]
    ideal = sorted(gold.values(), reverse=True)[:k]

    def dcg(grades: Sequence[int]) -> float:
        return float(sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades)))

    return {
        "recall": len(set(selected) & relevant) / len(relevant),
        "mrr": next((1 / (i + 1) for i, g in enumerate(gains) if g > 0), 0.0),
        "ndcg": dcg(gains) / dcg(ideal),
    }


def normalize_answer(text: str) -> str:
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_scores(predicted: str, answers: tuple[str, ...]) -> dict[str, float | None]:
    if not answers:
        return {"em": None, "f1": None}
    predicted = normalize_answer(predicted)
    scores = []
    for answer in answers:
        gold = normalize_answer(answer)
        overlap = sum((Counter(predicted.split()) & Counter(gold.split())).values())
        f1 = (
            2 * overlap / (len(predicted.split()) + len(gold.split()))
            if overlap
            else float(predicted == gold)
        )
        if predicted != gold and ({predicted, gold} & {"yes", "no", "noanswer"}):
            f1 = 0.0
        scores.append((float(predicted == gold), f1))
    return {"em": max(s[0] for s in scores), "f1": max(s[1] for s in scores)}


def quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def mean_interval(values: list[float], seed: int) -> dict[str, object]:
    if not values:
        return {"n": 0, "mean": None, "ci95": None}
    interval = None
    if len(values) >= 2:
        rng = random.Random(seed)
        samples = [mean(rng.choices(values, k=len(values))) for _ in range(1000)]
        interval = [quantile(samples, 0.025), quantile(samples, 0.975)]
    return {"n": len(values), "mean": mean(values), "ci95": interval}
