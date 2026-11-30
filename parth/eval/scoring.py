COMPONENTS = {
    "hellaswag": (25, 1),
    "arc": (25, 1),
    "piqa": (50, 1),
    "arithmark3": (25, 0.65),
}


def leaderboard_scores(metrics: dict[str, float | None]) -> dict[str, float | None]:
    """Score percentages using the Space's getAvg and getIntelligenceIndex."""
    arc = [metrics[key] for key in ("arc_easy", "arc_challenge") if metrics.get(key) is not None]
    metrics = {**metrics, "arc": sum(arc) / len(arc) if arc else None}
    present = [
        (metrics[key], chance, weight)
        for key, (chance, weight) in COMPONENTS.items()
        if metrics.get(key) is not None
    ]
    if len(present) < 2:
        return {"intelligence_index": None, "avg": None}
    return {
        "intelligence_index": sum(
            ((score - chance) / (100 - chance)) * 100 * weight
            for score, chance, weight in present
        ) / sum(weight for _, _, weight in present),
        "avg": sum(score for score, _, _ in present) / len(present),
    }
