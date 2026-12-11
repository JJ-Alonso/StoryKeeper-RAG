from typing import Any


def assess_linguistic_rules(
    features: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate explicit linguistic conflicts conservatively."""

    conflicts = []

    comparable = [
        name
        for name in (
            "value_similarity",
            "temporal_conflict",
            "negation_conflict",
        )
        if features.get(name) is not None
    ]

    if features.get("value_similarity") == 0:
        conflicts.append("value_conflict")

    if features.get("temporal_conflict") == 1:
        conflicts.append("temporal_conflict")

    if features.get("negation_conflict") == 1:
        conflicts.append("negation_conflict")

    if conflicts:
        status = "posible_incoherencia"

    elif not comparable:
        status = "evidencia_insuficiente"

    else:
        status = "sin_discrepancias_detectadas"

    return {
        "status": status,
        "conflicts": conflicts,
        "comparable_features": comparable,
    }
