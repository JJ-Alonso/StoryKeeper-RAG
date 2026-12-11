from typing import Any


def assess_diagnosis_consistency(
    analysis: dict[str, Any],
    validated_evidence: list[dict],
) -> dict[str, Any]:
    """Check structural consistency without claiming semantic validation."""

    original_result = analysis["resultado"]
    result = original_result
    warnings = []

    has_problems = bool(analysis["problemas"])

    verified_count = sum(
        item.get("valid") is True
        for item in validated_evidence
    )

    if original_result == "coherente":
        if has_problems:
            result = "evidencia_insuficiente"

            warnings.append(
                "El modelo declara coherencia, pero enumera "
                "posibles discrepancias."
            )

        if verified_count == 0:
            result = "evidencia_insuficiente"

            warnings.append(
                "El diagnostico de coherencia carece de "
                "citas verificadas."
            )

    elif original_result == "posible_incoherencia":
        if not has_problems:
            result = "evidencia_insuficiente"

            warnings.append(
                "El modelo declara una posible incoherencia "
                "sin describir ninguna discrepancia."
            )

        if verified_count == 0:
            result = "evidencia_insuficiente"

            warnings.append(
                "La posible incoherencia carece de "
                "citas verificadas."
            )

    return {
        "original_result": original_result,
        "result": result,
        "adjusted": result != original_result,
        "warnings": warnings,
        "verified_evidence_count": verified_count,
        "semantic_validation": False,
    }
