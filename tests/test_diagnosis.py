import pytest

from storykeeper.diagnosis import assess_diagnosis_consistency


@pytest.mark.parametrize(
    "original, problems, verified, expected",
    [
        ("coherente", False, True, "coherente"),
        ("coherente", False, False, "evidencia_insuficiente"),
        ("coherente", True, True, "evidencia_insuficiente"),
        ("coherente", True, False, "evidencia_insuficiente"),

        ("posible_incoherencia", True, True, "posible_incoherencia"),
        ("posible_incoherencia", True, False, "evidencia_insuficiente"),
        ("posible_incoherencia", False, True, "evidencia_insuficiente"),
        ("posible_incoherencia", False, False, "evidencia_insuficiente"),

        ("evidencia_insuficiente", False, False, "evidencia_insuficiente"),
        ("evidencia_insuficiente", False, True, "evidencia_insuficiente"),
        ("evidencia_insuficiente", True, False, "evidencia_insuficiente"),
        ("evidencia_insuficiente", True, True, "evidencia_insuficiente"),
    ],
)
def test_diagnosis_consistency(
    original,
    problems,
    verified,
    expected,
):
    analysis = {
        "resultado": original,
        "problemas": (
            [{"descripcion": "Possible conflict"}]
            if problems
            else []
        ),
    }

    evidence = [{"valid": verified}]

    result = assess_diagnosis_consistency(
        analysis,
        evidence,
    )

    assert result["original_result"] == original
    assert result["result"] == expected
    assert result["adjusted"] == (original != expected)
    assert result["semantic_validation"] is False

    if result["adjusted"]:
        assert result["warnings"]


def test_diagnosis_rejects_empty_evidence():
    result = assess_diagnosis_consistency(
        {
            "resultado": "coherente",
            "problemas": [],
        },
        [],
    )

    assert result["result"] == "evidencia_insuficiente"
    assert result["verified_evidence_count"] == 0


def test_diagnosis_counts_only_verified_evidence():
    result = assess_diagnosis_consistency(
        {
            "resultado": "posible_incoherencia",
            "problemas": [{"descripcion": "Conflict"}],
        },
        [
            {"valid": False},
            {"valid": True},
            {"valid": False},
        ],
    )

    assert result["verified_evidence_count"] == 1
    assert result["result"] == "posible_incoherencia"


def test_diagnosis_does_not_mutate_original_analysis():
    analysis = {
        "resultado": "coherente",
        "problemas": [{"descripcion": "Conflict"}],
    }

    result = assess_diagnosis_consistency(
        analysis,
        [{"valid": True}],
    )

    assert analysis["resultado"] == "coherente"
    assert result["result"] == "evidencia_insuficiente"
    assert result["original_result"] == "coherente"
