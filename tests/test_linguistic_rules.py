import pytest

from storykeeper.linguistic_rules import assess_linguistic_rules


@pytest.mark.parametrize(
    "features, expected_conflict",
    [
        ({"value_similarity": 0.0}, "value_conflict"),
        ({"temporal_conflict": 1}, "temporal_conflict"),
        ({"negation_conflict": 1}, "negation_conflict"),
    ],
)
def test_rules_detect_individual_conflicts(
    features,
    expected_conflict,
):
    result = assess_linguistic_rules(features)

    assert result["status"] == "posible_incoherencia"
    assert expected_conflict in result["conflicts"]


def test_rules_detect_multiple_conflicts():
    result = assess_linguistic_rules({
        "value_similarity": 0.0,
        "temporal_conflict": 1,
        "negation_conflict": 1,
    })

    assert result["status"] == "posible_incoherencia"
    assert len(result["conflicts"]) == 3


def test_rules_do_not_flag_compatible_values():
    result = assess_linguistic_rules({
        "value_similarity": 1.0,
        "temporal_conflict": 0,
        "negation_conflict": 0,
    })

    assert result["status"] == "sin_discrepancias_detectadas"
    assert result["conflicts"] == []


def test_rules_accept_partial_value_similarity():
    result = assess_linguistic_rules({
        "value_similarity": 0.85,
        "temporal_conflict": None,
        "negation_conflict": None,
    })

    assert result["status"] == "sin_discrepancias_detectadas"


def test_rules_abstain_without_comparable_features():
    result = assess_linguistic_rules({
        "entity_match": 1.0,
        "value_similarity": None,
        "temporal_conflict": None,
        "negation_conflict": None,
        "evidence_count": 3,
        "retrieval_score": 0.85,
    })

    assert result["status"] == "evidencia_insuficiente"
    assert result["conflicts"] == []


def test_rules_abstain_with_empty_features():
    result = assess_linguistic_rules({})

    assert result["status"] == "evidencia_insuficiente"


def test_rules_detect_conflict_with_missing_features():
    result = assess_linguistic_rules({
        "value_similarity": 0.0,
        "temporal_conflict": None,
        "negation_conflict": None,
    })

    assert result["status"] == "posible_incoherencia"
    assert result["conflicts"] == ["value_conflict"]
