from storykeeper.feature_extractor import (
    extract_retrieval_features,
    extract_features,
)


def test_empty_retrieved_fragments():
    result = extract_retrieval_features([])

    assert result == {
        "evidence_count": 0,
        "retrieval_score": 0.0,
    }


def test_retrieval_score_uses_highest_similarity():
    retrieved = [
        {"distance": 0.2},
        {"distance": 0.6},
        {"distance": 0.4},
    ]

    result = extract_retrieval_features(retrieved)

    assert result["evidence_count"] == 3
    assert result["retrieval_score"] == 0.9


def test_retrieval_score_normalizes_cosine_range():
    retrieved = [
        {"distance": 0.0},
        {"distance": 2.0},
    ]

    result = extract_retrieval_features(retrieved)

    assert result["retrieval_score"] == 1.0


def test_extract_features_keeps_unimplemented_features_empty():
    result = extract_features(
        scene="Elena llevaba una mochila roja.",
        retrieved=[{"distance": 0.2}],
    )

    assert result["entity_match"] is None
    assert result["attribute_match"] is None
    assert result["value_similarity"] is None
    assert result["temporal_conflict"] is None
    assert result["negation_conflict"] is None
    assert result["evidence_count"] == 1
    assert result["retrieval_score"] == 0.9

def test_extract_features_detects_attribute_value_conflict():
    result = extract_features(
        scene="Elena llevaba una mochila roja.",
        retrieved=[
            {
                "text": "Elena llegó con una mochila azul.",
                "distance": 0.2,
            }
        ],
    )

    assert result["entity_match"] == 1
    assert result["attribute_match"] == 1
    assert result["value_similarity"] == 0.0


def test_extract_features_detects_matching_facts():
    result = extract_features(
        scene="Elena llevaba una mochila azul.",
        retrieved=[
            {
                "text": "Elena llegó con una mochila azul.",
                "distance": 0.2,
            }
        ],
    )

    assert result["entity_match"] == 1
    assert result["attribute_match"] == 1
    assert result["value_similarity"] == 1.0


def test_extract_features_detects_temporal_conflict():
    result = extract_features(
        scene="Elena llegó el martes por la tarde.",
        retrieved=[
            {
                "text": "Elena llegó el lunes por la tarde.",
                "distance": 0.2,
            }
        ],
    )

    assert result["temporal_conflict"] == 1


def test_extract_features_detects_negation_conflict():
    result = extract_features(
        scene="Elena llevaba una brújula.",
        retrieved=[
            {
                "text": "Elena no llevaba una brújula.",
                "distance": 0.2,
            }
        ],
    )

    assert result["negation_conflict"] == 1


def test_extract_features_handles_unmatched_entities():
    result = extract_features(
        scene="Elena llevaba una mochila roja.",
        retrieved=[
            {
                "text": "Martín llevaba una mochila azul.",
                "distance": 0.2,
            }
        ],
    )

    assert result["entity_match"] == 0
    assert result["attribute_match"] is None
    assert result["value_similarity"] is None


def test_extract_features_detects_different_attributes():
    result = extract_features(
        scene="Elena llevaba una mochila de madera.",
        retrieved=[
            {
                "text": "Elena llegó con una mochila azul.",
                "distance": 0.2,
            }
        ],
    )

    assert result["entity_match"] == 1
    assert result["attribute_match"] == 0
    assert result["value_similarity"] is None


def test_extract_features_resolves_explicit_indirect_reference():
    result = extract_features(
        scene="El amigo de Elena llevaba una mochila roja.",
        retrieved=[
            {
                "text": (
                    "Martín es el amigo de Elena. "
                    "Martín llevaba una mochila azul."
                ),
                "distance": 0.2,
            }
        ],
    )

    assert result["entity_match"] == 1
    assert result["attribute_match"] == 1
    assert result["value_similarity"] == 0.0


def test_extract_features_calculates_entity_match_ratio():
    result = extract_features(
        scene=(
            "Elena llevaba una mochila roja. "
            "Hugo conservaba una llave de hierro."
        ),
        retrieved=[
            {
                "text": (
                    "Elena llevaba una mochila azul. "
                    "Martín conservaba una llave de hierro."
                ),
                "distance": 0.2,
            }
        ],
    )

    assert result["entity_match"] == 0.5


def test_extract_features_calculates_value_similarity_ratio():
    result = extract_features(
        scene=(
            "Elena llevaba una mochila roja. "
            "Elena conservaba una llave de hierro."
        ),
        retrieved=[
            {
                "text": (
                    "Elena llevaba una mochila azul. "
                    "Elena conservaba una llave de hierro."
                ),
                "distance": 0.2,
            }
        ],
    )

    assert result["value_similarity"] == 0.5

def test_extract_features_does_not_cross_match_different_objects():
    result = extract_features(
        scene=(
            "Elena llevaba una mochila roja. "
            "Elena conservaba un cuaderno verde."
        ),
        retrieved=[
            {
                "text": (
                    "Elena llevaba una mochila roja. "
                    "Elena conservaba un cuaderno azul."
                ),
                "distance": 0.2,
            }
        ],
    )

    assert result["value_similarity"] == 0.5

def test_temporal_conflict_requires_matching_predicate():
    result = extract_features(
        scene="Elena llevaba una mochila por la tarde.",
        retrieved=[
            {
                "text": "Elena llegó con una mochila por la noche.",
                "distance": 0.2,
            }
        ],
    )

    assert result["temporal_conflict"] is None

def test_matching_pairs_prioritizes_matching_attribute_value():
    result = extract_features(
        scene="Elena llevaba una mochila azul.",
        retrieved=[
            {
                "text": (
                    "Elena llevaba una mochila azul. "
                    "Elena llevaba una mochila roja."
                ),
                "distance": 0.2,
            }
        ],
    )

    assert result["value_similarity"] == 1.0

def test_matching_pairs_discards_ambiguous_candidates():
    result = extract_features(
        scene="Elena llevaba una mochila.",
        retrieved=[
            {
                "text": (
                    "Elena llevaba una mochila azul. "
                    "Elena llevaba una mochila roja."
                ),
                "distance": 0.2,
            }
        ],
    )

    assert result["value_similarity"] is None
def test_extract_features_detects_embedded_negation_conflict():
    result = extract_features(
        scene="Elena llegó llevando una brújula.",
        retrieved=[
            {
                "text": "Elena no llevaba una brújula.",
                "distance": 0.2,
            }
        ],
    )

    assert result["negation_conflict"] == 1


def test_extract_features_detects_matching_embedded_negation():
    result = extract_features(
        scene="Elena llegó llevando una brújula.",
        retrieved=[
            {
                "text": "Elena llevaba una brújula.",
                "distance": 0.2,
            }
        ],
    )

    assert result["negation_conflict"] == 0


def test_extract_features_detects_absence_conflict():
    result = extract_features(
        scene="Elena llegó sin brújula.",
        retrieved=[
            {
                "text": "Elena llevaba una brújula.",
                "distance": 0.2,
            }
        ],
    )

    assert result["negation_conflict"] == 1

def test_detects_alone_vs_accompanied_conflict():
    features = extract_features(
        "Elena llegó acompañada por Martín.",
        [{"text": "Elena llegó sola.", "distance": 0.2}],
    )

    assert features["negation_conflict"] == 1


def test_detects_accompanied_vs_alone_conflict():
    features = extract_features(
        "Elena llegó sola.",
        [{"text": "Elena llegó acompañada por Martín.", "distance": 0.2}],
    )

    assert features["negation_conflict"] == 1


def test_detects_opposite_specific_companion_polarity():
    features = extract_features(
        "Elena llegó acompañada por Martín.",
        [{"text": "Elena no llegó acompañada por Martín.", "distance": 0.2}],
    )

    assert features["negation_conflict"] == 1


def test_does_not_confuse_unknown_companion_with_named_companion():
    features = extract_features(
        "Elena llegó acompañada por Martín.",
        [{"text": "Elena no llegó sola.", "distance": 0.2}],
    )

    assert features["negation_conflict"] == 0


def test_does_not_infer_companion_identity_from_not_alone():
    features = extract_features(
        "Elena no llegó sola.",
        [{"text": "Elena llegó acompañada por Martín.", "distance": 0.2}],
    )

    assert features["negation_conflict"] == 0


def test_resolves_indirect_reference_without_article():
    features = extract_features(
        scene="El amigo de Elena apareció en la estación.",
        retrieved=[
            {
                "text": "Martín es amigo de Elena.",
                "distance": 0.2,
            }
        ],
    )

    assert features["entity_match"] == 1.0


def test_resolves_indirect_reference_with_article():
    features = extract_features(
        scene="El amigo de Elena apareció en la estación.",
        retrieved=[
            {
                "text": "Martín es el amigo de Elena.",
                "distance": 0.2,
            }
        ],
    )

    assert features["entity_match"] == 1.0



def test_temporal_difference_is_not_always_a_conflict():
    result = extract_features(
        scene="La tormenta comenzó aquella misma noche.",
        retrieved=[
            {
                "text": "La tormenta comenzó el lunes por la noche.",
                "distance": 0.2,
            }
        ],
    )

    assert result["temporal_conflict"] is None
