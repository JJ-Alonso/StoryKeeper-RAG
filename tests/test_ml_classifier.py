import json

import pytest

from storykeeper.config import (
    ML_MODEL_PATH,
    ML_METADATA_PATH,
)

from storykeeper.ml_classifier import (
    ContinuityClassifier,
    FEATURE_COLUMNS,
)


@pytest.fixture(scope="module")
def classifier():
    instance = ContinuityClassifier(
        model_path=ML_MODEL_PATH,
        metadata_path=ML_METADATA_PATH,
    )

    assert instance.available, instance.load_error

    return instance


@pytest.fixture
def retrieved():
    return [
        {
            "text": "Elena llevaba una mochila azul.",
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "distance": 0.1,
        }
    ]


def test_classifier_loads_frozen_model(classifier):
    assert classifier.available is True
    assert classifier.load_error is None
    assert list(classifier.model.classes_) == [0, 1]

    assert (
        list(classifier.model.feature_names_in_)
        == FEATURE_COLUMNS
    )


@pytest.mark.parametrize(
    "scene, expected_status, expected_prediction, similarity",
    [
        (
            "Elena llevaba una mochila azul.",
            "compatible",
            0,
            1.0,
        ),
        (
            "Elena llevaba una mochila roja.",
            "posible_incoherencia",
            1,
            0.0,
        ),
        (
            "Elena llevaba una mochila celeste.",
            "compatible",
            0,
            0.85,
        ),
    ],
)
def test_classifier_predicts_controlled_scenes(
    classifier,
    retrieved,
    scene,
    expected_status,
    expected_prediction,
    similarity,
):
    result = classifier.assess(scene, retrieved)

    assert result["status"] == expected_status
    assert result["prediction"] == expected_prediction
    assert 0 <= result["score"] <= 1

    assert (
        result["features"]["value_similarity"]
        == pytest.approx(similarity)
    )

    assert result["auxiliary_only"] is True
    assert result["calibrated_probability"] is False


def test_classifier_abstains_without_comparable_features(
    classifier,
    retrieved,
):
    result = classifier.assess(
        "Elena miraba el horizonte.",
        retrieved,
    )

    assert result["status"] == "evidencia_insuficiente"
    assert result["prediction"] is None
    assert result["score"] is None

    assert result["features"]["value_similarity"] is None
    assert result["features"]["temporal_conflict"] is None
    assert result["features"]["negation_conflict"] is None


def test_classifier_abstains_without_retrieved_context(
    classifier,
):
    result = classifier.assess(
        "Elena llevaba una mochila roja.",
        [],
    )

    assert result["status"] == "evidencia_insuficiente"
    assert result["prediction"] is None
    assert result["score"] is None


def test_classifier_abstains_with_empty_scene(
    classifier,
    retrieved,
):
    result = classifier.assess(
        "   ",
        retrieved,
    )

    assert result["status"] == "evidencia_insuficiente"
    assert result["prediction"] is None


def test_classifier_handles_missing_model(
    tmp_path,
    retrieved,
):
    instance = ContinuityClassifier(
        model_path=tmp_path / "missing.joblib",
        metadata_path=ML_METADATA_PATH,
    )

    assert instance.available is False
    assert instance.load_error is not None

    result = instance.assess(
        "Elena llevaba una mochila roja.",
        retrieved,
    )

    assert result["status"] == "no_disponible"
    assert result["prediction"] is None
    assert result["score"] is None


def test_classifier_handles_missing_metadata(tmp_path):
    instance = ContinuityClassifier(
        model_path=ML_MODEL_PATH,
        metadata_path=tmp_path / "missing.json",
    )

    assert instance.available is False
    assert instance.load_error is not None


def test_classifier_rejects_modified_model(
    tmp_path,
    monkeypatch,
):
    modified_model = tmp_path / "modified.joblib"

    modified_model.write_bytes(
        ML_MODEL_PATH.read_bytes() + b"modified"
    )

    load_calls = []

    def unexpected_load(*args, **kwargs):
        load_calls.append(True)
        raise AssertionError("Untrusted model was loaded")

    monkeypatch.setattr(
        "storykeeper.ml_classifier.joblib.load",
        unexpected_load,
    )

    instance = ContinuityClassifier(
        model_path=modified_model,
        metadata_path=ML_METADATA_PATH,
    )

    assert instance.available is False
    assert "SHA256" in instance.load_error
    assert load_calls == []


@pytest.mark.parametrize(
    "field, value, expected_error",
    [
        (
            "selected_model",
            "decision_tree",
            "Unexpected selected model",
        ),
        (
            "classification_threshold",
            0.35,
            "Unexpected classification threshold",
        ),
    ],
)
def test_classifier_rejects_modified_metadata(
    tmp_path,
    field,
    value,
    expected_error,
):
    metadata = json.loads(
        ML_METADATA_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    metadata[field] = value

    modified_metadata = tmp_path / "metadata.json"

    modified_metadata.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    instance = ContinuityClassifier(
        model_path=ML_MODEL_PATH,
        metadata_path=modified_metadata,
    )

    assert instance.available is False
    assert expected_error in instance.load_error


def test_classifier_handles_feature_extraction_failure(
    classifier,
    retrieved,
    monkeypatch,
):
    def failing_extractor(*args, **kwargs):
        raise RuntimeError("Simulated extraction failure")

    monkeypatch.setattr(
        "storykeeper.ml_classifier.extract_features",
        failing_extractor,
    )

    result = classifier.assess(
        "Elena llevaba una mochila roja.",
        retrieved,
    )

    assert result["status"] == "no_disponible"
    assert result["prediction"] is None
    assert "Simulated extraction failure" in result["reason"]


@pytest.mark.parametrize(
    "feature, invalid_value",
    [
        ("value_similarity", -0.5),
        ("value_similarity", float("nan")),
        ("temporal_conflict", 2),
        ("negation_conflict", -1),
        ("evidence_count", -1),
        ("evidence_count", 1.5),
        ("retrieval_score", None),
        ("retrieval_score", 1.5),
    ],
)
def test_classifier_rejects_invalid_features(
    classifier,
    retrieved,
    monkeypatch,
    feature,
    invalid_value,
):
    features = {
        "entity_match": 1.0,
        "attribute_match": 1.0,
        "value_similarity": 0.0,
        "temporal_conflict": None,
        "negation_conflict": 0.0,
        "evidence_count": 1,
        "retrieval_score": 0.95,
    }

    features[feature] = invalid_value

    monkeypatch.setattr(
        "storykeeper.ml_classifier.extract_features",
        lambda *args, **kwargs: features,
    )

    result = classifier.assess(
        "Elena llevaba una mochila roja.",
        retrieved,
    )

    assert result["status"] == "no_disponible"
    assert result["prediction"] is None
    assert result["score"] is None


def test_classifier_handles_prediction_failure(
    classifier,
    retrieved,
    monkeypatch,
):
    def failing_prediction(*args, **kwargs):
        raise RuntimeError("Simulated prediction failure")

    monkeypatch.setattr(
        classifier.model,
        "predict",
        failing_prediction,
    )

    result = classifier.assess(
        "Elena llevaba una mochila roja.",
        retrieved,
    )

    assert result["status"] == "no_disponible"
    assert result["prediction"] is None
    assert "Simulated prediction failure" in result["reason"]
