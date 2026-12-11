import hashlib
import json
import math

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .feature_extractor import extract_features


FEATURE_COLUMNS = [
    "entity_match",
    "attribute_match",
    "value_similarity",
    "temporal_conflict",
    "negation_conflict",
    "evidence_count",
    "retrieval_score",
]


COMPARABLE_FEATURES = [
    "value_similarity",
    "temporal_conflict",
    "negation_conflict",
]


class ContinuityClassifier:
    """Auxiliary narrative continuity classifier."""

    def __init__(
        self,
        model_path: Path,
        metadata_path: Path,
    ):
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        self.model = None
        self.load_error = None

        try:
            self._load_model()

        except Exception as exc:
            self.load_error = (
                f"{type(exc).__name__}: {exc}"
            )

    @property
    def available(self) -> bool:
        return self.model is not None

    def _load_model(self) -> None:
        metadata = json.loads(
            self.metadata_path.read_text(
                encoding="utf-8-sig"
            )
        )

        if (
            metadata["selected_model"]
            != "logistic_regression"
        ):
            raise ValueError(
                "Unexpected selected model."
            )

        if metadata["classification_threshold"] != 0.5:
            raise ValueError(
                "Unexpected classification threshold."
            )

        actual_hash = hashlib.sha256(
            self.model_path.read_bytes()
        ).hexdigest()

        if actual_hash != metadata["model_sha256"]:
            raise ValueError(
                "Model SHA256 verification failed."
            )

        # Only load trusted local project artifacts.
        model = joblib.load(self.model_path)

        if list(model.classes_) != [0, 1]:
            raise ValueError(
                "Unexpected classifier classes."
            )

        if list(model.feature_names_in_) != FEATURE_COLUMNS:
            raise ValueError(
                "Unexpected classifier feature schema."
            )

        self.model = model

    @staticmethod
    def _result(
        status: str,
        reason: str,
        features: dict | None = None,
        prediction: int | None = None,
        score: float | None = None,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "model": "logistic_regression",
            "prediction": prediction,
            "score": score,
            "features": features or {},
            "reason": reason,
            "auxiliary_only": True,
            "calibrated_probability": False,
        }

    def assess(
        self,
        scene: str,
        retrieved: list[dict],
    ) -> dict[str, Any]:

        if not self.available:
            return self._result(
                status="no_disponible",
                reason=(
                    self.load_error
                    or "Model unavailable."
                ),
            )

        if not scene.strip() or not retrieved:
            return self._result(
                status="evidencia_insuficiente",
                reason="No scene or retrieved context.",
            )

        try:
            extracted = extract_features(
                scene,
                retrieved,
            )

            features = {}

            for column in FEATURE_COLUMNS:
                value = extracted[column]

                if value is not None:
                    value = float(value)

                    if not math.isfinite(value):
                        raise ValueError(
                            f"Invalid feature: {column}"
                        )

                    if column == "evidence_count":
                        if value < 0 or not value.is_integer():
                            raise ValueError(
                                "Invalid evidence count."
                            )

                        value = int(value)

                    elif column in {
                        "attribute_match",
                        "temporal_conflict",
                        "negation_conflict",
                    }:
                        if value not in {0, 1}:
                            raise ValueError(
                                f"Invalid binary feature: {column}"
                            )

                    elif not 0 <= value <= 1:
                        raise ValueError(
                            f"Feature out of range: {column}"
                        )

                elif column in {
                    "evidence_count",
                    "retrieval_score",
                }:
                    raise ValueError(
                        f"Required feature missing: {column}"
                    )

                features[column] = value

            comparable = [
                column
                for column in COMPARABLE_FEATURES
                if features[column] is not None
            ]

            if not comparable:
                return self._result(
                    status="evidencia_insuficiente",
                    reason=(
                        "No comparable linguistic features."
                    ),
                    features=features,
                )

            X = pd.DataFrame(
                [
                    {
                        column: (
                            features[column]
                            if features[column] is not None
                            else np.nan
                        )
                        for column in FEATURE_COLUMNS
                    }
                ],
                columns=FEATURE_COLUMNS,
                dtype=float,
            )

            prediction = int(
                self.model.predict(X)[0]
            )

            score = float(
                self.model.predict_proba(X)[0, 1]
            )

            if prediction not in {0, 1}:
                raise ValueError(
                    "Invalid classifier prediction."
                )

            if (
                not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError(
                    "Invalid classifier score."
                )

            status = (
                "posible_incoherencia"
                if prediction == 1
                else "compatible"
            )

            return self._result(
                status=status,
                reason=(
                    "Auxiliary prediction based on "
                    "available linguistic features."
                ),
                features=features,
                prediction=prediction,
                score=score,
            )

        except Exception as exc:
            return self._result(
                status="no_disponible",
                reason=(
                    f"{type(exc).__name__}: {exc}"
                ),
            )
