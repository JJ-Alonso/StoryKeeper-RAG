import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


BASE = Path(__file__).resolve().parent

DATASET_PATH = BASE / "continuity_dataset.csv"
SPLITS_PATH = BASE / "dataset_splits.json"

MODELS_DIR = BASE / "artifacts" / "models"
REPORTS_DIR = BASE / "artifacts" / "reports"

RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "entity_match",
    "attribute_match",
    "value_similarity",
    "temporal_conflict",
    "negation_conflict",
    "evidence_count",
    "retrieval_score",
]


def load_partitions():
    df = pd.read_csv(DATASET_PATH)

    splits = json.loads(
        SPLITS_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    assigned = [
        work
        for works in splits.values()
        for work in works
    ]

    assert len(assigned) == len(set(assigned))
    assert set(assigned) == set(df["source_work"])
    assert df["sample_id"].is_unique
    assert df["label"].isin([0, 1]).all()

    mapping = {
        work: split
        for split, works in splits.items()
        for work in works
    }

    df["split"] = df["source_work"].map(mapping)

    assert df["split"].notna().all()

    assert (
        df.groupby("source_group")["split"]
        .nunique()
        .max() == 1
    )

    train = df[df["split"] == "train"].copy()

    validation = df[
        df["split"] == "validation"
    ].copy()

    assert len(train) == 240
    assert len(validation) == 64

    return train, validation


def build_preprocessor():
    return FeatureUnion([
        (
            "values",
            SimpleImputer(
                strategy="constant",
                fill_value=0,
            ),
        ),
        (
            "missing",
            MissingIndicator(
                features="all",
            ),
        ),
    ])


def build_pipeline(classifier, scale=False):
    steps = [
        ("preprocessing", build_preprocessor()),
    ]

    if scale:
        steps.append(
            ("scaler", StandardScaler())
        )

    steps.append(
        ("classifier", classifier)
    )

    return Pipeline(steps)


def build_models():
    return {
        "dummy": build_pipeline(
            DummyClassifier(
                strategy="most_frequent",
            )
        ),

        "logistic_regression": build_pipeline(
            LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            scale=True,
        ),

        "decision_tree": build_pipeline(
            DecisionTreeClassifier(
                max_depth=5,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
            )
        ),

        "mlp": build_pipeline(
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                solver="lbfgs",
                alpha=0.01,
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            scale=True,
        ),
    }


def predict_rules(X):
    value_conflict = (
        X["value_similarity"] == 0
    )

    temporal_conflict = (
        X["temporal_conflict"] == 1
    )

    negation_conflict = (
        X["negation_conflict"] == 1
    )

    return (
        value_conflict
        | temporal_conflict
        | negation_conflict
    ).astype(int).to_numpy()


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true, y_pred
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).tolist(),
    }


def print_metrics(name, metrics):
    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    for metric, value in metrics.items():
        if metric == "confusion_matrix":
            continue

        print(f"{metric}: {value:.4f}")

    print("\nConfusion matrix:")

    print(
        np.array(
            metrics["confusion_matrix"]
        )
    )


def main():
    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation = load_partitions()

    X_train = train[FEATURE_COLUMNS]
    y_train = train["label"]

    X_val = validation[FEATURE_COLUMNS]
    y_val = validation["label"]

    print("TRAINING DATA:", X_train.shape)
    print("VALIDATION DATA:", X_val.shape)

    print("\nTRAIN LABELS:")
    print(y_train.value_counts())

    print("\nVALIDATION LABELS:")
    print(y_val.value_counts())

    results = {}

    predictions = validation[
        [
            "sample_id",
            "source_work",
            "category",
            "label",
        ]
    ].copy()

    rule_train = predict_rules(X_train)
    rule_val = predict_rules(X_val)

    results["linguistic_rules"] = {
        "train": calculate_metrics(
            y_train, rule_train
        ),
        "validation": calculate_metrics(
            y_val, rule_val
        ),
    }

    predictions["linguistic_rules"] = rule_val

    print_metrics(
        "linguistic_rules",
        results["linguistic_rules"]["validation"],
    )

    for name, model in build_models().items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        results[name] = {
            "train": calculate_metrics(
                y_train, train_pred
            ),
            "validation": calculate_metrics(
                y_val, val_pred
            ),
        }

        predictions[name] = val_pred

        predictions[f"{name}_score"] = (
            model.predict_proba(X_val)[:, 1]
        )

        joblib.dump(
            model,
            MODELS_DIR / f"{name}.joblib",
        )

        print_metrics(
            name,
            results[name]["validation"],
        )

    comparison = pd.DataFrame([
        {
            "model": name,
            "train_f1": metrics["train"]["f1"],
            "validation_f1": metrics["validation"]["f1"],
            "validation_accuracy": metrics["validation"]["accuracy"],
            "validation_precision": metrics["validation"]["precision"],
            "validation_recall": metrics["validation"]["recall"],
            "validation_balanced_accuracy": metrics["validation"]["balanced_accuracy"],
        }
        for name, metrics in results.items()
    ])

    comparison = comparison.sort_values(
        "validation_f1",
        ascending=False,
    )

    comparison.to_csv(
        REPORTS_DIR / "validation_comparison.csv",
        index=False,
    )

    predictions.to_csv(
        REPORTS_DIR / "validation_predictions.csv",
        index=False,
    )

    report = {
        "random_state": RANDOM_STATE,
        "features": FEATURE_COLUMNS,
        "train_samples": len(train),
        "validation_samples": len(validation),
        "test_evaluated": False,
        "results": results,
    }

    (
        REPORTS_DIR / "training_results.json"
    ).write_text(
        json.dumps(
            report,
            indent=4,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nModels saved:", MODELS_DIR)
    print("Reports saved:", REPORTS_DIR)
    print("Test partition not evaluated.")


if __name__ == "__main__":
    main()
