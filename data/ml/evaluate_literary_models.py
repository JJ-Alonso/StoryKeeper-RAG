import hashlib
import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay

from train_models import (
    FEATURE_COLUMNS,
    calculate_metrics,
    predict_rules,
    print_metrics,
)


BASE = Path(__file__).resolve().parent

ARTIFACTS = BASE / "artifacts"
MODELS = ARTIFACTS / "models"
REPORTS = ARTIFACTS / "reports"

LITERARY = REPORTS / "literary"
FIGURES = LITERARY / "figures"

DATASET = LITERARY / "literary_dataset.csv"
RETRIEVAL = LITERARY / "literary_retrieval.jsonl"

GENERATION_SUMMARY = (
    LITERARY / "literary_generation_summary.json"
)

MANIFEST = (
    BASE / "literary" / "evaluation_manifest.json"
)

SELECTION = REPORTS / "model_selection.json"

RESULTS = LITERARY / "literary_test_results.json"


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def verify_hash(path, expected):
    actual = sha256(path)

    if actual != expected:
        raise RuntimeError(
            f"SHA256 mismatch: {path}"
        )


def load_dataset():
    summary = read_json(GENERATION_SUMMARY)

    verify_hash(
        DATASET,
        summary["dataset_sha256"],
    )

    verify_hash(
        RETRIEVAL,
        summary["retrieval_sha256"],
    )

    verify_hash(
        MANIFEST,
        summary["manifest_sha256"],
    )

    assert summary["classifier_evaluated"] is False
    assert summary["model_retrained"] is False

    df = pd.read_csv(
        DATASET,
        encoding="utf-8-sig",
    )

    assert len(df) == 160
    assert df["sample_id"].is_unique

    assert (
        df["label"].value_counts().to_dict()
        == {0: 80, 1: 80}
    )

    assert set(df["source_type"]) == {"literary"}

    assert (
        df.groupby("source_work").size().to_dict()
        == {
            "don_quijote": 40,
            "la_regenta": 40,
            "lazarillo_de_tormes": 40,
            "los_pazos_de_ulloa": 40,
        }
    )

    assert set(
        df["canon_retrieved"].unique()
    ).issubset({0, 1})

    hits = df["canon_retrieved"] == 1
    misses = ~hits

    assert df.loc[
        hits, "canon_rank"
    ].between(1, 4).all()

    assert df.loc[
        misses, "canon_rank"
    ].isna().all()

    assert int(hits.sum()) == 89

    assert df["evidence_count"].eq(4).all()

    assert df["retrieval_score"].between(
        0, 1
    ).all()

    records = []

    with RETRIEVAL.open(
        encoding="utf-8"
    ) as file:
        for line in file:
            records.append(json.loads(line))

    assert len(records) == 160

    assert {
        record["sample_id"]
        for record in records
    } == set(df["sample_id"])

    print("LITERARY DATASET INTEGRITY: PASSED")

    return df, summary


def save_confusion_matrix(
    y,
    prediction,
    name,
):
    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    ConfusionMatrixDisplay.from_predictions(
        y,
        prediction,
        labels=[0, 1],
        display_labels=[
            "Compatible",
            "Incoherence",
        ],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )

    ax.set_title(
        f"Literary evaluation: {name}"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"literary_confusion_{name}.png",
        dpi=180,
    )

    plt.close(fig)


def save_comparison_plot(comparison):
    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
    ]

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    comparison.set_index("model")[
        metrics
    ].plot.bar(
        ax=ax,
        rot=0,
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(
        "External literary evaluation"
    )

    ax.legend(loc="upper right")

    fig.tight_layout()

    fig.savefig(
        FIGURES / "literary_model_comparison.png",
        dpi=180,
    )

    plt.close(fig)


def evaluate_subset(
    df,
    prediction_columns,
):
    results = {}

    for name, column in prediction_columns.items():
        results[name] = calculate_metrics(
            df["label"].to_numpy(),
            df[column].to_numpy(),
        )

    return results


def main():
    if RESULTS.exists():
        raise FileExistsError(RESULTS)

    df, generation = load_dataset()

    selection = read_json(SELECTION)

    assert (
        selection["selected_model"]
        == "logistic_regression"
    )

    model_path = (
        MODELS / "logistic_regression.joblib"
    )

    verify_hash(
        model_path,
        selection["model_sha256"],
    )

    model = joblib.load(model_path)

    assert list(model.classes_) == [0, 1]

    print("FROZEN MODEL SHA256: VERIFIED")

    X = df[FEATURE_COLUMNS].copy()
    y = df["label"].to_numpy()

    print("\nDATASET SHAPE:", X.shape)

    print("\nFEATURE COVERAGE:")

    for column in FEATURE_COLUMNS:
        available = int(
            X[column].notna().sum()
        )

        print(
            f"  {column}: "
            f"{available}/{len(X)}"
        )

    predictions = {
        "dummy": np.zeros(
            len(df),
            dtype=int,
        ),
        "linguistic_rules": np.asarray(
            predict_rules(X),
            dtype=int,
        ),
        "logistic_regression": model.predict(X),
    }

    probabilities = model.predict_proba(X)[:, 1]

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    df["logistic_score"] = probabilities

    FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_rows = []
    results = {}
    prediction_columns = {}

    for name, prediction in predictions.items():
        column = f"prediction_{name}"

        df[column] = prediction
        prediction_columns[name] = column

        metrics = calculate_metrics(
            y,
            prediction,
        )

        results[name] = metrics

        print("\nMODEL:", name)
        print(json.dumps(metrics, indent=2))

        print(
            "Predicted contradictions:",
            int(np.sum(prediction == 1)),
        )

        comparison_rows.append({
            "model": name,
            **{
                key: value
                for key, value in metrics.items()
                if isinstance(
                    value,
                    (int, float),
                )
            },
        })

        save_confusion_matrix(
            y,
            prediction,
            name,
        )

    comparison = pd.DataFrame(
        comparison_rows
    ).sort_values(
        "f1",
        ascending=False,
    )

    print("\nMODEL COMPARISON:")
    print(comparison.to_string(index=False))

    df["logistic_correct"] = (
        df["prediction_logistic_regression"]
        == df["label"]
    )

    df["rules_correct"] = (
        df["prediction_linguistic_rules"]
        == df["label"]
    )

    by_work = {}

    print("\nRESULTS BY WORK:")

    for work, subset in df.groupby("source_work"):
        by_work[work] = evaluate_subset(
            subset,
            prediction_columns,
        )

        print("\nWORK:", work)

        for name, metrics in by_work[work].items():
            print(
                name,
                "| accuracy:",
                round(metrics["accuracy"], 4),
                "| f1:",
                round(metrics["f1"], 4),
            )

    by_retrieval = {}

    print("\nRESULTS BY RETRIEVAL:")

    for hit, subset in df.groupby(
        "canon_retrieved"
    ):
        name = "hit" if hit == 1 else "miss"

        by_retrieval[name] = {
            "samples": len(subset),
            "metrics": evaluate_subset(
                subset,
                prediction_columns,
            ),
        }

        print("\nRETRIEVAL:", name)
        print(
            json.dumps(
                by_retrieval[name],
                indent=2,
            )
        )

    category_rows = []

    for category, subset in df.groupby("category"):
        metrics = evaluate_subset(
            subset,
            prediction_columns,
        )

        for name, values in metrics.items():
            category_rows.append({
                "category": category,
                "model": name,
                "samples": len(subset),
                "accuracy": values["accuracy"],
                "precision": values["precision"],
                "recall": values["recall"],
                "f1": values["f1"],
            })

    categories = pd.DataFrame(
        category_rows
    )

    paired = {
        "both_correct": int(
            (
                df["logistic_correct"]
                & df["rules_correct"]
            ).sum()
        ),
        "only_model_correct": int(
            (
                df["logistic_correct"]
                & ~df["rules_correct"]
            ).sum()
        ),
        "only_rules_correct": int(
            (
                ~df["logistic_correct"]
                & df["rules_correct"]
            ).sum()
        ),
        "both_incorrect": int(
            (
                ~df["logistic_correct"]
                & ~df["rules_correct"]
            ).sum()
        ),
    }

    assert sum(paired.values()) == 160

    errors = df.loc[
        ~df["logistic_correct"]
    ].copy()

    print("\nPAIRED COMPARISON:")
    print(json.dumps(paired, indent=2))

    print("\nLOGISTIC ERRORS:", len(errors))

    print("\nLOGISTIC SCORE DISTRIBUTION:")
    print(
        df.groupby("label")[
            "logistic_score"
        ].describe().to_string()
    )

    comparison.to_csv(
        LITERARY / "literary_model_comparison.csv",
        index=False,
        encoding="utf-8",
    )

    df.to_csv(
        LITERARY / "literary_predictions.csv",
        index=False,
        encoding="utf-8",
    )

    errors.to_csv(
        LITERARY / "literary_errors.csv",
        index=False,
        encoding="utf-8",
    )

    categories.to_csv(
        LITERARY / "literary_category_metrics.csv",
        index=False,
        encoding="utf-8",
    )

    save_comparison_plot(comparison)

    report = {
        "experiment_version": "1.0",
        "source_type": "literary",
        "samples": len(df),
        "selected_model": "logistic_regression",
        "model_sha256": sha256(model_path),
        "dataset_sha256": sha256(DATASET),
        "manifest_sha256": sha256(MANIFEST),
        "feature_columns": FEATURE_COLUMNS,
        "retrieval": generation["overall"],
        "results": results,
        "by_work": by_work,
        "by_retrieval": by_retrieval,
        "paired_comparison": paired,
        "model_retrained": False,
        "model_selection_changed": False,
        "independently_reviewed": False,
    }

    RESULTS.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print("\nLITERARY MODEL EVALUATION COMPLETED")
    print("Results:", RESULTS)


if __name__ == "__main__":
    main()
