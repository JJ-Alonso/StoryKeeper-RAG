import hashlib
import json

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import ConfusionMatrixDisplay

from train_models import (
    FEATURE_COLUMNS,
    calculate_metrics,
    predict_rules,
    print_metrics,
)


BASE = Path(__file__).resolve().parent

MODELS = BASE / "artifacts/models"
REPORTS = BASE / "artifacts/reports"
FIGURES = REPORTS / "figures"

DATASET = BASE / "continuity_dataset.csv"
SPLITS = BASE / "dataset_splits.json"
SELECTION = REPORTS / "model_selection.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_test():
    selection = json.loads(
        SELECTION.read_text(encoding="utf-8-sig")
    )

    assert selection["selected_model"] == "logistic_regression"

    assert sha256(DATASET) == selection["dataset_sha256"]
    assert sha256(SPLITS) == selection["splits_sha256"]

    model_path = MODELS / "logistic_regression.joblib"

    assert sha256(model_path) == selection["model_sha256"]

    df = pd.read_csv(DATASET)

    splits = json.loads(
        SPLITS.read_text(encoding="utf-8-sig")
    )

    test = df[
        df["source_work"].isin(splits["test"])
    ].copy()

    assert len(test) == selection["test_samples"]
    assert test["sample_id"].is_unique
    assert test["label"].isin([0, 1]).all()

    return test, selection


def save_confusion_matrix(name, metrics):
    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=np.array(
            metrics["confusion_matrix"]
        ),
        display_labels=[
            "Compatible",
            "Incoherence",
        ],
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )

    ax.set_title(name.replace("_", " ").title())
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"test_confusion_{name}.png",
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

    fig, ax = plt.subplots(figsize=(12, 6))

    comparison.set_index("model")[metrics].plot(
        kind="bar",
        ax=ax,
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_title("StoryKeeper - Held-out synthetic test")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="lower right")

    fig.tight_layout()

    fig.savefig(
        FIGURES / "test_model_comparison.png",
        dpi=180,
    )

    plt.close(fig)


def main():
    if (REPORTS / "test_results.json").exists():
        raise FileExistsError(
            "Test results already exist. Preserve the original evaluation."
        )

    FIGURES.mkdir(parents=True, exist_ok=True)

    test, selection = load_test()

    X = test[FEATURE_COLUMNS]
    y = test["label"]

    print("TEST DATA:", X.shape)

    print("\nTEST LABELS:")
    print(y.value_counts())

    print("\nTEST WORKS:")
    print(test["source_work"].value_counts())

    results = {}

    predictions = test[
        [
            "sample_id",
            "source_work",
            "category",
            "label",
            "canon",
            "scene",
            "canon_retrieved",
        ]
    ].copy()

    predictions["linguistic_rules"] = predict_rules(X)

    for name in [
        "dummy",
        "logistic_regression",
        "decision_tree",
        "mlp",
    ]:
        model = joblib.load(
            MODELS / f"{name}.joblib"
        )

        assert list(model.classes_) == [0, 1]

        predictions[name] = model.predict(X)

        predictions[f"{name}_score"] = (
            model.predict_proba(X)[:, 1]
        )

    names = [
        "dummy",
        "linguistic_rules",
        "logistic_regression",
        "decision_tree",
        "mlp",
    ]

    for name in names:
        metrics = calculate_metrics(
            y,
            predictions[name],
        )

        results[name] = metrics

        print_metrics(name, metrics)

        save_confusion_matrix(name, metrics)

    comparison = pd.DataFrame([
        {
            "model": name,
            **{
                key: value
                for key, value in metrics.items()
                if key != "confusion_matrix"
            },
        }
        for name, metrics in results.items()
    ])

    comparison = comparison.sort_values(
        "f1",
        ascending=False,
    )

    print("\n" + "=" * 70)
    print("FINAL TEST COMPARISON")
    print("=" * 70)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    selected = selection["selected_model"]

    predictions["correct"] = (
        predictions[selected] == predictions["label"]
    )

    by_work = {}

    print("\nSELECTED MODEL BY WORK:")

    for work, group in predictions.groupby("source_work"):
        metrics = calculate_metrics(
            group["label"],
            group[selected],
        )

        by_work[work] = metrics

        print_metrics(work, metrics)

    print("\nSELECTED MODEL BY CATEGORY:")

    by_category = (
        predictions.groupby("category")["correct"]
        .agg(["count", "sum", "mean"])
        .rename(columns={
            "count": "samples",
            "sum": "correct",
            "mean": "accuracy",
        })
    )

    print(by_category.to_string())

    rules_correct = (
        predictions["linguistic_rules"] == predictions["label"]
    )

    model_correct = predictions["correct"]

    paired_comparison = {
        "both_correct": int(
            (rules_correct & model_correct).sum()
        ),
        "only_model_correct": int(
            (~rules_correct & model_correct).sum()
        ),
        "only_rules_correct": int(
            (rules_correct & ~model_correct).sum()
        ),
        "both_incorrect": int(
            (~rules_correct & ~model_correct).sum()
        ),
    }

    print("\nSELECTED MODEL VS RULES:")
    print(json.dumps(paired_comparison, indent=4))

    errors = predictions[
        ~predictions["correct"]
    ].copy()

    print("\nSELECTED MODEL ERRORS:", len(errors))

    print(
        errors[
            [
                "sample_id",
                "category",
                "label",
                selected,
                f"{selected}_score",
            ]
        ].to_string(index=False)
    )

    comparison.to_csv(
        REPORTS / "test_comparison.csv",
        index=False,
    )

    predictions.to_csv(
        REPORTS / "test_predictions.csv",
        index=False,
    )

    errors.to_csv(
        REPORTS / "test_errors.csv",
        index=False,
    )

    by_category.to_csv(
        REPORTS / "test_category_metrics.csv",
    )

    save_comparison_plot(comparison)

    report = {
        "selected_model": selected,
        "selection_metric": selection["selection_metric"],
        "test_samples": len(test),
        "test_works": sorted(test["source_work"].unique()),
        "model_sha256": selection["model_sha256"],
        "dataset_sha256": selection["dataset_sha256"],
        "splits_sha256": selection["splits_sha256"],
        "results": results,
        "selected_model_by_work": by_work,
        "paired_comparison": paired_comparison,
        "retrained": False,
        "model_selection_changed": False,
    }

    (REPORTS / "test_results.json").write_text(
        json.dumps(report, indent=4) + "\n",
        encoding="utf-8",
    )

    print("\nTEST EVALUATION COMPLETED")
    print("Selected model:", selected)
    print("Reports:", REPORTS)
    print("Figures:", FIGURES)
    print("No model was retrained.")


if __name__ == "__main__":
    main()
