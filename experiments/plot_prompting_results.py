import argparse
import csv
import hashlib
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def percentage(value):
    return value * 100 if value is not None else np.nan


def save_figure(fig, output, name):
    path = output / name

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("CREATED:", path)


def grouped_bars(
    labels,
    series,
    title,
    ylabel,
    output,
    filename,
    maximum=100,
):
    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = np.arange(len(labels))
    width = 0.8 / len(series)

    for index, (name, values) in enumerate(series):
        offset = (
            index - (len(series) - 1) / 2
        ) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=name,
        )

        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ax.annotate(
                    f"{value:.1f}",
                    (
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                    ),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )

    ax.set_xticks(x, labels)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, maximum * 1.15)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=min(len(series), 3),
        frameon=False,
    )

    save_figure(fig, output, filename)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "run_directory",
        type=Path,
    )

    args = parser.parse_args()
    run = args.run_directory

    automatic = read_json(run / "summary.json")
    semantic = read_json(run / "semantic_summary.json")

    results_path = run / "results.jsonl"
    review_path = run / "semantic_review.csv"

    assert automatic["results_sha256"] == sha256(
        results_path
    )

    assert semantic["hashes"]["results_sha256"] == sha256(
        results_path
    )

    assert semantic["hashes"]["semantic_review_sha256"] == sha256(
        review_path
    )

    assert semantic["hashes"]["automatic_summary_sha256"] == sha256(
        run / "summary.json"
    )

    assert semantic["semantic_review_completed"]

    rows = [
        json.loads(line)
        for line in results_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    with review_path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reviews = list(csv.DictReader(file))

    assert len(rows) == len(reviews) == 48

    output = run / "figures"
    output.mkdir(exist_ok=False)

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    configurations = sorted(
        automatic["by_configuration"]
    )

    config_metrics = automatic["by_configuration"]
    semantic_metrics = semantic["by_configuration"]

    # 1. Structural compliance.

    grouped_bars(
        configurations,
        [
            (
                "Valid JSON",
                [
                    percentage(
                        config_metrics[c]["json_parseable_rate"]
                    )
                    for c in configurations
                ],
            ),
            (
                "Valid schema",
                [
                    percentage(
                        config_metrics[c]["schema_valid_rate"]
                    )
                    for c in configurations
                ],
            ),
        ],
        "Structural compliance by configuration",
        "Compliance (%)",
        output,
        "01_structural_compliance.png",
    )

    # 2. Diagnostic and semantic accuracy.

    grouped_bars(
        configurations,
        [
            (
                "Original diagnosis",
                [
                    percentage(
                        config_metrics[c]["original_accuracy"]
                    )
                    for c in configurations
                ],
            ),
            (
                "Final diagnosis",
                [
                    percentage(
                        config_metrics[c]["final_accuracy"]
                    )
                    for c in configurations
                ],
            ),
            (
                "Semantic correctness",
                [
                    percentage(
                        semantic_metrics[c]["semantic_accuracy"]
                    )
                    for c in configurations
                ],
            ),
        ],
        "Diagnostic and semantic accuracy",
        "Accuracy (%)",
        output,
        "02_diagnostic_semantic_accuracy.png",
    )

    # 3. Stability with identical parameters.

    stability = automatic["repetition_stability"]

    fields = [
        ("Exact response", "exact_response_match"),
        ("Original diagnosis", "original_diagnosis_match"),
        ("Final diagnosis", "final_diagnosis_match"),
    ]

    grouped_bars(
        ["T=0.7, seed=42", "T=0, seed=42"],
        [
            (
                label,
                [
                    percentage(
                        stability[c][field]["rate"]
                    )
                    for c in ("P02", "P04")
                ],
            )
            for label, field in fields
        ],
        "Stability across repeated generations",
        "Matching pairs (%)",
        output,
        "03_temperature_stability.png",
    )

    # 4. Stability after changing seed.

    comparisons = automatic["paired_comparisons"]

    grouped_bars(
        ["T=0.7", "T=0"],
        [
            (
                label,
                [
                    percentage(
                        comparisons[c][field]["rate"]
                    )
                    for c in (
                        "P02_vs_P05",
                        "P04_vs_P06",
                    )
                ],
            )
            for label, field in fields
        ],
        "Stability after changing seed from 42 to 123",
        "Matching pairs (%)",
        output,
        "04_seed_stability.png",
    )

    # 5. Evidence verification and relevance.

    controlled = automatic["controlled"]

    relevance = semantic["controlled"][
        "evidence_relevance"
    ]

    fig, ax = plt.subplots(figsize=(9, 4.5))

    values = [
        percentage(
            controlled["literal_verification_rate"]
        ),
        percentage(relevance["rate"]),
    ]

    bars = ax.barh(
        [
            "Literal verification (31/48 quotes)",
            "Semantic relevance (12/31 responses)",
        ],
        values,
    )

    for bar, value in zip(bars, values):
        ax.text(
            value + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}%",
            va="center",
        )

    ax.set_xlim(0, 110)
    ax.set_xlabel("Percentage")
    ax.set_title(
        "Evidence verification and relevance",
        fontweight="bold",
    )

    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        output,
        "05_evidence_quality.png",
    )

    # 6. Final diagnostic correctness heatmap.

    cases = sorted({
        row["case_id"] for row in rows
    })

    columns = [
        ("P01", 1),
        ("P02", 1),
        ("P02", 2),
        ("P03", 1),
        ("P04", 1),
        ("P04", 2),
        ("P05", 1),
        ("P06", 1),
    ]

    indexed = {
        (
            row["case_id"],
            row["configuration_id"],
            row["repetition"],
        ): row
        for row in rows
    }

    assert len(indexed) == 48

    matrix = np.zeros(
        (len(cases), len(columns)),
        dtype=int,
    )

    for i, case in enumerate(cases):
        for j, (config, repetition) in enumerate(columns):

            metrics = indexed[
                (case, config, repetition)
            ]["metrics"]

            if metrics["final_diagnosis"] is None:
                matrix[i, j] = -1
            else:
                matrix[i, j] = int(
                    metrics["final_diagnosis_match"]
                )

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap([
        "#bdbdbd",
        "#d96b6b",
        "#55a868",
    ])

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.imshow(
        matrix,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(
        range(len(columns)),
        [
            f"{config}-R{repetition}"
            for config, repetition in columns
        ],
        rotation=35,
        ha="right",
    )

    ax.set_yticks(range(len(cases)), cases)

    for i in range(len(cases)):
        for j in range(len(columns)):
            ax.text(
                j,
                i,
                {
                    -1: "N/A",
                    0: "0",
                    1: "1",
                }[matrix[i, j]],
                ha="center",
                va="center",
            )

    ax.set_title(
        "Final diagnosis correctness by case",
        fontweight="bold",
    )

    ax.legend(
        handles=[
            Patch(color="#bdbdbd", label="Unparseable"),
            Patch(color="#d96b6b", label="Incorrect"),
            Patch(color="#55a868", label="Correct"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        frameon=False,
    )

    save_figure(
        fig,
        output,
        "06_case_diagnostic_heatmap.png",
    )

    # 7. Mean generation time.

    times = [
        config_metrics[c]["timing"]["mean_seconds"]
        for c in configurations
    ]

    grouped_bars(
        configurations,
        [("Mean generation time", times)],
        "Mean generation time by configuration",
        "Seconds",
        output,
        "07_generation_time.png",
        maximum=max(times),
    )

    # 8. Impact of diagnosis validation.

    transitions = controlled["diagnosis_transitions"]

    labels = [
        "Correct to correct",
        "Correct to incorrect",
        "Incorrect to correct",
        "Incorrect to incorrect",
    ]

    values = [
        transitions["correct_to_correct"],
        transitions["correct_to_incorrect"],
        transitions["incorrect_to_correct"],
        transitions["incorrect_to_incorrect"],
    ]

    assert sum(values) == 42

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.barh(labels, values)

    for bar, value in zip(bars, values):
        ax.text(
            value + 0.3,
            bar.get_y() + bar.get_height() / 2,
            str(value),
            va="center",
        )

    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.2)
    ax.set_xlabel("Generations")

    ax.set_title(
        "Impact of evidence validation on diagnosis",
        fontweight="bold",
    )

    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        output,
        "08_validation_impact.png",
    )

    figures = sorted(output.glob("*.png"))

    assert len(figures) == 8

    manifest = {
        "run_id": automatic["run_id"],
        "automatic_summary_sha256": sha256(
            run / "summary.json"
        ),
        "semantic_summary_sha256": sha256(
            run / "semantic_summary.json"
        ),
        "dpi": 300,
        "figures": [
            {
                "filename": path.name,
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in figures
        ],
    }

    with (output / "manifest.json").open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")

    print()
    print("FIGURES GENERATED:", len(figures))
    print("FIGURE GENERATION COMPLETED")


if __name__ == "__main__":
    main()
