import argparse
import csv
import hashlib
import json

from collections import Counter
from pathlib import Path


ANNOTATION_FIELDS = {
    "semantic_correct",
    "evidence_relevant",
    "unsupported_claim",
    "error_category",
    "review_notes",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def row_key(row):
    return (
        row["case_id"],
        row["configuration_id"],
        int(row["repetition"]),
    )


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def calculate_metrics(rows):
    total = len(rows)

    correct = sum(
        row["semantic_correct"] == "1"
        for row in rows
    )

    relevant_assessable = [
        row for row in rows
        if row["evidence_relevant"] != ""
    ]

    relevant = sum(
        row["evidence_relevant"] == "1"
        for row in relevant_assessable
    )

    unsupported = sum(
        row["unsupported_claim"] == "1"
        for row in rows
    )

    incorrect = [
        row for row in rows
        if row["semantic_correct"] == "0"
    ]

    correct_with_secondary_errors = [
        row for row in rows
        if row["semantic_correct"] == "1"
        and row["error_category"]
    ]

    return {
        "generations": total,
        "semantic_correct": correct,
        "semantic_incorrect": total - correct,
        "semantic_accuracy": rate(correct, total),
        "evidence_relevance": {
            "assessable": len(relevant_assessable),
            "relevant": relevant,
            "rate": rate(
                relevant,
                len(relevant_assessable),
            ),
        },
        "unsupported_claims": {
            "generations": unsupported,
            "rate": rate(unsupported, total),
        },
        "primary_error_categories": dict(Counter(
            row["error_category"]
            for row in incorrect
            if row["error_category"]
        )),
        "secondary_error_categories": dict(Counter(
            row["error_category"]
            for row in correct_with_secondary_errors
        )),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "run_directory",
        type=Path,
    )

    args = parser.parse_args()
    run = args.run_directory

    review_path = run / "semantic_review.csv"
    backup_path = run / "semantic_review_unannotated.csv"
    results_path = run / "results.jsonl"
    metadata_path = run / "metadata.json"
    summary_path = run / "summary.json"
    output_path = run / "semantic_summary.json"

    assert not output_path.exists()

    rows = read_csv(review_path)
    original = read_csv(backup_path)

    results = [
        json.loads(line)
        for line in results_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    assert metadata["complete_battery"] is True
    assert metadata["planned_generations"] == 48

    assert len(rows) == len(original) == len(results) == 48

    original_map = {
        row_key(row): row
        for row in original
    }

    result_map = {
        row_key(row): row
        for row in results
    }

    review_keys = [row_key(row) for row in rows]

    assert len(set(review_keys)) == 48
    assert len(original_map) == 48
    assert len(result_map) == 48

    assert set(review_keys) == set(original_map)
    assert set(review_keys) == set(result_map)

    for row in rows:
        key = row_key(row)

        before = original_map[key]
        result = result_map[key]
        metrics = result["metrics"]

        assert set(row) == set(before)

        for column in row:
            if column not in ANNOTATION_FIELDS:
                assert row[column] == before[column]

        assert result["error"] is None
        assert row["input"] == result["input"]
        assert row["expected"] == result["expected"]
        assert row["raw_response"] == result["raw_response"]

        assert row["original_diagnosis"] == (
            metrics["original_diagnosis"] or ""
        )

        assert row["final_diagnosis"] == (
            metrics["final_diagnosis"] or ""
        )

        assert row["schema_valid"] == str(
            metrics["schema_valid"]
        )

        assert row["semantic_correct"] in {"0", "1"}
        assert row["evidence_relevant"] in {"", "0", "1"}
        assert row["unsupported_claim"] in {"0", "1"}
        assert row["review_notes"].strip()

        if row["semantic_correct"] == "0":
            assert row["error_category"].strip()

        if row["semantic_correct"] == "1":
            assert metrics["final_diagnosis_match"] is True

        if row["evidence_relevant"] == "1":
            assert metrics["verified_evidence_count"] > 0

        if row["evidence_relevant"] == "0":
            assert metrics["verified_evidence_count"] > 0

        if row["evidence_relevant"] == "":
            assert metrics["verified_evidence_count"] in {
                None, 0
            }

    controlled = [
        row for row in rows
        if row["configuration_id"] != "P01"
    ]

    baseline = [
        row for row in rows
        if row["configuration_id"] == "P01"
    ]

    assert len(controlled) == 42
    assert len(baseline) == 6

    configurations = sorted({
        row["configuration_id"]
        for row in rows
    })

    cases = sorted({
        row["case_id"]
        for row in rows
    })

    summary = {
        "run_id": metadata["run_id"],
        "source_commit": metadata["git"]["commit"],
        "semantic_review_completed": True,
        "annotation_method": (
            "LLM-assisted qualitative annotation"
        ),
        "independently_reviewed": False,
        "independent_test": False,
        "fixed_retrieval": True,
        "unique_cases": len(cases),
        "hashes": {
            "results_sha256": sha256(results_path),
            "metadata_sha256": sha256(metadata_path),
            "automatic_summary_sha256": sha256(summary_path),
            "semantic_review_sha256": sha256(review_path),
            "unannotated_review_sha256": sha256(backup_path),
        },
        "global": calculate_metrics(rows),
        "baseline": calculate_metrics(baseline),
        "controlled": calculate_metrics(controlled),
        "by_configuration": {
            configuration: calculate_metrics([
                row for row in rows
                if row["configuration_id"] == configuration
            ])
            for configuration in configurations
        },
        "by_case": {
            case: calculate_metrics([
                row for row in rows
                if row["case_id"] == case
            ])
            for case in cases
        },
        "limitations": [
            "The 48 generations represent six unique cases.",
            "Cases were selected after a previous evaluation.",
            "Semantic annotations are LLM-assisted.",
            "No independent human review was performed.",
            "Literal evidence verification is not semantic validation.",
            "Minor secondary errors may coexist with a correct conclusion.",
            "The basic configuration is scored operationally without Markdown repair.",
            "Prompting techniques are evaluated jointly, not independently.",
            "Repeated generations are not independent test cases.",
        ],
    }

    assert summary["global"]["semantic_correct"] == 12
    assert summary["controlled"]["semantic_correct"] == 12

    assert sum(
        summary["global"]["primary_error_categories"].values()
    ) == 36

    assert sum(
        summary["global"]["secondary_error_categories"].values()
    ) == 3

    with output_path.open("x", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.write("\n")

    print("SEMANTIC SUMMARY INTEGRITY CHECK PASSED")

    for group in ("global", "baseline", "controlled"):
        print()
        print(group.upper())

        print(json.dumps(
            summary[group],
            indent=2,
            ensure_ascii=False,
        ))

    print()
    print("BY CONFIGURATION:")

    for configuration, metrics in (
        summary["by_configuration"].items()
    ):
        print(
            configuration,
            "| Accuracy:", metrics["semantic_accuracy"],
            "| Relevance:", metrics["evidence_relevance"]["rate"],
            "| Unsupported:", metrics["unsupported_claims"]["rate"],
        )

    print()
    print("OUTPUT:", output_path)
    print("SHA256:", sha256(output_path))


if __name__ == "__main__":
    main()
