import argparse
import csv
import hashlib
import json

from collections import Counter
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "data/evaluation/prompting_cases.json"
)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def ratio(numerator, denominator):
    return (
        numerator / denominator
        if denominator else None
    )


def metrics_for(rows):
    valid = [
        row for row in rows
        if row["error"] is None
        and row["metrics"] is not None
    ]

    metrics = [
        row["metrics"] for row in valid
    ]

    total = len(rows)

    parseable = sum(
        item["json_parseable"]
        for item in metrics
    )

    schema_valid = sum(
        item["schema_valid"]
        for item in metrics
    )

    original_correct = sum(
        item["original_diagnosis_match"]
        for item in metrics
    )

    final_correct = sum(
        item["final_diagnosis_match"]
        for item in metrics
    )

    provided = sum(
        item["provided_evidence_count"] or 0
        for item in metrics
    )

    verified = sum(
        item["verified_evidence_count"] or 0
        for item in metrics
    )

    rejected = sum(
        item["rejected_evidence_count"] or 0
        for item in metrics
    )

    times = [
        row["seconds"] for row in rows
    ]

    transitions = Counter()

    for item in metrics:
        if item["final_diagnosis"] is None:
            transitions["unavailable"] += 1
            continue

        before = (
            "correct"
            if item["original_diagnosis_match"]
            else "incorrect"
        )

        after = (
            "correct"
            if item["final_diagnosis_match"]
            else "incorrect"
        )

        transitions[
            f"{before}_to_{after}"
        ] += 1

    return {
        "generations": total,
        "execution_errors": total - len(valid),
        "json_parseable": parseable,
        "json_parseable_rate": ratio(
            parseable, total
        ),
        "schema_valid": schema_valid,
        "schema_valid_rate": ratio(
            schema_valid, total
        ),
        "original_correct": original_correct,
        "original_accuracy": ratio(
            original_correct, total
        ),
        "final_correct": final_correct,
        "final_accuracy": ratio(
            final_correct, total
        ),
        "diagnosis_adjustments": sum(
            item["diagnosis_adjusted"] is True
            for item in metrics
        ),
        "diagnosis_transitions": dict(
            transitions
        ),
        "provided_evidence": provided,
        "verified_evidence": verified,
        "rejected_evidence": rejected,
        "literal_verification_rate": ratio(
            verified, provided
        ),
        "evidence_assessable_generations": sum(
            item["provided_evidence_count"]
            is not None
            for item in metrics
        ),
        "generations_with_verified_evidence": sum(
            (item["verified_evidence_count"] or 0)
            > 0
            for item in metrics
        ),
        "timing": {
            "total_seconds": sum(times),
            "mean_seconds": mean(times),
            "median_seconds": median(times),
            "min_seconds": min(times),
            "max_seconds": max(times),
        },
    }


def compare_pair(first, second):
    a = first["metrics"]
    b = second["metrics"]

    available = (
        first["error"] is None
        and second["error"] is None
        and a is not None
        and b is not None
    )

    return {
        "case_id": first["case_id"],
        "available": available,
        "exact_response_match": (
            first["raw_response"]
            == second["raw_response"]
            if available else None
        ),
        "original_diagnosis_match": (
            a["original_diagnosis"]
            == b["original_diagnosis"]
            if available
            and a["original_diagnosis"] is not None
            and b["original_diagnosis"] is not None
            else None
        ),
        "final_diagnosis_match": (
            a["final_diagnosis"]
            == b["final_diagnosis"]
            if available
            and a["final_diagnosis"] is not None
            and b["final_diagnosis"] is not None
            else None
        ),
        "metrics_match": (
            a == b if available else None
        ),
    }


def summarize_pairs(pairs):
    summary = {
        "pairs": len(pairs),
        "details": pairs,
    }

    for field in (
        "exact_response_match",
        "original_diagnosis_match",
        "final_diagnosis_match",
        "metrics_match",
    ):
        comparable = [
            pair[field] for pair in pairs
            if pair[field] is not None
        ]

        matches = sum(comparable)

        summary[field] = {
            "comparable": len(comparable),
            "matches": matches,
            "rate": ratio(
                matches, len(comparable)
            ),
        }

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "run_directory",
        type=Path,
    )

    args = parser.parse_args()
    run = args.run_directory

    metadata_path = run / "metadata.json"
    results_path = run / "results.jsonl"

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    dataset = json.loads(
        DATASET.read_text(encoding="utf-8")
    )

    rows = [
        json.loads(line)
        for line in results_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert metadata["complete_battery"]
    assert metadata["planned_generations"] == 48
    assert len(rows) == 48

    assert metadata["dataset_sha256"] == (
        sha256(DATASET)
    )

    assert metadata["git"]["working_tree"] == ""

    cases = {
        case["id"]: case
        for case in dataset["cases"]
    }

    configs = {
        config["id"]: config
        for config in dataset["configurations"]
    }

    indexed = {
        (
            row["case_id"],
            row["configuration_id"],
            row["repetition"],
        ): row
        for row in rows
    }

    expected_keys = {
        (case_id, config_id, repetition)
        for case_id in cases
        for config_id, config in configs.items()
        for repetition in range(
            1, config["repetitions"] + 1
        )
    }

    assert len(indexed) == 48
    assert set(indexed) == expected_keys

    for row in rows:
        case = cases[row["case_id"]]
        config = configs[row["configuration_id"]]

        assert row["configuration"] == config
        assert row["input"] == case["input"]
        assert row["expected"] == case["expected"]

        assert row["prompt"] == (
            case["controlled_prompt"]
        )

        kwargs = row["kwargs"]

        assert kwargs["options"] == {
            "temperature": config["temperature"],
            "seed": config["seed"],
            "num_predict": dataset["num_predict"],
        }

        if config["structured"]:
            assert kwargs["system"] == (
                case["controlled_system"]
            )

            assert kwargs["response_schema"] == (
                case["response_schema"]
            )
        else:
            assert kwargs["system"] == (
                metadata["basic_system"]
            )

            assert "response_schema" not in kwargs

    controlled = [
        row for row in rows
        if row["configuration"]["structured"]
    ]

    basic = [
        row for row in rows
        if not row["configuration"]["structured"]
    ]

    repetitions = {}

    for config_id in ("P02", "P04"):
        pairs = [
            compare_pair(
                indexed[(case_id, config_id, 1)],
                indexed[(case_id, config_id, 2)],
            )
            for case_id in cases
        ]

        repetitions[config_id] = (
            summarize_pairs(pairs)
        )

    comparisons = {}

    for first, second in (
        ("P01", "P02"),
        ("P02", "P03"),
        ("P03", "P04"),
        ("P02", "P05"),
        ("P04", "P06"),
    ):
        pairs = [
            compare_pair(
                indexed[(case_id, first, 1)],
                indexed[(case_id, second, 1)],
            )
            for case_id in cases
        ]

        comparisons[
            f"{first}_vs_{second}"
        ] = summarize_pairs(pairs)

    report = {
        "run_id": metadata["run_id"],
        "source_commit": metadata["git"]["commit"],
        "dataset_sha256": sha256(DATASET),
        "results_sha256": sha256(results_path),
        "global": metrics_for(rows),
        "basic": metrics_for(basic),
        "controlled": metrics_for(controlled),
        "by_configuration": {
            config_id: metrics_for([
                row for row in rows
                if row["configuration_id"]
                == config_id
            ])
            for config_id in configs
        },
        "first_repetition_by_configuration": {
            config_id: metrics_for([
                row for row in rows
                if row["configuration_id"]
                == config_id
                and row["repetition"] == 1
            ])
            for config_id in configs
        },
        "by_case_controlled": {
            case_id: metrics_for([
                row for row in controlled
                if row["case_id"] == case_id
            ])
            for case_id in cases
        },
        "repetition_stability": repetitions,
        "paired_comparisons": comparisons,
        "semantic_review_completed": False,
        "limitations": [
            "Diagnostic cases selected after previous evaluation.",
            "Repeated generations are not independent cases.",
            "Basic and controlled prompts differ in multiple techniques.",
            "Invalid responses count as operational failures.",
            "Literal evidence verification is not semantic validation.",
            "Final diagnosis uses an experimental consistency gate.",
            "Timing includes possible model loading and runtime effects.",
        ],
    }

    output = run / "summary.json"
    csv_output = run / "configuration_metrics.csv"
    review_output = run / "semantic_review.csv"

    for path in (
        output, csv_output, review_output
    ):
        if path.exists():
            raise FileExistsError(path)

    with output.open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")

    fields = [
        "configuration",
        "generations",
        "execution_errors",
        "json_parseable_rate",
        "schema_valid_rate",
        "original_accuracy",
        "final_accuracy",
        "diagnosis_adjustments",
        "provided_evidence",
        "verified_evidence",
        "rejected_evidence",
        "literal_verification_rate",
        "mean_seconds",
    ]

    with csv_output.open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=fields
        )

        writer.writeheader()

        for config_id, values in (
            report["by_configuration"].items()
        ):
            row = {
                field: values.get(field)
                for field in fields
            }

            row["configuration"] = config_id

            row["mean_seconds"] = (
                values["timing"]["mean_seconds"]
            )

            writer.writerow(row)

    review_fields = [
        "case_id",
        "configuration_id",
        "repetition",
        "input",
        "expected",
        "raw_response",
        "original_diagnosis",
        "final_diagnosis",
        "schema_valid",
        "semantic_correct",
        "evidence_relevant",
        "unsupported_claim",
        "error_category",
        "review_notes",
    ]

    with review_output.open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=review_fields,
        )

        writer.writeheader()

        for row in rows:
            metrics = row["metrics"] or {}

            writer.writerow({
                field: row.get(
                    field,
                    metrics.get(field, ""),
                )
                for field in review_fields
            })

    print("PROMPTING INTEGRITY CHECK PASSED")
    print("GENERATIONS:", len(rows))

    for config_id, values in (
        report["by_configuration"].items()
    ):
        print(
            config_id,
            "| JSON:", values["json_parseable_rate"],
            "| Original:", values["original_accuracy"],
            "| Final:", values["final_accuracy"],
            "| Mean seconds:",
            round(values["timing"]["mean_seconds"], 3),
        )

    print()
    print("CONTROLLED METRICS:")

    print(json.dumps(
        report["controlled"],
        indent=2,
    ))

    print()
    print("REPETITION STABILITY:")

    print(json.dumps(
        repetitions,
        indent=2,
    ))

    print()
    print("PAIRED COMPARISONS:")

    print(json.dumps(
        comparisons,
        indent=2,
    ))

    print()
    print("SUMMARY:", output)
    print("CONFIGURATION CSV:", csv_output)
    print("SEMANTIC REVIEW:", review_output)


if __name__ == "__main__":
    main()
