import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/evaluation/agent_cases.json"

LABELS = [
    "coherente",
    "posible_incoherencia",
    "evidencia_insuficiente",
]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        file.write("\n")


def summarize_retrieval(rows):
    eligible = [
        row["retrieval_metrics"]
        for row in rows
        if row["retrieval_metrics"] is not None
    ]

    metrics = {
        "eligible_cases": len(eligible),
        "excluded_cases": len(rows) - len(eligible),
    }

    for key in (
        "hit_at_1",
        "hit_at_2",
        "hit_at_4",
        "reciprocal_rank",
    ):
        metrics[key] = (
            mean(item[key] for item in eligible)
            if eligible else None
        )

    return metrics


def summarize_diagnoses(rows):
    eligible = [
        row for row in rows
        if row["mode"] == "revisar"
        and row["expected"] in LABELS
    ]

    correct = sum(
        row.get("diagnosis_match") is True
        for row in eligible
    )

    predictions = LABELS + ["no_disponible"]

    confusion = {
        expected: {
            predicted: 0
            for predicted in predictions
        }
        for expected in LABELS
    }

    for row in eligible:
        predicted = row.get("diagnosis")

        if (
            predicted not in LABELS
            or row.get("narrative_unavailable")
            or row.get("error")
        ):
            predicted = "no_disponible"

        confusion[row["expected"]][predicted] += 1

    return {
        "eligible_cases": len(eligible),
        "correct": correct,
        "incorrect": len(eligible) - correct,
        "accuracy": ratio(correct, len(eligible)),
        "confusion_matrix": confusion,
    }


def summarize_structure(rows):
    reviews = [
        row for row in rows
        if row["mode"] == "revisar"
    ]

    parseable = sum(
        row.get("json_parseable") is True
        for row in reviews
    )

    verified = sum(
        row.get("verified_evidence_count", 0)
        for row in reviews
    )

    rejected = sum(
        row.get("unverified_evidence_count", 0)
        for row in reviews
    )

    return {
        "review_cases": len(reviews),
        "parseable_json": parseable,
        "json_parseable_rate": ratio(
            parseable,
            len(reviews),
        ),
        "narrative_unavailable": sum(
            bool(row.get("narrative_unavailable"))
            for row in reviews
        ),
        "verified_evidence": verified,
        "rejected_evidence": rejected,
        "literal_verification_rate": ratio(
            verified,
            verified + rejected,
        ),
        "rules_status_counts": dict(Counter(
            row.get("rules_status") or "no_disponible"
            for row in reviews
        )),
        "ml_status_counts": dict(Counter(
            row.get("ml_status") or "no_disponible"
            for row in reviews
        )),
    }


def summarize_execution(rows):
    times = [row["seconds"] for row in rows]

    return {
        "cases": len(rows),
        "errors": sum(
            row.get("error") is not None
            for row in rows
        ),
        "total_seconds": sum(times),
        "mean_seconds": mean(times) if times else None,
        "median_seconds": median(times) if times else None,
        "min_seconds": min(times) if times else None,
        "max_seconds": max(times) if times else None,
        "search_count": sum(
            len(row["searches"]) for row in rows
        ),
        "generation_count": sum(
            len(row["generations"]) for row in rows
        ),
    }


def validate_run(metadata, rows):
    dataset = json.loads(
        DATASET.read_text(encoding="utf-8")
    )

    expected_hash = hashlib.sha256(
        DATASET.read_bytes()
    ).hexdigest()

    assert metadata["dataset_sha256"] == expected_hash
    assert metadata["complete_battery"] is True

    cases = dataset["cases"]

    assert len(rows) == len(cases) == 30
    assert len({row["id"] for row in rows}) == 30

    assert metadata["case_ids"] == [
        case["id"] for case in cases
    ]

    for row, case in zip(rows, cases, strict=True):
        for field in (
            "id",
            "block",
            "mode",
            "input",
            "expected",
            "semantic_criterion",
            "expected_references",
        ):
            assert row[field] == case[field], (
                row["id"],
                field,
            )

    print("RUN INTEGRITY CHECK PASSED")


def create_review_template(path, rows):
    fields = [
        "id",
        "block",
        "mode",
        "input",
        "expected",
        "semantic_criterion",
        "response",
        "diagnosis",
        "diagnosis_match",
        "semantic_correct",
        "evidence_relevant",
        "unsupported_claim",
        "error_category",
        "review_notes",
    ]

    with path.open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for row in rows:
            record = {
                field: row.get(field, "")
                for field in fields
            }

            writer.writerow(record)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "run_dir",
        type=Path,
    )

    args = parser.parse_args()
    run_dir = args.run_dir.resolve()

    metadata = json.loads(
        (run_dir / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    rows = [
        json.loads(line)
        for line in (run_dir / "results.jsonl")
        .read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    validate_run(metadata, rows)

    summary_path = run_dir / "summary.json"
    review_path = run_dir / "semantic_review.csv"

    for path in (summary_path, review_path):
        if path.exists():
            raise FileExistsError(path)

    summary = {
        "run_id": metadata["run_id"],
        "source_commit": metadata["git"]["commit"],
        "dataset_sha256": metadata["dataset_sha256"],
        "execution": summarize_execution(rows),
        "retrieval": summarize_retrieval(rows),
        "diagnosis": summarize_diagnoses(rows),
        "structure": summarize_structure(rows),
        "blocks": {},
        "semantic_review_completed": False,
        "limitations": [
            "Literal evidence verification is not semantic validation.",
            "Retrieval metrics exclude cases without expected references.",
            "Hit@4 is not discriminative with only three indexed chunks.",
            "Exploratory cases are excluded from diagnosis accuracy.",
            "Diagnosis accuracy does not measure full semantic correctness.",
        ],
    }

    for block in dict.fromkeys(
        row["block"] for row in rows
    ):
        selected = [
            row for row in rows
            if row["block"] == block
        ]

        summary["blocks"][block] = {
            "execution": summarize_execution(selected),
            "retrieval": summarize_retrieval(selected),
            "diagnosis": summarize_diagnoses(selected),
            "structure": summarize_structure(selected),
        }

    write_json(summary_path, summary)
    create_review_template(review_path, rows)

    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=2,
    ))

    print()
    print("SUMMARY:", summary_path)
    print("REVIEW TEMPLATE:", review_path)


if __name__ == "__main__":
    main()
