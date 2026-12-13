import argparse
import csv
import hashlib
import json

from collections import Counter
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calculate_metrics(rows):
    scored = [
        row for row in rows
        if row["semantic_correct"] in {"0", "1"}
    ]

    correct = sum(
        int(row["semantic_correct"])
        for row in scored
    )

    relevance = [
        row for row in rows
        if row["evidence_relevant"] in {"0", "1"}
    ]

    relevant = sum(
        int(row["evidence_relevant"])
        for row in relevance
    )

    unsupported = [
        row for row in rows
        if row["unsupported_claim"] in {"0", "1"}
    ]

    unsupported_count = sum(
        int(row["unsupported_claim"])
        for row in unsupported
    )

    return {
        "total_cases": len(rows),
        "scored_cases": len(scored),
        "excluded_cases": len(rows) - len(scored),
        "correct": correct,
        "incorrect": len(scored) - correct,
        "semantic_accuracy": (
            correct / len(scored)
            if scored else None
        ),
        "evidence_relevance": {
            "assessed_cases": len(relevance),
            "relevant_cases": relevant,
            "rate": (
                relevant / len(relevance)
                if relevance else None
            ),
        },
        "unsupported_claims": {
            "assessed_cases": len(unsupported),
            "affected_cases": unsupported_count,
            "rate": (
                unsupported_count / len(unsupported)
                if unsupported else None
            ),
        },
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
    results_path = run / "results.jsonl"
    metadata_path = run / "metadata.json"
    summary_path = run / "summary.json"

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    results = [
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
        rows = list(csv.DictReader(file))

    assert metadata["complete_battery"]
    assert len(rows) == len(results) == 30

    result_by_id = {
        row["id"]: row for row in results
    }

    assert len(result_by_id) == 30
    assert len({row["id"] for row in rows}) == 30

    assert (
        set(result_by_id)
        == {row["id"] for row in rows}
        == set(metadata["case_ids"])
    )

    assert summary["run_id"] == metadata["run_id"]

    assert (
        summary["dataset_sha256"]
        == metadata["dataset_sha256"]
    )

    for row in rows:
        original = result_by_id[row["id"]]

        for field in ("mode", "block", "expected"):
            assert row[field] == original[field], (
                row["id"], field
            )

        assert row["review_notes"].strip()

        for field in (
            "semantic_correct",
            "evidence_relevant",
            "unsupported_claim",
        ):
            assert row[field] in {"", "0", "1"}

        if row["expected"] == "exploratorio":
            assert row["semantic_correct"] == ""
        else:
            assert row["semantic_correct"] in {"0", "1"}

    global_metrics = calculate_metrics(rows)

    assert global_metrics["scored_cases"] == 27
    assert global_metrics["excluded_cases"] == 3

    modes = sorted({row["mode"] for row in rows})
    blocks = sorted({row["block"] for row in rows})

    report = {
        "run_id": metadata["run_id"],
        "source_commit": metadata["git"]["commit"],
        "dataset_sha256": metadata["dataset_sha256"],
        "results_sha256": sha256(results_path),
        "semantic_review_sha256": sha256(review_path),
        "semantic_review_completed": True,
        "annotation_method": (
            "LLM-assisted qualitative annotation"
        ),
        "independently_reviewed": False,
        "global": global_metrics,
        "by_mode": {
            mode: calculate_metrics([
                row for row in rows
                if row["mode"] == mode
            ])
            for mode in modes
        },
        "by_block": {
            block: calculate_metrics([
                row for row in rows
                if row["block"] == block
            ])
            for block in blocks
        },
        "error_categories": dict(Counter(
            row["error_category"]
            for row in rows
            if row["error_category"].strip()
            and row["semantic_correct"] == "0"
        )),
        "limitations": [
            "Semantic annotations are not independently reviewed.",
            "Exploratory cases are excluded from semantic accuracy.",
            "Some evaluation cases were previously observed.",
            "Evidence relevance is measured at case level.",
            "Literal verification does not establish semantic relevance.",
            "The corpus is small and not representative of all fiction.",
        ],
    }

    output = run / "semantic_summary.json"

    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite {output}"
        )

    output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print("SEMANTIC REVIEW INTEGRITY CHECK PASSED")

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ))

    print("SEMANTIC SUMMARY:", output)


if __name__ == "__main__":
    main()
