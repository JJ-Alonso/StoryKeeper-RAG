import csv
import json

from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

CORPORA_DIR = BASE_DIR / "corpora"
ANNOTATIONS_PATH = BASE_DIR / "dataset_annotations.csv"


def main():
    with ANNOTATIONS_PATH.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames

        seed_rows = [
            row
            for row in reader
            if row["source_work"] == "storykeeper_seed"
        ]

    if len(seed_rows) != 30:
        raise ValueError(
            "The original 30 seed annotations are required."
        )

    rows = list(seed_rows)

    seen_works = {"storykeeper_seed"}

    for path in sorted(CORPORA_DIR.glob("*.json")):
        corpus = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        work = corpus["source_work"]

        if work in seen_works:
            raise ValueError(
                f"Duplicate source work: {work}"
            )

        seen_works.add(work)

        seen_facts = set()

        work_count = 0

        for fact in corpus["facts"]:
            fact_id = fact["id"]

            if fact_id in seen_facts:
                raise ValueError(
                    f"Duplicate fact: {work}/{fact_id}"
                )

            seen_facts.add(fact_id)

            canon = fact["canon"].strip()

            if not canon:
                raise ValueError("Empty canon.")

            for index, example in enumerate(
                fact["scenes"],
                start=1,
            ):
                scene, label = example

                scene = scene.strip()

                if not scene:
                    raise ValueError("Empty scene.")

                if type(label) is not int or label not in {0, 1}:
                    raise ValueError(
                        f"Invalid label: {label}"
                    )

                rows.append({
                    "sample_id": (
                        f"{work}_{fact_id}_{index:02d}"
                    ),
                    "canon": canon,
                    "scene": scene,
                    "label": label,
                    "category": fact["category"],
                    "source_group": f"{work}_{fact_id}",
                    "source_type": corpus["source_type"],
                    "source_work": work,
                    "annotation_status": "accepted",
                    "notes": (
                        "Author-assigned synthetic label; "
                        "not independently reviewed."
                    ),
                })

                work_count += 1

        print(
            f"{work}: "
            f"{len(seen_facts)} facts, "
            f"{work_count} samples"
        )

    ids = [
        row["sample_id"]
        for row in rows
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample identifiers.")

    pairs = [
        (row["canon"], row["scene"])
        for row in rows
    ]

    if len(pairs) != len(set(pairs)):
        raise ValueError("Duplicate canon-scene pairs.")

    canon_groups = {}

    for row in rows:
        canon = row["canon"]
        group = row["source_group"]

        if (
            canon in canon_groups
            and canon_groups[canon] != group
        ):
            raise ValueError(
                f"Canon shared across groups: {canon}"
            )

        canon_groups[canon] = group

    temporary = ANNOTATIONS_PATH.with_suffix(".tmp")

    try:
        with temporary.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(rows)

        temporary.replace(ANNOTATIONS_PATH)

    finally:
        if temporary.exists():
            temporary.unlink()

    accepted = [
        row
        for row in rows
        if row["annotation_status"] == "accepted"
    ]

    print("\nANNOTATION SUMMARY:")
    print("Total:", len(rows))
    print("Accepted:", len(accepted))
    print("Pending:", len(rows) - len(accepted))
    print("Works:", len(seen_works))

    print("\nLABEL DISTRIBUTION:")

    for label, count in sorted(
        Counter(
            str(row["label"])
            for row in accepted
        ).items()
    ):
        print(f"Class {label}: {count}")

    print("\nAnnotations compiled successfully.")


if __name__ == "__main__":
    main()
