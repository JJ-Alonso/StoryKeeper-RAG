import csv
import json
import hashlib
import shutil
import tempfile

from pathlib import Path
from collections import Counter

from storykeeper.config import (
    OLLAMA_BASE_URL,
    GENERATION_MODEL,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    QDRANT_PATH,
)

from storykeeper.chunking import split_text
from storykeeper.indexer import StoryIndexer
from storykeeper.ollama_client import OllamaClient
from storykeeper.feature_extractor import extract_features

from generate_dataset import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    DIAGNOSTIC_COLUMNS,
    validate_features,
)


BASE = Path(__file__).resolve().parent
LITERARY = BASE / "literary"

MANIFEST = LITERARY / "evaluation_manifest.json"

STORAGE = BASE / "artifacts" / "qdrant_literary"

REPORTS = (
    BASE / "artifacts" / "reports" / "literary"
)

OUTPUT = REPORTS / "literary_dataset.csv"
RETRIEVAL_OUTPUT = REPORTS / "literary_retrieval.jsonl"
SUMMARY_OUTPUT = REPORTS / "literary_generation_summary.json"

FIELDNAMES = (
    METADATA_COLUMNS
    + FEATURE_COLUMNS
    + DIAGNOSTIC_COLUMNS
    + ["chapter_id", "canon_quote"]
)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def normalize(text):
    return " ".join(text.split())


def verify_hash(path, expected):
    actual = sha256(path)

    if actual != expected:
        raise RuntimeError(
            f"SHA256 mismatch: {path}"
        )


def check_isolation():
    experimental = STORAGE.resolve()

    protected_paths = [
        QDRANT_PATH.resolve(),
        (BASE / "artifacts" / "qdrant").resolve(),
    ]

    for protected in protected_paths:
        if (
            experimental == protected
            or experimental.is_relative_to(protected)
            or protected.is_relative_to(experimental)
        ):
            raise RuntimeError(
                "Literary storage is not isolated."
            )

    if STORAGE.exists() and any(STORAGE.iterdir()):
        raise FileExistsError(
            f"Experimental storage is not empty: {STORAGE}"
        )

    for path in (
        OUTPUT,
        RETRIEVAL_OUTPUT,
        SUMMARY_OUTPUT,
    ):
        if path.exists():
            raise FileExistsError(path)


def load_manifest():
    manifest = json.loads(
        MANIFEST.read_text(encoding="utf-8")
    )

    expected = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "top_k": TOP_K,
        "work_count": 4,
        "fact_count": 40,
        "scene_count": 160,
        "chapter_count": 15,
        "chunk_count": 555,
        "compatible": 80,
        "contradictory": 80,
    }

    for key, value in expected.items():
        if manifest[key] != value:
            raise RuntimeError(
                f"Manifest mismatch: {key}"
            )

    return manifest


def verify_work(work):
    source_work = work["source_work"]

    annotation_path = (
        LITERARY / work["annotation_path"]
    )

    verify_hash(
        annotation_path,
        work["annotation_sha256"],
    )

    document = json.loads(
        annotation_path.read_text(encoding="utf-8")
    )

    assert document["source_work"] == source_work
    assert len(document["facts"]) == 10

    chapter_paths = {}
    expected_chunks = {}

    for chapter in work["chapters"]:
        path = LITERARY / chapter["path"]

        verify_hash(path, chapter["sha256"])

        text = path.read_text(encoding="utf-8")

        chunks = split_text(
            text,
            CHUNK_SIZE,
            CHUNK_OVERLAP,
        )

        assert len(chunks) == chapter["chunks"]

        chapter_id = chapter["chapter_id"]

        assert chapter_id.startswith(
            source_work + "/"
        )

        assert chapter_id not in chapter_paths

        chapter_paths[chapter_id] = path

        for index, chunk in enumerate(chunks):
            key = (path.name, index)

            assert key not in expected_chunks

            expected_chunks[key] = chunk

    assert len(expected_chunks) == work["chunk_count"]

    labels = Counter()
    fact_ids = set()

    for fact in document["facts"]:
        assert fact["fact_id"] not in fact_ids
        fact_ids.add(fact["fact_id"])

        chapter_path = chapter_paths[
            fact["chapter_id"]
        ]

        quote = normalize(fact["canon_quote"])

        assert any(
            quote in text
            for (name, index), text
            in expected_chunks.items()
            if name == chapter_path.name
        ), fact["fact_id"]

        fact_labels = Counter(
            scene["label"]
            for scene in fact["scenes"]
        )

        assert fact_labels == {0: 2, 1: 2}

        labels.update(fact_labels)

    assert labels == {0: 20, 1: 20}

    return document, chapter_paths, expected_chunks


def retrieval_diagnostics(
    retrieved,
    chapter_name,
    quote,
):
    quote = normalize(quote)

    for rank, fragment in enumerate(
        retrieved,
        start=1,
    ):
        if (
            fragment["chapter"] == chapter_name
            and quote in normalize(fragment["text"])
        ):
            return {
                "canon_retrieved": 1,
                "canon_rank": rank,
                "canon_score": (
                    1.0 - fragment["distance"]
                ),
            }

    return {
        "canon_retrieved": 0,
        "canon_rank": None,
        "canon_score": None,
    }


def summarize(rows):
    hits = sum(
        row["canon_retrieved"]
        for row in rows
    )

    first_hits = sum(
        row["canon_rank"] == 1
        for row in rows
    )

    reciprocal_ranks = [
        1.0 / row["canon_rank"]
        if row["canon_rank"] is not None
        else 0.0
        for row in rows
    ]

    return {
        "samples": len(rows),
        "hits": hits,
        "misses": len(rows) - hits,
        "hit_at_1": first_hits / len(rows),
        "hit_at_k": hits / len(rows),
        "mrr_at_k": (
            sum(reciprocal_ranks) / len(rows)
        ),
        "missing_features": {
            column: sum(
                row[column] is None
                for row in rows
            )
            for column in FEATURE_COLUMNS
        },
    }


def generate_work(
    work,
    verified,
    client,
):
    source_work = work["source_work"]

    document, chapter_paths, expected_chunks = verified

    print("\n" + "=" * 60, flush=True)
    print("SOURCE WORK:", source_work, flush=True)
    print("Chapters:", len(chapter_paths), flush=True)
    print("Chunks:", len(expected_chunks), flush=True)
    print("=" * 60, flush=True)

    rows = []
    retrieval_records = []

    with tempfile.TemporaryDirectory(
        prefix="storykeeper_literary_"
    ) as directory:

        staging = Path(directory)

        for path in chapter_paths.values():
            shutil.copyfile(
                path,
                staging / path.name,
            )

        indexer = StoryIndexer(
            qdrant_path=STORAGE / source_work,
            client=client,
        )

        try:
            print(
                "Indexing original literary chapters...",
                flush=True,
            )

            indexed = indexer.index(staging)

            assert indexed == len(expected_chunks)

            print(
                "Indexed chunks:", indexed,
                flush=True,
            )

            print(
                "Generating scene features...",
                flush=True,
            )

            for fact in document["facts"]:
                chapter_name = chapter_paths[
                    fact["chapter_id"]
                ].name

                group = (
                    f"{source_work}_{fact['fact_id']}"
                )

                for index, annotation in enumerate(
                    fact["scenes"],
                    start=1,
                ):
                    sample_id = f"{group}_{index:02d}"

                    scene = annotation["scene"]

                    retrieved = indexer.search(
                        scene,
                        top_k=TOP_K,
                    )

                    assert len(retrieved) == TOP_K

                    for fragment in retrieved:
                        key = (
                            fragment["chapter"],
                            fragment["chunk_index"],
                        )

                        if (
                            key not in expected_chunks
                            or fragment["text"]
                            != expected_chunks[key]
                        ):
                            raise RuntimeError(
                                "Unexpected retrieved fragment."
                            )

                    features = extract_features(
                        scene,
                        retrieved,
                    )

                    validate_features(features)

                    diagnostics = retrieval_diagnostics(
                        retrieved,
                        chapter_name,
                        fact["canon_quote"],
                    )

                    row = {
                        "sample_id": sample_id,
                        "canon": fact["canon_fact"],
                        "scene": scene,
                        "label": annotation["label"],
                        "category": fact["category"],
                        "source_group": group,
                        "source_type": "literary",
                        "source_work": source_work,
                        "chapter_id": fact["chapter_id"],
                        "canon_quote": fact["canon_quote"],
                    }

                    row.update({
                        column: features[column]
                        for column in FEATURE_COLUMNS
                    })

                    row.update(diagnostics)

                    rows.append(row)

                    retrieval_records.append({
                        "sample_id": sample_id,
                        "source_work": source_work,
                        "scene": scene,
                        "retrieved": retrieved,
                        "diagnostics": diagnostics,
                    })

                    print(
                        f"  {len(rows)}/40 "
                        f"{sample_id} "
                        f"| label={row['label']} "
                        f"| hit={row['canon_retrieved']} "
                        f"| rank={row['canon_rank']}",
                        flush=True,
                    )

        finally:
            indexer.close()

    assert len(rows) == 40

    summary = summarize(rows)

    print("\nWORK SUMMARY:", source_work)
    print("Samples:", summary["samples"])
    print("Hits:", summary["hits"])
    print(f"Hit@1: {summary['hit_at_1']:.4f}")
    print(f"Hit@{TOP_K}: {summary['hit_at_k']:.4f}")
    print(f"MRR@{TOP_K}: {summary['mrr_at_k']:.4f}")

    return rows, retrieval_records


def save_outputs(rows, records, summary):
    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset_tmp = OUTPUT.with_suffix(".tmp")

    with dataset_tmp.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
        )

        writer.writeheader()
        writer.writerows(rows)

    dataset_tmp.replace(OUTPUT)

    retrieval_tmp = RETRIEVAL_OUTPUT.with_suffix(".tmp")

    with retrieval_tmp.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )

    retrieval_tmp.replace(RETRIEVAL_OUTPUT)

    summary["dataset_sha256"] = sha256(OUTPUT)

    summary["retrieval_sha256"] = sha256(
        RETRIEVAL_OUTPUT
    )

    summary_tmp = SUMMARY_OUTPUT.with_suffix(".tmp")

    summary_tmp.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    summary_tmp.replace(SUMMARY_OUTPUT)


def main():
    check_isolation()

    manifest = load_manifest()

    expected_works = {
        "don_quijote",
        "la_regenta",
        "lazarillo_de_tormes",
        "los_pazos_de_ulloa",
    }

    assert len(manifest["works"]) == 4

    assert {
        work["source_work"]
        for work in manifest["works"]
    } == expected_works

    verified_works = {}

    print("VERIFYING FROZEN MANIFEST...")

    for work in manifest["works"]:
        source_work = work["source_work"]

        verified_works[source_work] = verify_work(
            work
        )

        print("VERIFIED:", source_work)

    print("ALL MANIFEST CHECKS PASSED")

    client = OllamaClient(
        base_url=OLLAMA_BASE_URL,
        generation_model=GENERATION_MODEL,
        embedding_model=EMBEDDING_MODEL,
    )

    rows = []
    records = []
    work_summaries = {}

    for work in manifest["works"]:
        source_work = work["source_work"]

        work_rows, work_records = generate_work(
            work,
            verified_works[source_work],
            client,
        )

        rows.extend(work_rows)
        records.extend(work_records)

        work_summaries[source_work] = summarize(
            work_rows
        )

    assert len(rows) == 160
    assert len(records) == 160

    assert len({
        row["sample_id"]
        for row in rows
    }) == 160

    assert Counter(
        row["label"]
        for row in rows
    ) == {0: 80, 1: 80}

    summary = {
        "experiment_version": "1.0",
        "source_type": "literary",
        "manifest_sha256": sha256(MANIFEST),
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "top_k": TOP_K,
        "indexed_chunks": manifest["chunk_count"],
        "feature_columns": FEATURE_COLUMNS,
        "overall": summarize(rows),
        "by_work": work_summaries,
        "classifier_evaluated": False,
        "model_retrained": False,
    }

    save_outputs(
        rows,
        records,
        summary,
    )

    overall = summary["overall"]

    print("\n" + "=" * 60)
    print("FINAL LITERARY DATASET SUMMARY")
    print("=" * 60)

    print("Samples:", overall["samples"])
    print("Indexed chunks:", manifest["chunk_count"])
    print("Hits:", overall["hits"])
    print("Misses:", overall["misses"])

    print(f"Hit@1: {overall['hit_at_1']:.4f}")
    print(f"Hit@{TOP_K}: {overall['hit_at_k']:.4f}")
    print(f"MRR@{TOP_K}: {overall['mrr_at_k']:.4f}")

    print("\nMISSING FEATURES:")

    for column, count in overall[
        "missing_features"
    ].items():
        print(f"  {column}: {count}/160")

    print("\nOUTPUT FILES:")
    print(OUTPUT)
    print(RETRIEVAL_OUTPUT)
    print(SUMMARY_OUTPUT)

    print("\nLITERARY DATASET GENERATION COMPLETED")


if __name__ == "__main__":
    main()
