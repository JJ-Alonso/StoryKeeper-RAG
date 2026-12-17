import csv
import math
import uuid

from collections import Counter
from pathlib import Path

from qdrant_client import models

from storykeeper.config import (
    OLLAMA_BASE_URL,
    GENERATION_MODEL,
    EMBEDDING_MODEL,
    TOP_K,
    QDRANT_PATH,
)

from storykeeper.ollama_client import OllamaClient
from storykeeper.embeddings import EmbeddingService
from storykeeper.vector_store import QdrantStore
from storykeeper.feature_extractor import extract_features


BASE_DIR = Path(__file__).resolve().parent

ANNOTATIONS_PATH = BASE_DIR / "dataset_annotations.csv"
OUTPUT_PATH = BASE_DIR / "continuity_dataset.csv"

STORAGE_PATH = BASE_DIR / "artifacts" / "qdrant"
COLLECTION_NAME = "storykeeper_ml"


FEATURE_COLUMNS = [
    "entity_match",
    "attribute_match",
    "value_similarity",
    "temporal_conflict",
    "negation_conflict",
    "evidence_count",
    "retrieval_score",
]


METADATA_COLUMNS = [
    "sample_id",
    "canon",
    "scene",
    "label",
    "category",
    "source_group",
    "source_type",
    "source_work",
]


DIAGNOSTIC_COLUMNS = [
    "canon_retrieved",
    "canon_rank",
    "canon_score",
]


FIELDNAMES = (
    METADATA_COLUMNS
    + FEATURE_COLUMNS
    + DIAGNOSTIC_COLUMNS
)


def load_annotations():
    with ANNOTATIONS_PATH.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("No hay anotaciones.")

    identifiers = set()
    pairs = set()
    canon_groups = {}

    for row in rows:
        identifier = row["sample_id"]

        if not identifier.strip():
            raise ValueError("Identificador vacio.")

        if identifier in identifiers:
            raise ValueError(
                f"Identificador duplicado: {identifier}"
            )

        identifiers.add(identifier)

        for column in (
            "canon",
            "scene",
            "source_group",
            "source_work",
            "source_type",
            "category",
        ):
            if not row[column].strip():
                raise ValueError(
                    f"Campo vacio: {identifier}, {column}"
                )

        pair = (row["canon"], row["scene"])

        if pair in pairs:
            raise ValueError(
                f"Par canon-escena duplicado: {identifier}"
            )

        pairs.add(pair)

        canon = row["canon"]
        group = row["source_group"]

        if (
            canon in canon_groups
            and canon_groups[canon] != group
        ):
            raise ValueError(
                f"Canon compartido entre grupos: {canon}"
            )

        canon_groups[canon] = group

        status = row["annotation_status"]

        if status not in {"accepted", "pending"}:
            raise ValueError(
                f"Estado desconocido: {status}"
            )

        if status == "accepted":
            if row["label"] not in {"0", "1"}:
                raise ValueError(
                    f"Etiqueta invalida: {identifier}"
                )

        elif row["label"].strip():
            raise ValueError(
                f"Anotacion pendiente con etiqueta: {identifier}"
            )

    return rows


def get_embedding(service, text):
    vector = service.embed(text)

    if not vector:
        raise ValueError("Embedding vacio.")

    if not all(math.isfinite(value) for value in vector):
        raise ValueError("Embedding con valores no finitos.")

    if not any(value != 0 for value in vector):
        raise ValueError("Embedding con norma cero.")

    return vector


def get_canon_id(text):
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"storykeeper-ml:{text}",
        )
    )


def index_canon(store, service, annotations):
    unique_canon = sorted({
        row["canon"]
        for row in annotations
    })

    points = []
    vector_size = None

    for index, text in enumerate(unique_canon, start=1):
        vector = get_embedding(service, text)

        if vector_size is None:
            vector_size = len(vector)

        elif len(vector) != vector_size:
            raise ValueError(
                "Dimensiones de embeddings inconsistentes."
            )

        identifier = get_canon_id(text)

        points.append(
            models.PointStruct(
                id=identifier,
                vector=vector,
                payload={
                    "text": text,
                    "chapter": f"canon_{identifier}",
                    "chunk_index": 0,
                },
            )
        )

        print(
            f"  Canon {index}/{len(unique_canon)}"
        )

    # Rebuild only the isolated experimental collection.
    if store.client.collection_exists(
        store.collection_name
    ):
        store.client.delete_collection(
            store.collection_name
        )

    store.ensure_collection(
        vector_size=vector_size
    )

    store.upsert(points)

    return len(points), vector_size


def retrieve_scene(store, service, scene):
    vector = get_embedding(service, scene)

    results = store.search(
        query_vector=vector,
        limit=TOP_K,
    )

    retrieved = [
        {
            "text": result["payload"]["text"],
            "chapter": result["payload"]["chapter"],
            "chunk_index": result["payload"]["chunk_index"],
            "distance": 1.0 - result["score"],
        }
        for result in results
    ]

    return retrieved, results


def get_retrieval_diagnostics(canon, results):
    expected_id = get_canon_id(canon)

    for rank, result in enumerate(results, start=1):
        if str(result["id"]) == expected_id:
            return {
                "canon_retrieved": 1,
                "canon_rank": rank,
                "canon_score": float(result["score"]),
            }

    return {
        "canon_retrieved": 0,
        "canon_rank": None,
        "canon_score": None,
    }


def validate_features(features):
    for column in FEATURE_COLUMNS:
        if column not in features:
            raise ValueError(
                f"Caracteristica ausente: {column}"
            )

        value = features[column]

        if value is None:
            if column in {
                "evidence_count",
                "retrieval_score",
            }:
                raise ValueError(
                    f"Caracteristica obligatoria nula: {column}"
                )

            continue

        if not math.isfinite(value):
            raise ValueError(
                f"Valor no finito: {column}"
            )

        if column == "evidence_count":
            if not 0 <= value <= TOP_K:
                raise ValueError(
                    "Numero de evidencias fuera de rango."
                )

            if value != int(value):
                raise ValueError(
                    "Numero de evidencias no entero."
                )

        elif column in {
            "attribute_match",
            "temporal_conflict",
            "negation_conflict",
        }:
            if value not in {0, 1}:
                raise ValueError(
                    f"Caracteristica binaria invalida: {column}"
                )

        elif not 0.0 <= value <= 1.0:
            raise ValueError(
                f"Caracteristica fuera de rango: {column}"
            )


def save_dataset(rows):
    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    try:
        with temporary_path.open(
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

        temporary_path.replace(OUTPUT_PATH)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def print_summary(rows):
    hits = sum(
        row["canon_retrieved"]
        for row in rows
    )

    reciprocal_ranks = [
        1.0 / row["canon_rank"]
        if row["canon_rank"] is not None
        else 0.0
        for row in rows
    ]

    print("\n" + "=" * 60)
    print("RESUMEN DEL DATASET GENERADO")
    print("=" * 60)

    print("Ejemplos:", len(rows))

    print("\nDISTRIBUCION DE ETIQUETAS:")

    for label, count in sorted(
        Counter(row["label"] for row in rows).items()
    ):
        print(f"  Clase {label}: {count}")

    print("\nRECUPERACION:")

    print(
        f"  Canon recuperado: {hits}/{len(rows)}"
    )

    print(
        f"  Hit Rate@{TOP_K}: {hits / len(rows):.4f}"
    )

    print(
        f"  MRR@{TOP_K}: "
        f"{sum(reciprocal_ranks) / len(rows):.4f}"
    )

    print("\nVALORES NO COMPARABLES:")

    for column in FEATURE_COLUMNS:
        count = sum(
            row[column] is None
            for row in rows
        )

        print(f"  {column}: {count}")

    print("\nArchivo generado:", OUTPUT_PATH)


def get_work_collection_name(source_work):
    """Build a deterministic collection name for each work."""

    identifier = uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"storykeeper-ml-work:{source_work}",
    ).hex

    return f"{COLLECTION_NAME}_{identifier}"


def generate_work_dataset(
    source_work,
    annotations,
    service,
):
    """Generate features using only the canon of one work."""

    accepted = [
        row
        for row in annotations
        if row["annotation_status"] == "accepted"
    ]

    if not accepted:
        print(
            f"Skipping {source_work}: "
            "no accepted annotations."
        )
        return []

    collection_name = get_work_collection_name(
        source_work
    )

    print("\n" + "=" * 60)
    print("SOURCE WORK:", source_work)
    print("Collection:", collection_name)
    print("Annotations:", len(annotations))
    print("Accepted:", len(accepted))
    print("=" * 60)

    store = QdrantStore(
        storage_path=STORAGE_PATH,
        collection_name=collection_name,
    )

    generated_rows = []

    try:
        print("\nINDEXANDO CANON:")

        count, vector_size = index_canon(
            store,
            service,
            annotations,
        )

        print("Fragmentos indexados:", count)
        print("Dimension vectorial:", vector_size)

        allowed_canon = {
            row["canon"]
            for row in annotations
        }

        print("\nGENERANDO CARACTERISTICAS:")

        for index, annotation in enumerate(
            accepted,
            start=1,
        ):
            retrieved, results = retrieve_scene(
                store,
                service,
                annotation["scene"],
            )

            if any(
                fragment["text"] not in allowed_canon
                for fragment in retrieved
            ):
                raise RuntimeError(
                    "Cross-work retrieval detected."
                )

            features = extract_features(
                annotation["scene"],
                retrieved,
            )

            validate_features(features)

            diagnostics = get_retrieval_diagnostics(
                annotation["canon"],
                results,
            )

            row = {
                column: annotation[column]
                for column in METADATA_COLUMNS
            }

            row.update({
                column: features[column]
                for column in FEATURE_COLUMNS
            })

            row.update(diagnostics)

            generated_rows.append(row)

            print(
                f"  {index}/{len(accepted)} "
                f"{annotation['sample_id']} "
                f"| label={annotation['label']} "
                f"| canon_hit={diagnostics['canon_retrieved']} "
                f"| rank={diagnostics['canon_rank']}"
            )

    finally:
        store.close()

    print("\nWORK SUMMARY:")

    hits = sum(
        row["canon_retrieved"]
        for row in generated_rows
    )

    print("Samples:", len(generated_rows))
    print(
        f"Hit Rate@{TOP_K}: "
        f"{hits / len(generated_rows):.4f}"
    )

    return generated_rows


def main():
    if TOP_K < 1:
        raise ValueError("TOP_K must be positive.")

    experimental_path = STORAGE_PATH.resolve()
    production_path = QDRANT_PATH.resolve()

    if (
        experimental_path == production_path
        or experimental_path.is_relative_to(production_path)
        or production_path.is_relative_to(experimental_path)
    ):
        raise RuntimeError(
            "Experimental storage is not isolated."
        )

    annotations = load_annotations()

    accepted = [
        row
        for row in annotations
        if row["annotation_status"] == "accepted"
    ]

    if not accepted:
        raise ValueError(
            "No accepted annotations."
        )

    works = {}

    for annotation in annotations:
        source_work = annotation["source_work"]

        works.setdefault(
            source_work,
            [],
        ).append(annotation)

    print("Anotaciones totales:", len(annotations))
    print("Anotaciones aceptadas:", len(accepted))
    print("Universos narrativos:", len(works))
    print("Modelo de embeddings:", EMBEDDING_MODEL)
    print("TOP_K:", TOP_K)

    client = OllamaClient(
        base_url=OLLAMA_BASE_URL,
        generation_model=GENERATION_MODEL,
        embedding_model=EMBEDDING_MODEL,
    )

    service = EmbeddingService(client)

    generated_rows = []

    for source_work in sorted(works):
        work_rows = generate_work_dataset(
            source_work,
            works[source_work],
            service,
        )

        generated_rows.extend(work_rows)

    expected_ids = {
        row["sample_id"]
        for row in accepted
    }

    actual_ids = {
        row["sample_id"]
        for row in generated_rows
    }

    if (
        len(generated_rows) != len(accepted)
        or actual_ids != expected_ids
    ):
        raise RuntimeError(
            "Generated samples do not match annotations."
        )

    save_dataset(generated_rows)
    print_summary(generated_rows)


if __name__ == "__main__":
    main()
