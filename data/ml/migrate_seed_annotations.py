import csv
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

SOURCE_PATH = BASE_DIR / "dataset_seed.csv"
OUTPUT_PATH = BASE_DIR / "dataset_annotations.csv"


FIELDNAMES = [
    "sample_id",
    "canon",
    "scene",
    "label",
    "category",
    "source_group",
    "source_type",
    "source_work",
    "annotation_status",
    "notes",
]


GROUP_MAPPING = {
    "mochila_color": "seed_mochila_elena",
    "llave_material": "seed_llave_martin",
    "posesion_llave": "seed_llave_martin",
    "cuaderno_color": "seed_cuaderno_elena",
    "posesion_cuaderno": "seed_cuaderno_elena",
    "relacion_personajes": "seed_relacion_elena_martin",
    "llegada_sola": "seed_llegada_elena",
    "cronologia_llegada": "seed_llegada_elena",
    "informacion_parcial": "seed_llegada_elena",
    "cronologia_tormenta": "seed_tormenta",
    "negacion_brujula": "seed_brujula_elena",
    "estado_martin": "seed_estado_martin",
}


PENDING_REVIEWS = {
    7: (
        "No se establece explicitamente que Martin "
        "sea el amigo de Elena."
    ),
    12: (
        "La amistad y el parentesco no son "
        "relaciones necesariamente excluyentes."
    ),
    16: (
        "La llave podria haber sido prestada "
        "o transferida a otro personaje."
    ),
    18: (
        "El cuaderno podria haber cambiado "
        "de propietario."
    ),
    21: (
        "La tarde y el anochecer pueden "
        "representar intervalos parcialmente compatibles."
    ),
}


CATEGORY_NOTES = {
    "mochila_color": (
        "Se presupone la misma mochila y "
        "el mismo contexto narrativo."
    ),
    "llave_material": (
        "Se presupone que las referencias "
        "corresponden a la misma llave."
    ),
    "cuaderno_color": (
        "Se presupone que se trata del mismo cuaderno."
    ),
    "posesion_llave": (
        "Comparacion de posesion dentro "
        "del mismo contexto narrativo."
    ),
    "posesion_cuaderno": (
        "Comparacion de propiedad dentro "
        "del mismo contexto narrativo."
    ),
    "relacion_personajes": (
        "No se presupone que diferentes "
        "relaciones sean excluyentes."
    ),
    "llegada_sola": (
        "Se presupone que ambas referencias "
        "describen la misma llegada."
    ),
    "cronologia_llegada": (
        "Se presupone el mismo acontecimiento "
        "y la misma semana narrativa."
    ),
    "cronologia_tormenta": (
        "Se presupone que ambas referencias "
        "describen la misma tormenta."
    ),
    "negacion_brujula": (
        "Se compara la presencia del objeto "
        "en el mismo momento narrativo."
    ),
    "estado_martin": (
        "Se presupone la misma llegada "
        "y ausencia de resurreccion."
    ),
    "informacion_parcial": (
        "La escena aporta informacion menos "
        "especifica sin contradecir el canon."
    ),
}


def main():
    if OUTPUT_PATH.exists():
        raise SystemExit(
            "El archivo de anotaciones ya existe. "
            "No se sobrescribira."
        )

    with SOURCE_PATH.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        source_rows = list(csv.DictReader(file))

    if len(source_rows) != 30:
        raise SystemExit(
            "El dataset original no contiene "
            "los 30 ejemplos esperados."
        )

    annotations = []

    for index, row in enumerate(source_rows, start=1):
        category = row["source_group"]

        if category not in GROUP_MAPPING:
            raise ValueError(
                f"Categoria desconocida: {category}"
            )

        pending = index in PENDING_REVIEWS

        annotation = {
            "sample_id": f"seed_{index:04d}",
            "canon": row["canon"],
            "scene": row["scene"],
            "label": "" if pending else row["label"],
            "category": category,
            "source_group": GROUP_MAPPING[category],
            "source_type": "synthetic",
            "source_work": "storykeeper_seed",
            "annotation_status": (
                "pending" if pending else "accepted"
            ),
            "notes": (
                PENDING_REVIEWS[index]
                if pending
                else CATEGORY_NOTES[category]
            ),
        }

        annotations.append(annotation)

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
        )

        writer.writeheader()
        writer.writerows(annotations)

    print("Archivo generado:", OUTPUT_PATH.name)
    print("Ejemplos totales:", len(annotations))

    print("\nESTADOS DE ANOTACION:")

    for status, count in Counter(
        row["annotation_status"]
        for row in annotations
    ).items():
        print(f"  {status}: {count}")

    print("\nETIQUETAS ACEPTADAS:")

    for label, count in sorted(
        Counter(
            row["label"]
            for row in annotations
            if row["annotation_status"] == "accepted"
        ).items()
    ):
        print(f"  Clase {label}: {count}")

    print(
        "\nGrupos de procedencia:",
        len({
            row["source_group"]
            for row in annotations
        }),
    )


if __name__ == "__main__":
    main()
