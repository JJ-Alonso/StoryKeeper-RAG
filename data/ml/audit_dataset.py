import csv
from collections import Counter
from pathlib import Path

from storykeeper.feature_extractor import extract_features

DATASET_PATH = Path("data/ml/dataset_seed.csv")

FEATURES = [
    "entity_match",
    "attribute_match",
    "value_similarity",
    "temporal_conflict",
    "negation_conflict",
]

with DATASET_PATH.open(
    encoding="utf-8-sig",
    newline="",
) as file:
    rows = list(csv.DictReader(file))

differences = Counter()
missing_values = Counter()
matching_rows = 0

for index, row in enumerate(rows, start=1):
    calculated = extract_features(
        row["scene"],
        [
            {
                "text": row["canon"],
                "distance": 0.2,
            }
        ],
    )

    row_differences = []

    for feature in FEATURES:
        expected = (
            float(row[feature])
            if row[feature].strip()
            else None
        )

        actual = calculated.get(feature)

        if actual is None:
            missing_values[feature] += 1

        if expected != actual:
            differences[feature] += 1
            row_differences.append(
                (feature, expected, actual)
            )

    if not row_differences:
        matching_rows += 1
        continue

    print(f"\nEJEMPLO {index}")
    print("CANON:", row["canon"])
    print("ESCENA:", row["scene"])
    print("ETIQUETA:", row["label"])

    for feature, expected, actual in row_differences:
        print(
            f"  {feature}: "
            f"manual={expected} | "
            f"calculado={actual}"
        )

print("\n" + "=" * 60)
print("RESUMEN DE LA AUDITORIA")
print("=" * 60)

print("Ejemplos analizados:", len(rows))
print("Coincidencia completa:", matching_rows)
print("Con discrepancias:", len(rows) - matching_rows)

print("\nDISCREPANCIAS POR CARACTERISTICA:")

for feature in FEATURES:
    print(f"  {feature}: {differences[feature]}")

print("\nVALORES NO COMPARABLES:")

for feature in FEATURES:
    print(f"  {feature}: {missing_values[feature]}")
