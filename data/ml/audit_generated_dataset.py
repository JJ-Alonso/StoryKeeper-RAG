import pandas as pd

from pathlib import Path
from pandas.testing import assert_frame_equal


BASE = Path(__file__).resolve().parent

FEATURES = [
    "entity_match",
    "attribute_match",
    "value_similarity",
    "temporal_conflict",
    "negation_conflict",
    "evidence_count",
    "retrieval_score",
]


def main():
    df = pd.read_csv(
        BASE / "continuity_dataset.csv"
    )

    annotations = pd.read_csv(
        BASE / "dataset_annotations.csv"
    )

    accepted = annotations[
        annotations["annotation_status"] == "accepted"
    ]

    assert len(df) == len(accepted)
    assert df["sample_id"].is_unique
    assert accepted["sample_id"].is_unique

    assert set(df["sample_id"]) == set(
        accepted["sample_id"]
    )

    assert df["label"].isin([0, 1]).all()

    metadata = [
        "canon",
        "scene",
        "label",
        "category",
        "source_group",
        "source_work",
        "source_type",
    ]

    actual = df.set_index("sample_id").sort_index()
    expected = accepted.set_index("sample_id").sort_index()

    assert_frame_equal(
        actual[metadata],
        expected[metadata],
        check_dtype=False,
    )

    assert (
        df.groupby("source_group")["source_work"]
        .nunique()
        .max() == 1
    )

    assert df["canon_retrieved"].isin([0, 1]).all()

    hits = df["canon_retrieved"] == 1

    assert df.loc[hits, "canon_rank"].notna().all()
    assert df.loc[~hits, "canon_rank"].isna().all()

    print("DATASET VALIDATION: PASSED")
    print("Shape:", df.shape)
    print("Works:", df["source_work"].nunique())
    print("Groups:", df["source_group"].nunique())

    print("\nLABEL DISTRIBUTION:")
    print(pd.crosstab(df["source_work"], df["label"]))

    print("\nRETRIEVAL METRICS:")

    for work, group in df.groupby("source_work"):
        ranks = group["canon_rank"]

        print(f"\n{work}")
        print("Samples:", len(group))
        print("Hit Rate@1:", round((ranks == 1).mean(), 4))
        print("Hit Rate@4:", round(group["canon_retrieved"].mean(), 4))
        print("MRR@4:", round((1 / ranks).fillna(0).mean(), 4))

    print("\nMISSING VALUES:")
    print(df[FEATURES].isna().sum())

    print("\nMISSING PERCENTAGES:")
    print((df[FEATURES].isna().mean() * 100).round(2))

    print("\nFEATURE VARIABILITY:")
    print(df[FEATURES].nunique())

    print("\nFEATURE MEANS BY LABEL:")
    print(
        df.groupby("label")[FEATURES]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nMISSED CANON:")
    print(
        df.loc[
            ~hits,
            ["sample_id", "canon", "scene", "label"]
        ].to_string(index=False)
    )

    print("\nPILOT REGRESSION CHECK:")

    pilot = pd.read_csv(
        BASE / "artifacts/reports/pilot_dataset.csv"
    )

    current = df[
        df["source_work"] == "storykeeper_seed"
    ].copy()

    pilot["canon_rank"] = pilot["canon_rank"].astype("Int64")
    current["canon_rank"] = current["canon_rank"].astype("Int64")

    assert_frame_equal(
        pilot.sort_values("sample_id").reset_index(drop=True),
        current.sort_values("sample_id").reset_index(drop=True),
        check_exact=False,
        rtol=1e-5,
        atol=1e-6,
    )

    print("PASSED")

    print("\nIDENTICAL FEATURES WITH OPPOSITE LABELS:")

    conflicts = (
        df.groupby(FEATURES, dropna=False)["label"]
        .nunique()
    )

    print(int((conflicts > 1).sum()))

    print("\nLINGUISTIC FEATURES WITH OPPOSITE LABELS:")

    conflicts = (
        df.groupby(FEATURES[:5], dropna=False)["label"]
        .nunique()
    )

    print(int((conflicts > 1).sum()))

    print("\nAll validations completed.")


if __name__ == "__main__":
    main()
