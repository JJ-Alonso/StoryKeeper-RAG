import hashlib
import json
import re

from pathlib import Path

from inspect_literary_sources import extract_body


BASE = Path(__file__).resolve().parent

LITERARY = BASE / "literary"
SOURCES = LITERARY / "sources"
CHAPTERS = LITERARY / "chapters"

SOURCE_MANIFEST = SOURCES / "manifest.json"
CHAPTER_MANIFEST = CHAPTERS / "manifest.json"


EXPECTED_COUNTS = {
    "don_quijote": 126,
    "lazarillo_de_tormes": 7,
    "la_regenta": 30,
    "los_pazos_de_ulloa": 30,
}


ROMAN_VALUES = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}


ORDINALS = {
    "primero": 1,
    "segundo": 2,
    "tercero": 3,
    "cuarto": 4,
    "quinto": 5,
    "sexto": 6,
    "s\u00e9ptimo": 7,
}


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def roman_to_int(value):
    value = value.upper()

    total = 0
    previous = 0

    for character in reversed(value):
        current = ROMAN_VALUES[character]

        if current < previous:
            total -= current
        else:
            total += current

        previous = current

    return total


def require_marker(lines, line_number, expected):
    actual = lines[line_number - 1].strip()

    if actual.casefold() != expected.casefold():
        raise ValueError(
            f"Unexpected marker at line {line_number}: "
            f"{actual!r}"
        )


def load_source(entry):
    path = SOURCES / entry["filename"]

    if sha256(path) != entry["sha256"]:
        raise ValueError(
            f"Source checksum mismatch: {path}"
        )

    text = path.read_text(
        encoding="utf-8-sig"
    )

    return extract_body(text).splitlines()


def find_headings(lines, pattern, start, end):
    headings = []

    for index in range(start, end):
        match = re.match(
            pattern,
            lines[index].strip(),
        )

        if match:
            headings.append(
                (index, match.group(1))
            )

    return headings


def validate_sequence(numbers, expected):
    if numbers != expected:
        raise ValueError(
            f"Invalid chapter sequence.\n"
            f"Expected: {expected}\n"
            f"Actual: {numbers}"
        )


def build_sections(
    lines,
    headings,
    numbers,
    end,
    filename_builder,
    part=None,
):
    sections = []

    for position, (start, _) in enumerate(headings):
        stop = (
            headings[position + 1][0]
            if position + 1 < len(headings)
            else end
        )

        while stop > start and not lines[stop - 1].strip():
            stop -= 1

        text = "\n".join(
            lines[start:stop]
        ).strip()

        if len(text) < 100:
            raise ValueError(
                f"Unexpectedly short section at {start + 1}"
            )

        number = numbers[position]

        sections.append({
            "filename": filename_builder(number),
            "chapter_number": number,
            "part": part,
            "body_start_line": start + 1,
            "body_end_line": stop,
            "heading": lines[start].strip(),
            "text": text,
        })

    return sections


def segment_don_quijote(lines):
    require_marker(
        lines,
        18009,
        "Finis",
    )

    require_marker(
        lines,
        37671,
        "Fin",
    )

    pattern = (
        r"^Cap\u00edtulo\s+"
        r"([Pp]rimero|[IVXLCDM]+)\."
    )

    sections = []

    parts = [
        (1, 1037, 18008, 52),
        (2, 18366, 37670, 74),
    ]

    for part, start, end, expected in parts:
        headings = find_headings(
            lines,
            pattern,
            start,
            end,
        )

        numbers = [
            1 if value.lower() == "primero"
            else roman_to_int(value)
            for _, value in headings
        ]

        validate_sequence(
            numbers,
            list(range(1, expected + 1)),
        )

        sections.extend(
            build_sections(
                lines,
                headings,
                numbers,
                end,
                lambda number: (
                    f"part_{part:02d}_"
                    f"chapter_{number:03d}.txt"
                ),
                part=part,
            )
        )

    return sections


def segment_lazarillo(lines):
    pattern = (
        r"^Tratado\s+"
        r"(Primero|Segundo|Tercero|Cuarto|"
        r"Quinto|Sexto|S\u00e9ptimo)$"
    )

    headings = find_headings(
        lines,
        pattern,
        0,
        len(lines),
    )

    numbers = [
        ORDINALS[value.lower()]
        for _, value in headings
    ]

    validate_sequence(
        numbers,
        list(range(1, 8)),
    )

    return build_sections(
        lines,
        headings,
        numbers,
        len(lines),
        lambda number: (
            f"treatise_{number:03d}.txt"
        ),
    )


def segment_la_regenta(lines):
    require_marker(
        lines,
        16245,
        "FIN DE LA PRIMERA PARTE",
    )

    require_marker(
        lines,
        34270,
        "FIN DE LA NOVELA",
    )

    pattern = r"^--([IVXLCDM]+)--$"

    sections = []

    parts = [
        (1, 409, 16244, 1, 15),
        (2, 16268, 34269, 16, 30),
    ]

    for part, start, end, first, last in parts:
        headings = find_headings(
            lines,
            pattern,
            start,
            end,
        )

        numbers = [
            roman_to_int(value)
            for _, value in headings
        ]

        validate_sequence(
            numbers,
            list(range(first, last + 1)),
        )

        sections.extend(
            build_sections(
                lines,
                headings,
                numbers,
                end,
                lambda number: (
                    f"chapter_{number:03d}.txt"
                ),
                part=part,
            )
        )

    return sections


def segment_los_pazos(lines):
    require_marker(
        lines,
        3446,
        "Tomo II",
    )

    require_marker(
        lines,
        9099,
        "Par\u00eds, Marzo de 1886.",
    )

    pattern = r"^-?([IVXLCDM]+)(?:-|\.)$"

    sections = []

    parts = [
        (1, 19, 3445, 1, 11),
        (2, 3450, 9098, 12, 30),
    ]

    for part, start, end, first, last in parts:
        headings = find_headings(
            lines,
            pattern,
            start,
            end,
        )

        numbers = [
            roman_to_int(value)
            for _, value in headings
        ]

        validate_sequence(
            numbers,
            list(range(first, last + 1)),
        )

        sections.extend(
            build_sections(
                lines,
                headings,
                numbers,
                end,
                lambda number: (
                    f"chapter_{number:03d}.txt"
                ),
                part=part,
            )
        )

    return sections


SEGMENTERS = {
    "don_quijote": segment_don_quijote,
    "lazarillo_de_tormes": segment_lazarillo,
    "la_regenta": segment_la_regenta,
    "los_pazos_de_ulloa": segment_los_pazos,
}


def main():
    source_manifest = json.loads(
        SOURCE_MANIFEST.read_text(
            encoding="utf-8-sig"
        )
    )

    entries = source_manifest["sources"]

    if len(entries) != len(EXPECTED_COUNTS):
        raise ValueError("Unexpected source count.")

    if {
        entry["source_work"]
        for entry in entries
    } != set(EXPECTED_COUNTS):
        raise ValueError("Unexpected literary sources.")

    if CHAPTERS.exists() and any(CHAPTERS.iterdir()):
        raise FileExistsError(
            "Chapter directory is not empty."
        )

    prepared = []

    for entry in entries:
        work = entry["source_work"]

        print("\n" + "=" * 60)
        print("WORK:", work)
        print("=" * 60)

        lines = load_source(entry)

        sections = SEGMENTERS[work](lines)

        expected = EXPECTED_COUNTS[work]

        if len(sections) != expected:
            raise ValueError(
                f"{work}: expected {expected} sections, "
                f"got {len(sections)}"
            )

        filenames = [
            section["filename"]
            for section in sections
        ]

        if len(filenames) != len(set(filenames)):
            raise ValueError(
                f"Duplicate filenames: {work}"
            )

        prepared.append(
            (entry, sections)
        )

        print("Source checksum: OK")
        print("Chapter sequence: OK")
        print("Sections:", len(sections))
        print("First:", filenames[0])
        print("Last:", filenames[-1])

    records = []

    for entry, sections in prepared:
        work = entry["source_work"]

        destination = CHAPTERS / work

        destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        for section in sections:
            path = destination / section["filename"]

            text = section["text"]

            path.write_text(
                text + "\n",
                encoding="utf-8",
            )

            records.append({
                "source_work": work,
                "source_sha256": entry["sha256"],
                "source_url": entry["source_url"],
                "chapter_id": (
                    f"{work}/{path.stem}"
                ),
                "filename": (
                    f"{work}/{path.name}"
                ),
                "chapter_number": (
                    section["chapter_number"]
                ),
                "part": section["part"],
                "heading": section["heading"],
                "body_start_line": (
                    section["body_start_line"]
                ),
                "body_end_line": (
                    section["body_end_line"]
                ),
                "characters": len(text),
                "sha256": sha256(path),
            })

    assert len(records) == 193

    manifest = {
        "segmentation_version": "1.0",
        "source_count": len(prepared),
        "chapter_count": len(records),
        "line_reference": (
            "One-based inclusive line numbers "
            "in the extracted source body."
        ),
        "chapters": records,
    }

    CHAPTER_MANIFEST.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=4,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("LITERARY CORPUS SUMMARY")
    print("=" * 60)

    for work in EXPECTED_COUNTS:
        subset = [
            row for row in records
            if row["source_work"] == work
        ]

        characters = sum(
            row["characters"]
            for row in subset
        )

        print(
            f"{work}: "
            f"{len(subset)} sections, "
            f"{characters} characters"
        )

    print("\nTotal sections:", len(records))

    print(
        "Total characters:",
        sum(
            row["characters"]
            for row in records
        ),
    )

    print("Manifest:", CHAPTER_MANIFEST)

    print("\nLITERARY CORPUS PREPARED SUCCESSFULLY")


if __name__ == "__main__":
    main()
