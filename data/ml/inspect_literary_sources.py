import hashlib
import json
import re

from pathlib import Path


BASE = Path(__file__).resolve().parent
SOURCES = BASE / "literary" / "sources"


def extract_body(text):
    start = re.search(
        r"^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*$",
        text,
        re.IGNORECASE | re.MULTILINE,
    )

    end = re.search(
        r"^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*$",
        text,
        re.IGNORECASE | re.MULTILINE,
    )

    if not start or not end:
        raise ValueError("Gutenberg markers not found.")

    if start.end() >= end.start():
        raise ValueError("Invalid Gutenberg boundaries.")

    return text[start.end():end.start()].strip()


def inspect_book(metadata):
    path = SOURCES / metadata["filename"]

    content = path.read_bytes()

    actual_hash = hashlib.sha256(
        content
    ).hexdigest()

    assert actual_hash == metadata["sha256"]

    text = content.decode("utf-8-sig")
    body = extract_body(text)

    lines = body.splitlines()

    print("\n" + "=" * 75)
    print("WORK:", metadata["source_work"])
    print("=" * 75)

    print("SHA256: PASSED")
    print("Original characters:", len(text))
    print("Body characters:", len(body))
    print("Body lines:", len(lines))

    print("\nFIRST 100 NON-EMPTY LINES:")

    count = 0

    for index, line in enumerate(lines, start=1):
        if line.strip():
            print(f"{index:6d} | {line[:200]}")
            count += 1

        if count >= 100:
            break

    patterns = {
        "chapter": (
            r"^\s*[_*]*cap[i\u00ed]tulo\b"
        ),
        "treatise": (
            r"^\s*[_*]*tratado\b"
        ),
        "roman_numeral": (
            r"^\s*[_*]*[IVXLCDM]+[.)]?[_*]*\s*$"
        ),
        "part": (
            r"^\s*[_*]*(?:primera|segunda|tercera)"
            r"\s+parte\b"
        ),
        "volume": (
            r"^\s*[_*]*tomo\b"
        ),
    }

    print("\nPOSSIBLE STRUCTURAL HEADINGS:")

    for name, pattern in patterns.items():
        matches = []

        for index, line in enumerate(lines, start=1):
            if re.search(
                pattern,
                line,
                re.IGNORECASE,
            ):
                matches.append((index, line.strip()))

        print(f"\n{name.upper()}: {len(matches)} matches")

        for index, line in matches[:35]:
            print(f"{index:6d} | {line[:160]}")

        if len(matches) > 35:
            print("...")


def main():
    manifest = json.loads(
        (SOURCES / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    assert not manifest["failed"]
    assert len(manifest["sources"]) == 4

    for metadata in manifest["sources"]:
        inspect_book(metadata)

    print("\nALL SOURCE INTEGRITY CHECKS PASSED")


if __name__ == "__main__":
    main()
