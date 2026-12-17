import hashlib
import json
import re
import time

from datetime import datetime, timezone
from pathlib import Path

import requests


BASE = Path(__file__).resolve().parent
SOURCES = BASE / "literary" / "sources"

BOOKS = {
    "don_quijote": 2000,
    "lazarillo_de_tormes": 320,
    "la_regenta": 17073,
    "los_pazos_de_ulloa": 18005,
}


def validate_text(content):
    text = content.decode("utf-8-sig")

    if len(text) < 10000:
        raise ValueError("Text is unexpectedly short.")

    if not re.search(
        r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG",
        text,
        re.IGNORECASE,
    ):
        raise ValueError("Missing Gutenberg start marker.")

    if not re.search(
        r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG",
        text,
        re.IGNORECASE,
    ):
        raise ValueError("Missing Gutenberg end marker.")

    return text


def download_book(name, book_id):
    path = SOURCES / f"{name}.txt"

    url = (
        f"https://www.gutenberg.org/"
        f"cache/epub/{book_id}/pg{book_id}.txt"
    )

    print("\n" + "=" * 60)
    print("BOOK:", name)
    print("URL:", url)
    print("=" * 60)

    if path.exists():
        content = path.read_bytes()
        text = validate_text(content)

        print("Using existing validated file.")

    else:
        for attempt in range(1, 4):
            try:
                print(f"Download attempt {attempt}/3")

                response = requests.get(
                    url,
                    timeout=(15, 30),
                    headers={
                        "User-Agent": (
                            "StoryKeeper Academic Research"
                        )
                    },
                )

                response.raise_for_status()

                content = response.content
                text = validate_text(content)

                temporary = path.with_suffix(".tmp")
                temporary.write_bytes(content)
                temporary.replace(path)

                break

            except (
                requests.RequestException,
                ValueError,
            ) as error:
                print("Attempt failed:", error)

                if attempt == 3:
                    raise

                time.sleep(attempt * 2)

    metadata = {
        "source_work": name,
        "gutenberg_id": book_id,
        "catalog_url": (
            f"https://www.gutenberg.org/ebooks/{book_id}"
        ),
        "source_url": url,
        "filename": path.name,
        "bytes": len(content),
        "characters": len(text),
        "sha256": hashlib.sha256(content).hexdigest(),
        "verified_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    print("Characters:", len(text))
    print("Bytes:", len(content))
    print("SHA256:", metadata["sha256"])
    print("STATUS: OK")

    return metadata


def main():
    SOURCES.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = []
    failures = []

    for name, book_id in BOOKS.items():
        try:
            metadata = download_book(
                name,
                book_id,
            )

            manifest.append(metadata)

        except Exception as error:
            failures.append(name)
            print("DOWNLOAD FAILED:", error)

    report = {
        "sources": manifest,
        "failed": failures,
    }

    (
        SOURCES / "manifest.json"
    ).write_text(
        json.dumps(report, indent=4) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)

    print("Successful:", len(manifest))
    print("Failed:", len(failures))

    for name in failures:
        print("FAILED:", name)

    if failures:
        raise SystemExit(1)

    print("\nALL LITERARY SOURCES READY")


if __name__ == "__main__":
    main()
