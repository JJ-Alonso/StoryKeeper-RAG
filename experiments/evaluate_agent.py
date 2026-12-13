import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from storykeeper.agent import ContinuityAgent
from storykeeper.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    OLLAMA_BASE_URL,
    GENERATION_MODEL,
    EMBEDDING_MODEL,
    ML_MODEL_PATH,
    ML_METADATA_PATH,
)
from storykeeper.indexer import StoryIndexer
from storykeeper.ml_classifier import ContinuityClassifier
from storykeeper.ollama_client import OllamaClient
from storykeeper.rag import answer_question
from storykeeper.validator import normalize_text


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data/evaluation/agent_cases.json"
RESULTS_DIR = ROOT / "data/evaluation/results"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        file.write("\n")


class RecordingClient:
    def __init__(self, client):
        self.client = client
        self.generations = []

    def embed(self, text):
        return self.client.embed(text)

    def generate(self, prompt, *args, **kwargs):
        record = {
            "prompt": prompt,
            "args": list(args),
            "kwargs": kwargs,
        }

        self.generations.append(record)
        start = time.perf_counter()

        try:
            response = self.client.generate(
                prompt,
                *args,
                **kwargs,
            )
            record["response"] = response
            return response

        except Exception as error:
            record["error"] = (
                f"{type(error).__name__}: {error}"
            )
            raise

        finally:
            record["seconds"] = (
                time.perf_counter() - start
            )


class RecordingIndexer:
    def __init__(self, indexer):
        self.indexer = indexer
        self.searches = []

    def search(self, query, top_k):
        start = time.perf_counter()

        results = self.indexer.search(query, top_k)

        self.searches.append({
            "query": query,
            "top_k": top_k,
            "results": results,
            "seconds": time.perf_counter() - start,
        })

        return results


def retrieval_metrics(references, retrieved):
    if not references:
        return None

    ranks = []

    for rank, fragment in enumerate(retrieved, start=1):
        for reference in references:
            if (
                fragment["chapter"] == reference["chapter"]
                and fragment["chunk_index"]
                == reference["chunk_index"]
                and normalize_text(reference["quote"])
                in normalize_text(fragment["text"])
            ):
                ranks.append(rank)

    first_rank = min(ranks) if ranks else None

    return {
        "first_relevant_rank": first_rank,
        "hit_at_1": int(first_rank == 1),
        "hit_at_2": int(
            first_rank is not None and first_rank <= 2
        ),
        "hit_at_4": int(
            first_rank is not None and first_rank <= 4
        ),
        "reciprocal_rank": (
            1.0 / first_rank if first_rank else 0.0
        ),
    }


def extract_report_fields(report):
    result = {
        "diagnosis": None,
        "rules_status": None,
        "ml_status": None,
        "ml_score": None,
        "narrative_unavailable": False,
        "verified_evidence_count": 0,
        "unverified_evidence_count": 0,
    }

    first_line = report.splitlines()[0] if report else ""

    if first_line.startswith("RESULTADO GENERAL:"):
        result["diagnosis"] = (
            first_line.split(":", 1)[1].strip()
        )

    section = None

    for line in report.splitlines():
        line = line.strip()

        if line == "COMPROBACION LINGUISTICA:":
            section = "rules"

        elif line == "EVALUACION AUXILIAR ML:":
            section = "ml"

        elif line == "LIMITACIONES DEL ANALISIS:":
            section = None

        elif line.startswith("- Estado:"):
            status = line.split(":", 1)[1].strip()

            if section == "rules":
                result["rules_status"] = status

            elif section == "ml":
                result["ml_status"] = status

        elif (
            section == "ml"
            and line.startswith(
                "- Puntuacion de incoherencia:"
            )
        ):
            result["ml_score"] = float(
                line.split(":", 1)[1].strip()
            )

        elif line.startswith(
            "ESTADO DEL ANALISIS NARRATIVO: no_disponible"
        ):
            result["narrative_unavailable"] = True

        elif line.startswith("- [VERIFICADA]"):
            result["verified_evidence_count"] += 1

        elif line.startswith("- [NO VERIFICADA]"):
            result["unverified_evidence_count"] += 1

    return result


def inspect_generation(records):
    if not records:
        return {
            "generation_count": 0,
            "json_parseable": None,
        }

    raw = records[-1].get("response")

    if not isinstance(raw, str):
        return {
            "generation_count": len(records),
            "json_parseable": False,
        }

    try:
        parsed = json.loads(raw)
        parseable = isinstance(parsed, dict)

    except json.JSONDecodeError:
        parseable = False

    return {
        "generation_count": len(records),
        "json_parseable": parseable,
    }


def evaluate_case(case, client, indexer, agent):
    client.generations.clear()
    indexer.searches.clear()

    result = {
        "id": case["id"],
        "block": case["block"],
        "mode": case["mode"],
        "input": case["input"],
        "expected": case["expected"],
        "semantic_criterion": case["semantic_criterion"],
        "expected_references": case["expected_references"],
        "error": None,
        "response": None,
        "diagnosis_match": None,
    }

    start = time.perf_counter()

    try:
        if case["mode"] == "consultar":
            retrieved = indexer.search(
                case["input"],
                TOP_K,
            )

            result["response"] = answer_question(
                client,
                case["input"],
                retrieved,
            )

        else:
            report, retrieved = agent.review_scene(
                case["input"]
            )

            result["response"] = report
            result.update(extract_report_fields(report))
            result.update(
                inspect_generation(client.generations)
            )

            if case["expected"] != "exploratorio":
                result["diagnosis_match"] = (
                    result["diagnosis"] == case["expected"]
                    and not result["narrative_unavailable"]
                )

    except Exception as error:
        result["error"] = (
            f"{type(error).__name__}: {error}"
        )

    result["seconds"] = time.perf_counter() - start

    result["searches"] = list(indexer.searches)
    result["generations"] = list(client.generations)

    retrieved = (
        indexer.searches[0]["results"]
        if indexer.searches else []
    )

    result["retrieved"] = retrieved

    result["retrieval_metrics"] = retrieval_metrics(
        case["expected_references"],
        retrieved,
    )

    return result


def validate_dataset(dataset, chunks):
    cases = dataset["cases"]

    assert len(cases) == 30
    assert len({case["id"] for case in cases}) == 30

    assert Counter(case["mode"] for case in cases) == {
        "consultar": 12,
        "revisar": 18,
    }

    sources = {
        (chunk.chapter, chunk.chunk_index):
        normalize_text(chunk.text)
        for chunk in chunks
    }

    references = 0

    for case in cases:
        for reference in case["expected_references"]:
            references += 1

            key = (
                reference["chapter"],
                reference["chunk_index"],
            )

            quote = normalize_text(reference["quote"])

            assert quote
            assert key in sources, case["id"]
            assert quote in sources[key], case["id"]

    assert references == 25


def git_information():
    def run(*args):
        return subprocess.check_output(
            ["git", *args],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
        ).strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "working_tree": run("status", "--porcelain"),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--validate-only",
        action="store_true",
    )

    parser.add_argument(
        "--case",
        action="append",
        help="Evaluate only the selected case ID.",
    )

    args = parser.parse_args()

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    chapters_dir = ROOT / dataset["corpus"]

    cases = dataset["cases"]

    if args.case:
        selected = set(args.case)

        unknown = selected - {
            case["id"] for case in cases
        }

        if unknown:
            raise ValueError(
                f"Unknown case IDs: {sorted(unknown)}"
            )

        cases = [
            case for case in cases
            if case["id"] in selected
        ]

    raw_client = OllamaClient(
        OLLAMA_BASE_URL,
        GENERATION_MODEL,
        EMBEDDING_MODEL,
    )

    client = RecordingClient(raw_client)

    with tempfile.TemporaryDirectory(
        prefix="storykeeper_eval_"
    ) as temporary:

        real_indexer = StoryIndexer(
            Path(temporary) / "qdrant",
            client,
        )

        try:
            chunks = real_indexer.build_chunks(
                chapters_dir
            )

            validate_dataset(dataset, chunks)

            print("DATASET VALIDATION PASSED")
            print("CORPUS CHUNKS:", len(chunks))
            print("SELECTED CASES:", len(cases))

            if args.validate_only:
                return

            classifier = ContinuityClassifier(
                ML_MODEL_PATH,
                ML_METADATA_PATH,
            )

            if not classifier.available:
                raise RuntimeError(
                    f"ML unavailable: {classifier.load_error}"
                )

            indexed = real_indexer.index(chapters_dir)

            print("INDEXED CHUNKS:", indexed)

            indexer = RecordingIndexer(real_indexer)

            agent = ContinuityAgent(
                indexer,
                client,
                classifier=classifier,
            )

            run_id = datetime.now(timezone.utc).strftime(
                "%Y%m%dT%H%M%S_%fZ"
            )

            run_dir = RESULTS_DIR / run_id
            run_dir.mkdir(parents=True, exist_ok=False)

            metadata = {
                "run_id": run_id,
                "complete_battery": len(cases) == 30,
                "case_ids": [case["id"] for case in cases],
                "dataset_sha256": sha256(DATASET_PATH),
                "git": git_information(),
                "generation_model": GENERATION_MODEL,
                "embedding_model": EMBEDDING_MODEL,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "top_k": TOP_K,
                "indexed_chunks": indexed,
                "ml_model_sha256": sha256(ML_MODEL_PATH),
                "ml_metadata_sha256": sha256(
                    ML_METADATA_PATH
                ),
                "corpus_hashes": {
                    path.name: sha256(path)
                    for path in sorted(
                        chapters_dir.iterdir()
                    )
                    if path.is_file()
                    and path.suffix.lower()
                    in {".md", ".txt"}
                },
            }

            write_json(
                run_dir / "metadata.json",
                metadata,
            )

            results_path = run_dir / "results.jsonl"

            with results_path.open(
                "x",
                encoding="utf-8",
            ) as output:

                for position, case in enumerate(
                    cases,
                    start=1,
                ):
                    print(
                        f"[{position}/{len(cases)}] "
                        f"{case['id']} - {case['block']}",
                        flush=True,
                    )

                    result = evaluate_case(
                        case,
                        client,
                        indexer,
                        agent,
                    )

                    output.write(
                        json.dumps(
                            result,
                            ensure_ascii=False,
                            allow_nan=False,
                        ) + "\n"
                    )

                    output.flush()

                    print(
                        f"  Seconds: {result['seconds']:.2f}"
                    )

                    if result["error"]:
                        print("  ERROR:", result["error"])

                    elif case["mode"] == "revisar":
                        print(
                            "  Diagnosis:",
                            result.get("diagnosis"),
                        )

            print()
            print("EVALUATION FINISHED")
            print("RESULTS:", run_dir)

        finally:
            real_indexer.close()


if __name__ == "__main__":
    main()
