import argparse
import hashlib
import json
import subprocess
import time

from datetime import datetime, timezone
from pathlib import Path

from storykeeper.config import (
    OLLAMA_BASE_URL,
    EMBEDDING_MODEL,
)
from storykeeper.ollama_client import OllamaClient
from storykeeper.validator import normalize_text


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "data/evaluation/prompting_cases.json"
)

RESULTS_DIR = (
    ROOT / "data/evaluation/prompting_results"
)

EXPECTED_DATASET_HASH = (
    "7a8f1394ba28e1f61a65a5632a28965e"
    "533198df97b99aae4807f225da94d15c"
)

BASIC_SYSTEM = """
Eres un asistente de continuidad narrativa.

Compara la escena con el canon proporcionado.

Devuelve un objeto JSON con estos campos:

- resultado: coherente, posible_incoherencia o
  evidencia_insuficiente.
- resumen: texto.
- informacion_canon: lista de textos.
- problemas: lista de objetos con descripcion y explicacion.
- evidencias: lista de objetos con chapter, chunk_index,
  quote y description.
- informacion_adicional: lista de textos.

No incluyas Markdown.
""".strip()


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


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


def git_command(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def validate_schema(value, schema, path="$"):
    errors = []

    supported = {
        "type",
        "enum",
        "properties",
        "required",
        "additionalProperties",
        "items",
    }

    unknown = set(schema) - supported

    if unknown:
        raise ValueError(
            f"Unsupported schema keywords: {unknown}"
        )

    expected_type = schema.get("type")

    types = {
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
    }

    if expected_type not in types:
        raise ValueError(
            f"Unsupported type: {expected_type}"
        )

    if type(value) is not types[expected_type]:
        return [
            f"{path}: expected {expected_type}"
        ]

    if "enum" in schema:
        if value not in schema["enum"]:
            errors.append(
                f"{path}: invalid enum value"
            )

    if expected_type == "object":
        properties = schema.get("properties", {})

        for key in schema.get("required", []):
            if key not in value:
                errors.append(
                    f"{path}.{key}: missing"
                )

        if schema.get("additionalProperties") is False:
            for key in set(value) - set(properties):
                errors.append(
                    f"{path}.{key}: unexpected"
                )

        for key, child_schema in properties.items():
            if key in value:
                errors.extend(
                    validate_schema(
                        value[key],
                        child_schema,
                        f"{path}.{key}",
                    )
                )

    if expected_type == "array":
        for index, item in enumerate(value):
            errors.extend(
                validate_schema(
                    item,
                    schema["items"],
                    f"{path}[{index}]",
                )
            )

    return errors


def reject_constant(value):
    raise ValueError(
        f"Invalid JSON constant: {value}"
    )


def reject_duplicate_keys(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def inspect_response(raw, case):
    result = {
        "json_parseable": False,
        "schema_valid": False,
        "schema_errors": [],
        "original_diagnosis": None,
        "original_diagnosis_match": False,
        "final_diagnosis": None,
        "final_diagnosis_match": False,
        "diagnosis_adjusted": None,
        "provided_evidence_count": None,
        "verified_evidence_count": None,
        "rejected_evidence_count": None,
        "evidence_checks": [],
        "problem_count": None,
        "parse_error": None,
    }

    try:
        parsed = json.loads(
            raw,
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicate_keys,
        )
    except (ValueError, TypeError) as error:
        result["parse_error"] = str(error)
        return result

    result["json_parseable"] = True

    if isinstance(parsed, dict):
        diagnosis = parsed.get("resultado")

        allowed = {
            "coherente",
            "posible_incoherencia",
            "evidencia_insuficiente",
        }

        if isinstance(diagnosis, str):
            if diagnosis in allowed:
                result["original_diagnosis"] = diagnosis

                result["original_diagnosis_match"] = (
                    diagnosis == case["expected"]
                )

    errors = validate_schema(
        parsed,
        case["response_schema"],
    )

    result["schema_errors"] = errors
    result["schema_valid"] = not errors

    if errors:
        return result

    evidence = parsed["evidencias"]
    problems = parsed["problemas"]

    result["provided_evidence_count"] = len(evidence)
    result["problem_count"] = len(problems)

    chunks = {
        (item["chapter"], item["chunk_index"]):
        normalize_text(item["text"])
        for item in case["retrieved"]
    }

    for item in evidence:
        key = (
            item["chapter"],
            item["chunk_index"],
        )

        quote = normalize_text(item["quote"])

        verified = bool(
            quote
            and key in chunks
            and quote in chunks[key]
        )

        result["evidence_checks"].append({
            "evidence": item,
            "verified": verified,
        })

    verified_count = sum(
        item["verified"]
        for item in result["evidence_checks"]
    )

    result["verified_evidence_count"] = (
        verified_count
    )

    result["rejected_evidence_count"] = (
        len(evidence) - verified_count
    )

    original = parsed["resultado"]
    final = original

    if original == "coherente":
        if problems or verified_count == 0:
            final = "evidencia_insuficiente"

    elif original == "posible_incoherencia":
        if not problems or verified_count == 0:
            final = "evidencia_insuficiente"

    result["final_diagnosis"] = final

    result["final_diagnosis_match"] = (
        final == case["expected"]
    )

    result["diagnosis_adjusted"] = (
        final != original
    )

    return result


def validate_dataset(dataset):
    assert sha256(DATASET_PATH) == (
        EXPECTED_DATASET_HASH
    )

    assert dataset["fixed_retrieval"] is True
    assert dataset["independent_test"] is False
    assert dataset["generation_model"] == "gemma3:4b"
    assert dataset["num_predict"] == 1000

    cases = dataset["cases"]
    configurations = dataset["configurations"]

    assert len(cases) == 6
    assert len(configurations) == 6

    assert {case["id"] for case in cases} == {
        "C01", "C02", "D01",
        "D05", "E01", "E03",
    }

    assert {config["id"] for config in configurations} == {
        "P01", "P02", "P03",
        "P04", "P05", "P06",
    }

    total = len(cases) * sum(
        config["repetitions"]
        for config in configurations
    )

    assert total == dataset["total_generations"] == 48

    source = (
        ROOT / "data/evaluation/results"
        / dataset["source_run"]
        / "results.jsonl"
    )

    assert sha256(source) == (
        dataset["source_results_sha256"]
    )

    for case in cases:
        assert len(case["retrieved"]) == 3
        assert case["controlled_system"].strip()
        assert case["controlled_prompt"].strip()

        assert case["input"] in (
            case["controlled_prompt"]
        )

        for chunk in case["retrieved"]:
            assert chunk["text"] in (
                case["controlled_prompt"]
            )

    return total


def evaluate(client, case, config, repetition):
    system = (
        case["controlled_system"]
        if config["prompt_type"] == "controlled"
        else BASIC_SYSTEM
    )

    prompt = case["controlled_prompt"]

    options = {
        "temperature": config["temperature"],
        "seed": config["seed"],
        "num_predict": 1000,
    }

    kwargs = {
        "system": system,
        "options": options,
    }

    if config["structured"]:
        kwargs["response_schema"] = (
            case["response_schema"]
        )

    row = {
        "case_id": case["id"],
        "configuration_id": config["id"],
        "repetition": repetition,
        "input": case["input"],
        "expected": case["expected"],
        "semantic_criterion": case["semantic_criterion"],
        "configuration": config,
        "prompt": prompt,
        "kwargs": kwargs,
        "raw_response": None,
        "error": None,
        "metrics": None,
    }

    start = time.perf_counter()

    try:
        raw = client.generate(
            prompt,
            **kwargs,
        )
    except Exception as error:
        row["error"] = (
            f"{type(error).__name__}: {error}"
        )
        row["seconds"] = (
            time.perf_counter() - start
        )
        return row

    row["seconds"] = time.perf_counter() - start
    row["raw_response"] = raw

    row["metrics"] = inspect_response(
        raw,
        case,
    )

    return row


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--validate-only",
        action="store_true",
    )

    parser.add_argument(
        "--case",
        action="append",
    )

    parser.add_argument(
        "--configuration",
        action="append",
    )

    args = parser.parse_args()

    dataset = json.loads(
        DATASET_PATH.read_text(
            encoding="utf-8"
        )
    )

    total = validate_dataset(dataset)

    print("PROMPTING DATASET VALIDATION PASSED")
    print("TOTAL PLANNED GENERATIONS:", total)

    if args.validate_only:
        return

    cases = dataset["cases"]
    configurations = dataset["configurations"]

    if args.case:
        requested = set(args.case)
        available = {
            case["id"] for case in cases
        }

        if not requested <= available:
            parser.error("Unknown case ID")

        cases = [
            case for case in cases
            if case["id"] in requested
        ]

    if args.configuration:
        requested = set(args.configuration)
        available = {
            config["id"]
            for config in configurations
        }

        if not requested <= available:
            parser.error("Unknown configuration ID")

        configurations = [
            config for config in configurations
            if config["id"] in requested
        ]

    planned = len(cases) * sum(
        config["repetitions"]
        for config in configurations
    )

    client = OllamaClient(
        base_url=OLLAMA_BASE_URL,
        generation_model=dataset["generation_model"],
        embedding_model=EMBEDDING_MODEL,
    )

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    git_info = {
        "commit": git_command(
            "rev-parse", "HEAD"
        ),
        "branch": git_command(
            "branch", "--show-current"
        ),
        "working_tree": git_command(
            "status", "--porcelain"
        ),
    }

    run = RESULTS_DIR / run_id

    run.mkdir(
        parents=True,
        exist_ok=False,
    )

    metadata = {
        "run_id": run_id,
        "dataset_sha256": sha256(DATASET_PATH),
        "source_run": dataset["source_run"],
        "generation_model": dataset["generation_model"],
        "fixed_retrieval": True,
        "independent_test": False,
        "complete_battery": planned == total,
        "planned_generations": planned,
        "case_ids": [
            case["id"] for case in cases
        ],
        "configurations": configurations,
        "basic_system": BASIC_SYSTEM,
        "git": git_info,
        "final_diagnosis_method": (
            "Experimental literal-evidence consistency gate"
        ),
    }

    write_json(
        run / "metadata.json",
        metadata,
    )

    completed = 0

    with (run / "results.jsonl").open(
        "x",
        encoding="utf-8",
    ) as file:
        for case in cases:
            for config in configurations:
                for repetition in range(
                    1,
                    config["repetitions"] + 1,
                ):
                    completed += 1

                    print(
                        f"[{completed}/{planned}]",
                        case["id"],
                        config["id"],
                        f"Repeat {repetition}",
                        flush=True,
                    )

                    row = evaluate(
                        client,
                        case,
                        config,
                        repetition,
                    )

                    file.write(
                        json.dumps(
                            row,
                            ensure_ascii=False,
                            allow_nan=False,
                        ) + "\n"
                    )

                    file.flush()

                    print(
                        "  Seconds:",
                        round(row["seconds"], 2),
                    )

                    if row["error"]:
                        print(
                            "  ERROR:",
                            row["error"],
                        )
                        continue

                    metrics = row["metrics"]

                    print(
                        "  JSON:",
                        metrics["json_parseable"],
                        "| Schema:",
                        metrics["schema_valid"],
                    )

                    print(
                        "  Original:",
                        metrics["original_diagnosis"],
                        "| Final:",
                        metrics["final_diagnosis"],
                    )

                    print(
                        "  Verified evidence:",
                        metrics["verified_evidence_count"],
                    )

    print("PROMPTING EVALUATION FINISHED")
    print("GENERATIONS:", completed)
    print("RESULTS:", run)


if __name__ == "__main__":
    main()
