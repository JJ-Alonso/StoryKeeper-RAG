
import re
from typing import Any


def normalize_text(text: str) -> str:
    """Normaliza espacios y saltos de línea para comparar textos."""

    return re.sub(r"\s+", " ", text).strip()



def shorten_quote(
    quote: str,
    source_text: str,
    problem: str = "",
) -> str:
    """
    Reduce una cita extensa seleccionando las oraciones
    que contienen términos relacionados con el problema.
    """

    normalized_quote = normalize_text(quote)
    normalized_source = normalize_text(source_text)

    if not normalized_quote:
        return quote

    sentences = re.split(r"(?<=[.!?])\s+", normalized_quote)

    if len(sentences) <= 1:
        return normalized_quote

    if not isinstance(problem, str):
        return normalized_quote

    # Normaliza las palabras del problema.
    keywords = {
        word.lower()
        for word in re.findall(r"\b\w+\b", problem)
        if len(word) > 2
    }

    if not keywords:
        return normalized_quote

    relevant_sentences = []

    for sentence in sentences:
        if sentence not in normalized_source:
            continue

        sentence_words = {
            word.lower()
            for word in re.findall(r"\b\w+\b", sentence)
        }

        if sentence_words.intersection(keywords):
            relevant_sentences.append(sentence)

    if relevant_sentences:
        candidate = " ".join(relevant_sentences)

        if (
            candidate in normalized_quote
            and candidate in normalized_source
        ):
            return candidate

    return normalized_quote

def validate_evidence(
    evidence: list[dict[str, Any]],
    retrieved: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Comprueba que las evidencias proceden de fragmentos recuperados
    y que las citas aparecen literalmente en ellos.

    Reduce las citas extensas cuando puede identificar oraciones
    completas que aparecen en el fragmento original.
    """

    validated = []

    for item in evidence:
        chapter = item.get("chapter")
        chunk_index = item.get("chunk_index")
        quote = item.get("quote", "")

        matching_fragment = next(
            (
                fragment
                for fragment in retrieved
                if fragment.get("chapter") == chapter
                and fragment.get("chunk_index") == chunk_index
            ),
            None,
        )

        if matching_fragment is None:
            validated.append({
                **item,
                "valid": False,
                "reason": "El fragmento citado no fue recuperado.",
            })
            continue

        if not isinstance(quote, str):
            validated.append({
                **item,
                "valid": False,
                "reason": "La cita no tiene un formato de texto válido.",
            })
            continue

        source_text = normalize_text(
            matching_fragment.get("text", "")
        )
        normalized_quote = normalize_text(quote)

        if not normalized_quote:
            validated.append({
                **item,
                "valid": False,
                "reason": "La cita está vacía.",
            })
            continue

        if normalized_quote not in source_text:
            validated.append({
                **item,
                "valid": False,
                "reason": "La cita no aparece en el fragmento original.",
            })
            continue

        problem = item.get("description", "")

        shortened_quote = shorten_quote(
            normalized_quote,
            source_text,
            problem,
        )

        if (
            not shortened_quote
            or shortened_quote not in normalized_quote
            or shortened_quote not in source_text
        ):
            shortened_quote = normalized_quote

        validated.append({
            **item,
            "quote": shortened_quote,
            "valid": True,
            "reason": (
                "La cita coincide con el fragmento recuperado. "
                "Se ha reducido si contenía varias oraciones."
            ),
        })

    return validated
