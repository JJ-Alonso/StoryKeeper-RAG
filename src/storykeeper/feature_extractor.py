import re
from typing import Any

from storykeeper.fact_extractor import extract_facts


def extract_retrieval_features(
    retrieved: list[dict[str, Any]],
) -> dict[str, int | float]:
    """
    Extrae características directamente de los fragmentos recuperados.

    retrieval_score representa la mayor similitud coseno
    normalizada entre los fragmentos recuperados.
    """

    if not retrieved:
        return {
            "evidence_count": 0,
            "retrieval_score": 0.0,
        }

    scores = []

    for item in retrieved:
        distance = item.get("distance")

        if distance is None:
            continue

        cosine_score = 1.0 - float(distance)
        score = (cosine_score + 1.0) / 2.0
        score = max(0.0, min(1.0, score))
        scores.append(score)

    return {
        "evidence_count": len(retrieved),
        "retrieval_score": max(scores, default=0.0),
    }


def _normalize(value: Any) -> str | None:
    """Normaliza valores textuales para comparaciones básicas."""

    if not isinstance(value, str):
        return None

    return value.lower().strip()


def _get_matching_pairs(
    scene_facts: list[dict[str, Any]],
    canon_facts: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """
    Empareja hechos de escena y canon de forma uno a uno.

    Prioriza coincidencias de sujeto, objeto, predicado,
    atributo y valor.

    Descarta los emparejamientos ambiguos.
    """

    candidates = []

    for scene_index, scene_fact in enumerate(scene_facts):
        scene_subject = _normalize(scene_fact.get("subject"))
        scene_object = _normalize(scene_fact.get("object"))

        if scene_subject is None:
            continue

        for canon_index, canon_fact in enumerate(canon_facts):
            canon_subject = _normalize(canon_fact.get("subject"))
            canon_object = _normalize(canon_fact.get("object"))

            if (
                scene_subject != canon_subject
                or scene_object != canon_object
            ):
                continue

            score = 1

            scene_predicate = _normalize(
                scene_fact.get("predicate")
            )
            canon_predicate = _normalize(
                canon_fact.get("predicate")
            )

            if (
                scene_predicate is not None
                and scene_predicate == canon_predicate
            ):
                score += 2

            scene_attribute = _normalize(
                scene_fact.get("attribute")
            )
            canon_attribute = _normalize(
                canon_fact.get("attribute")
            )

            if (
                scene_attribute is not None
                and scene_attribute == canon_attribute
            ):
                score += 4

            scene_value = _normalize(scene_fact.get("value"))
            canon_value = _normalize(canon_fact.get("value"))

            if (
                scene_value is not None
                and scene_value == canon_value
            ):
                score += 8

            candidates.append(
                (score, scene_index, canon_index)
            )

    # Conservar únicamente el candidato mejor puntuado
    # de cada hecho de la escena, siempre que sea único.
    best_by_scene = {}

    for scene_index in range(len(scene_facts)):
        scene_candidates = [
            candidate
            for candidate in candidates
            if candidate[1] == scene_index
        ]

        if not scene_candidates:
            continue

        best_score = max(
            candidate[0] for candidate in scene_candidates
        )

        best_candidates = [
            candidate
            for candidate in scene_candidates
            if candidate[0] == best_score
        ]

        if len(best_candidates) == 1:
            best_by_scene[scene_index] = best_candidates[0]

    # Evitar que varios hechos de escena utilicen
    # el mismo hecho del canon.
    canon_claims = {}

    for candidate in best_by_scene.values():
        canon_index = candidate[2]
        canon_claims.setdefault(canon_index, []).append(candidate)

    pairs = []

    for scene_index, candidate in best_by_scene.items():
        canon_index = candidate[2]

        if len(canon_claims[canon_index]) != 1:
            continue

        pairs.append(
            (scene_facts[scene_index], canon_facts[canon_index])
        )

    return pairs

def _get_temporal_pairs(
    scene_facts: list[dict[str, Any]],
    canon_facts: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """
    Empareja hechos temporales por sujeto y predicado.

    No exige coincidencia de objeto porque un hecho temporal
    puede no tener un objeto explícito.
    """

    pairs = []

    for scene_fact in scene_facts:
        if scene_fact.get("attribute") == "estado_vital":
            continue

        scene_subject = _normalize(scene_fact.get("subject"))
        scene_predicate = _normalize(scene_fact.get("predicate"))
        scene_time = _normalize(
            scene_fact.get("temporal_expression")
        )

        if (
            scene_subject is None
            or scene_predicate is None
            or scene_time is None
        ):
            continue

        candidates = [
            canon_fact
            for canon_fact in canon_facts
            if canon_fact.get("attribute") != "estado_vital"
            and _normalize(canon_fact.get("subject")) == scene_subject
            and _normalize(canon_fact.get("predicate")) == scene_predicate
            and _normalize(canon_fact.get("temporal_expression")) is not None
        ]

        if len(candidates) == 1:
            pairs.append((scene_fact, candidates[0]))

    return pairs



def _get_accompaniment_conflict(
    scene_facts: list[dict[str, Any]],
    canon_facts: list[dict[str, Any]],
) -> int | None:
    """
    Compara afirmaciones de acompañamiento por sujeto.

    Distingue entre soledad explícita, acompañamiento
    identificado y acompañamiento de identidad desconocida.
    """

    compared = False

    for scene_fact in scene_facts:
        if _normalize(scene_fact.get("predicate")) != "acompa\u00f1ar":
            continue

        scene_subject = _normalize(scene_fact.get("subject"))

        if scene_subject is None:
            continue

        scene_object = _normalize(scene_fact.get("object"))
        scene_negated = bool(scene_fact.get("negated"))

        for canon_fact in canon_facts:
            if _normalize(canon_fact.get("predicate")) != "acompa\u00f1ar":
                continue

            if _normalize(canon_fact.get("subject")) != scene_subject:
                continue

            canon_object = _normalize(canon_fact.get("object"))
            canon_negated = bool(canon_fact.get("negated"))

            # Dos afirmaciones genéricas: sola / no sola.
            if scene_object is None and canon_object is None:
                compared = True

                if scene_negated != canon_negated:
                    return 1

                continue

            # Soledad explícita frente a un acompañante concreto.
            if scene_object is None:
                if scene_negated and not canon_negated:
                    return 1

                compared = True
                continue

            if canon_object is None:
                if canon_negated and not scene_negated:
                    return 1

                compared = True
                continue

            # Dos afirmaciones sobre la misma persona.
            if scene_object == canon_object:
                compared = True

                if scene_negated != canon_negated:
                    return 1

    return 0 if compared else None

def _extract_entity_aliases(
    canon_texts: list[str],
) -> dict[str, str]:
    """
    Obtiene equivalencias a partir de relaciones explícitas.

    Ejemplo:
    'Martín es el amigo de Elena'
    -> 'amigo de elena': 'Martín'
    """

    name = r"[A-Z\u00C0-\u00D6\u00D8-\u00DE][a-z\u00DF-\u00F6\u00F8-\u00FF]+"

    pattern = re.compile(
        rf"\b({name})\s+es\s+(?:(?:el|la)\s+)?"
        rf"(amigo|amiga|hermano|hermana)\s+de\s+({name})\b",
        re.IGNORECASE,
    )

    aliases = {}

    for text in canon_texts:
        for match in pattern.finditer(text):
            person, relation, related_person = match.groups()

            alias = f"{relation} de {related_person}".lower()
            aliases[alias] = person

    return aliases


def _resolve_entity_aliases(
    facts: list[dict[str, Any]],
    aliases: dict[str, str],
) -> list[dict[str, Any]]:
    """Sustituye referencias indirectas por identidades explícitas."""

    resolved = []

    for fact in facts:
        updated_fact = fact.copy()
        subject = _normalize(updated_fact.get("subject"))

        if subject in aliases:
            updated_fact["subject"] = aliases[subject]

        resolved.append(updated_fact)

    return resolved


def _get_explicit_weekday(text: str | None) -> str | None:
    """Extrae un día de la semana si aparece explícitamente."""

    if not text:
        return None

    weekdays = (
        "lunes",
        "martes",
        "miércoles",
        "jueves",
        "viernes",
        "sábado",
        "domingo",
    )

    normalized = _normalize(text)

    for weekday in weekdays:
        if re.search(rf"\b{weekday}\b", normalized):
            return weekday

    return None



def _get_value_similarity(
    attribute: str,
    first_value: str,
    second_value: str,
) -> float:
    """Calcula similitud entre valores mediante reglas semanticas."""

    first = _normalize(first_value)
    second = _normalize(second_value)

    equivalents = {
        "color": {
            "roja": "rojo",
            "negra": "negro",
            "blanca": "blanco",
            "amarilla": "amarillo",
        },
        "material": {
            "met\u00e1lica": "met\u00e1lico",
        },
    }

    aliases = equivalents.get(attribute, {})

    first = aliases.get(first, first)
    second = aliases.get(second, second)

    if first == second:
        return 1.0

    related_values = {
        "color": {
            frozenset(("azul", "celeste")): 0.85,
        },
        "material": {
            frozenset(("hierro", "met\u00e1lico")): 0.90,
            frozenset(("acero", "met\u00e1lico")): 0.90,
        },
    }

    pair = frozenset((first, second))

    return related_values.get(attribute, {}).get(pair, 0.0)



def _get_arrival_reference(
    fact: dict[str, Any],
) -> tuple[str, str] | None:
    """Reconoce referencias explicitas a una llegada."""

    text = str(fact.get("source_text") or "").lower()

    match = re.search(
        r"\b(antes de llegar|despu\u00e9s de llegar|"
        r"al llegar|cuando lleg\u00f3)\s+a\s+"
        r"([\w]+(?:\s+[\w]+)*)(?=[.,;!?]|$)",
        text,
    )

    if match is None:
        return None

    expression = match.group(1)
    destination = match.group(2).strip()

    if expression == "antes de llegar":
        position = "before"
    elif expression == "despu\u00e9s de llegar":
        position = "after"
    else:
        position = "at"

    return position, destination


def _get_life_state_comparison(
    scene_fact: dict[str, Any],
    canon_fact: dict[str, Any],
) -> tuple[float | None, int | None]:
    """Compara estados vitales con restricciones temporales."""

    scene_value = scene_fact.get("value")
    canon_value = canon_fact.get("value")

    if (
        scene_value not in {"vivo", "muerto"}
        or canon_value not in {"vivo", "muerto"}
    ):
        return None, None

    if scene_value == canon_value:
        return 1.0, None

    scene_reference = _get_arrival_reference(scene_fact)
    canon_reference = _get_arrival_reference(canon_fact)

    if scene_reference and canon_reference:
        scene_position, scene_destination = scene_reference
        canon_position, canon_destination = canon_reference

        if scene_destination != canon_destination:
            return None, None

        positions = {
            "before": 0,
            "at": 1,
            "after": 2,
        }

        scene_order = positions[scene_position]
        canon_order = positions[canon_position]

        dead_order = (
            scene_order
            if scene_value == "muerto"
            else canon_order
        )

        alive_order = (
            scene_order
            if scene_value == "vivo"
            else canon_order
        )

        if dead_order < alive_order:
            return 0.0, 1

        if dead_order == alive_order == 1:
            return 0.0, 0

        return None, None

    scene_time = _normalize(
        scene_fact.get("temporal_expression")
    )

    canon_time = _normalize(
        canon_fact.get("temporal_expression")
    )

    if (
        scene_time is not None
        and scene_time == canon_time
        and _get_explicit_weekday(scene_time) is not None
    ):
        return 0.0, 0

    return None, None


def extract_features(
    scene: str,
    retrieved: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Construye características lingüísticas y de recuperación.

    Las comparaciones solo se realizan cuando existe
    información suficiente en ambos textos.
    """

    features = extract_retrieval_features(retrieved)

    scene_facts = extract_facts(scene)

    canon_facts = []
    canon_texts = []

    for item in retrieved:
        text = item.get("text")

        if isinstance(text, str) and text.strip():
            canon_texts.append(text)
            canon_facts.extend(extract_facts(text))

    aliases = _extract_entity_aliases(canon_texts)

    scene_facts = _resolve_entity_aliases(scene_facts, aliases)
    canon_facts = _resolve_entity_aliases(canon_facts, aliases)

    scene_entities = {
        _normalize(fact.get("subject"))
        for fact in scene_facts
        if _normalize(fact.get("subject")) is not None
    }

    canon_entities = {
        _normalize(fact.get("subject"))
        for fact in canon_facts
        if _normalize(fact.get("subject")) is not None
    }

    if scene_entities and canon_entities:
        matching_entities = scene_entities & canon_entities

        entity_match = (
            len(matching_entities) / len(scene_entities)
        )
    else:
        entity_match = None

    matching_pairs = _get_matching_pairs(
        scene_facts,
        canon_facts,
    )

    # Comparación de atributos y valores.
    attribute_comparisons = [
        (scene_fact, canon_fact)
        for scene_fact, canon_fact in matching_pairs
        if scene_fact.get("attribute") is not None
        and canon_fact.get("attribute") is not None
    ]

    if attribute_comparisons:
        attribute_match = int(
            any(
                scene_fact["attribute"] == canon_fact["attribute"]
                for scene_fact, canon_fact in attribute_comparisons
            )
        )
    else:
        attribute_match = None

    value_comparisons = [
        (scene_fact, canon_fact)
        for scene_fact, canon_fact in attribute_comparisons
        if scene_fact.get("attribute") == canon_fact.get("attribute")
        and scene_fact.get("value") is not None
        and canon_fact.get("value") is not None
    ]

    similarities = []
    life_temporal_results = []

    for scene_fact, canon_fact in value_comparisons:
        if scene_fact["attribute"] == "estado_vital":
            similarity, life_conflict = _get_life_state_comparison(
                scene_fact,
                canon_fact,
            )

            if similarity is not None:
                similarities.append(similarity)

            if life_conflict is not None:
                life_temporal_results.append(life_conflict)

        else:
            similarities.append(
                _get_value_similarity(
                    scene_fact["attribute"],
                    scene_fact["value"],
                    canon_fact["value"],
                )
            )

    value_similarity = (
        sum(similarities) / len(similarities)
        if similarities
        else None
    )


    # Conflicto temporal: se emparejan hechos por sujeto
    # y predicado, independientemente del objeto.
    temporal_pairs = _get_temporal_pairs(
        scene_facts,
        canon_facts,
    )

    if temporal_pairs:
        weekday_comparisons = [
            (
                _get_explicit_weekday(
                    scene_fact.get("temporal_expression")
                ),
                _get_explicit_weekday(
                    canon_fact.get("temporal_expression")
                ),
            )
            for scene_fact, canon_fact in temporal_pairs
        ]

        comparable_weekdays = [
            (scene_day, canon_day)
            for scene_day, canon_day in weekday_comparisons
            if scene_day is not None and canon_day is not None
        ]

        if any(
            scene_day != canon_day
            for scene_day, canon_day in comparable_weekdays
        ):
            temporal_conflict = 1
        elif comparable_weekdays:
            temporal_conflict = 0
        else:
            temporal_conflict = None
    else:
        temporal_conflict = None

    # La negación general se compara cuando coinciden
    # sujeto, predicado y objeto.
    negation_comparisons = [
        (scene_fact, canon_fact)
        for scene_fact, canon_fact in matching_pairs
        if scene_fact.get("predicate") is not None
        and scene_fact.get("predicate") == canon_fact.get("predicate")
        and _normalize(scene_fact.get("object"))
        == _normalize(canon_fact.get("object"))
    ]

    if negation_comparisons:
        negation_conflict = int(
            any(
                scene_fact["negated"] != canon_fact["negated"]
                for scene_fact, canon_fact in negation_comparisons
            )
        )
    else:
        negation_conflict = None

    # Añadir la comparación específica de acompañamiento.
    accompaniment_conflict = _get_accompaniment_conflict(
        scene_facts,
        canon_facts,
    )

    if accompaniment_conflict is not None:
        if negation_conflict is None:
            negation_conflict = accompaniment_conflict
        else:
            negation_conflict = max(
                negation_conflict,
                accompaniment_conflict,
            )

    if life_temporal_results:
        results = life_temporal_results.copy()

        if temporal_conflict is not None:
            results.append(temporal_conflict)

        temporal_conflict = max(results)

    return {
        "entity_match": entity_match,
        "attribute_match": attribute_match,
        "value_similarity": value_similarity,
        "temporal_conflict": temporal_conflict,
        "negation_conflict": negation_conflict,
        **features,
    }
