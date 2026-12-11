import re
from typing import Any


SYNONYMS = {
    "apareció": "llegar",
    "aparecieron": "llegar",
    "llegó": "llegar",
    "llegaron": "llegar",
    "llevaba": "llevar",
    "llevaban": "llevar",
    "guardó": "conservar",
    "guardaba": "conservar",
    "conservaba": "conservar",
    "conserva": "conservar",
    "empezó": "comenzar",
    "comenzó": "comenzar",
    "comenzaba": "comenzar",
    "murió": "morir",
    "muerto": "morir",
    "muerta": "morir",
    "falleció": "morir",
    "pertenecía": "poseer",
    "perteneció": "poseer",
    "pertenece": "poseer",
    "tiene": "poseer",
    "tienen": "poseer",
    "tenía": "poseer",
    "tenían": "poseer",
    "tuvo": "poseer",
    "tuvieron": "poseer",
}

ATTRIBUTE_PATTERNS = {
    "color": [
        "azul", "rojo", "roja", "verde", "negro", "negra",
        "blanco", "blanca", "celeste", "amarillo", "amarilla",
    ],
    "material": [
        "hierro", "metálico", "metálica", "madera", "acero",
    ],
}

OBJECTS = [
    "mochila",
    "llave",
    "cuaderno",
    "brújula",
]

RELATIONS = {
    "amigo": "amistad",
    "amiga": "amistad",
    "hermano": "parentesco",
    "hermana": "parentesco",
}

NEGATIONS = [
    "no",
    "nunca",
    "ningún",
    "ninguna",
    "sin",
]

TEMPORAL_PATTERNS = [
    r"\bantes\s+de\s+(?:que\s+)?[^,.!?]+",
    r"\bdespués\s+de\s+(?:que\s+)?[^,.!?]+",
    r"\bposteriormente\s+a\s+[^,.!?]+",
    r"\bpreviamente\s+a\s+[^,.!?]+",
    r"\bel lunes por la noche\b",
    r"\bel martes por la noche\b",
    r"\bel miércoles por la noche\b",
    r"\bel jueves por la noche\b",
    r"\bel viernes por la noche\b",
    r"\bel sábado por la noche\b",
    r"\bel domingo por la noche\b",
    r"\bel lunes por la tarde\b",
    r"\bel martes por la tarde\b",
    r"\bel miércoles por la tarde\b",
    r"\bel jueves por la tarde\b",
    r"\bel viernes por la tarde\b",
    r"\bel sábado por la tarde\b",
    r"\bel domingo por la tarde\b",
    r"\baquella misma noche\b",
    r"\besa misma noche\b",
    r"\bpor la noche\b",
    r"\bpor la mañana\b",
    r"\bpor la tarde\b",
    r"\bal anochecer\b",
    r"\bde madrugada\b",
]


def normalize_word(word: str) -> str:
    """Normaliza una palabra mediante el diccionario de sinónimos."""
    word = word.lower().strip(".,;:!?")
    return SYNONYMS.get(word, word)


def detect_negation(text: str) -> bool:
    """Detecta indicadores explícitos de negación."""
    normalized = text.lower()

    return any(
        re.search(rf"\b{re.escape(word)}\b", normalized)
        for word in NEGATIONS
    )


def extract_attribute(
    text: str,
) -> tuple[str | None, str | None]:
    """Identifica un atributo conocido y su valor."""
    normalized = text.lower()

    for attribute, values in ATTRIBUTE_PATTERNS.items():
        for value in values:
            if re.search(rf"\b{re.escape(value)}\b", normalized):
                return attribute, value

    return None, None


def extract_object(text: str) -> str | None:
    """Identifica objetos conocidos en el texto."""
    normalized = text.lower()

    for obj in OBJECTS:
        if re.search(rf"\b{re.escape(obj)}\b", normalized):
            return obj

    return None



def extract_object_attributes(
    text: str,
) -> list[tuple[str, str | None, str | None]]:
    """Extrae objetos conocidos y sus atributos asociados."""

    normalized = text.lower()
    results = []

    matches = []

    for obj in OBJECTS:
        for match in re.finditer(
            rf"\b{re.escape(obj)}\b",
            normalized,
        ):
            matches.append((match.start(), match.end(), obj))

    matches.sort()

    for index, (start, end, obj) in enumerate(matches):
        next_start = (
            matches[index + 1][0]
            if index + 1 < len(matches)
            else len(normalized)
        )

        segment = normalized[start:next_start]

        attribute, value = extract_attribute(segment)

        results.append((obj, attribute, value))

    return results

def extract_relation(text: str) -> str | None:
    """Identifica relaciones personales conocidas."""
    normalized = text.lower()

    for relation, category in RELATIONS.items():
        if re.search(rf"\b{re.escape(relation)}\b", normalized):
            return category

    return None


def extract_subject(text: str) -> str | None:
    """Extrae una entidad con nombre propio mediante una heurística."""

    indirect_reference = re.search(
        r"\b(?:el|la) (amigo|amiga|hermano|hermana) de "
        r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)",
        text,
        flags=re.IGNORECASE,
    )

    if indirect_reference:
        return (
            f"{indirect_reference.group(1)} "
            f"de {indirect_reference.group(2)}"
        )

    matches = re.findall(
        r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\b",
        text,
    )

    ignored = {
        "El", "La", "Los", "Las", "Un", "Una",
        "Durante", "Aquel", "Aquella",
    }

    for match in matches:
        if match not in ignored:
            return match

    # Permite reconocer sujetos no humanos conocidos.
    if re.search(r"\bla tormenta\b", text.lower()):
        return "tormenta"

    return None


def extract_temporal_expression(text: str) -> str | None:
    """Extrae expresiones temporales reconocidas."""

    normalized = text.lower()

    for pattern in TEMPORAL_PATTERNS:
        match = re.search(pattern, normalized)

        if match:
            return match.group(0)

    return None



def is_meeting_expression(text: str) -> bool:
    """Detecta expresiones de reunión que no implican acompañamiento."""

    meeting_patterns = [
        r"\bse\s+reuni[oó]\b",
        r"\bse\s+reunieron\b",
        r"\bse\s+reun[ií]a\b",
        r"\bse\s+reun[ií]an\b",
    ]

    normalized = text.lower()

    return any(
        re.search(pattern, normalized)
        for pattern in meeting_patterns
    )

def extract_companions(text: str) -> list[str]:
    """Extrae nombres de acompañantes mediante patrones conocidos."""

    pattern = re.compile(
        r"\b(?:acompañad[oa]s?\s+por|con)\s+"
        r"(.+?)(?=[.!?;]|$)",
        re.IGNORECASE,
    )

    companions = []

    for match in pattern.finditer(text):
        names = re.findall(
            r"[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+",
            match.group(1),
        )

        for name in names:
            if name not in companions:
                companions.append(name)

    return companions


def split_coordinated_actions(text: str) -> list[str]:
    """Separa acciones coordinadas cuando aparece un nuevo sujeto explícito."""

    pattern = re.compile(
        r"\s+y\s+"
        r"(?=[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\s+)"
        r"(?=[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\s+"
        r"(?:llegó|llegaron|llega|llegan|"
        r"llevaba|llevaban|lleva|llevan|"
        r"conservaba|conservaban|conserva|conservan|"
        r"tenía|tenían|tiene|tienen|"
        r"comenzó|comenzaron|comienza|comienzan|"
        r"murió|murieron|muere|mueren)\b)",
    )

    return [
        part.strip()
        for part in pattern.split(text)
        if part.strip()
    ]



def extract_predicate(text: str) -> str | None:
    """Reconoce predicados simples y tiempos verbales compuestos."""

    known_predicates = {
        "llegar",
        "llevar",
        "conservar",
        "comenzar",
        "morir",
        "poseer",
    }

    participles = {
        "comenzado": "comenzar",
        "empezado": "comenzar",
        "llegado": "llegar",
        "aparecido": "llegar",
        "fallecido": "morir",
        "muerto": "morir",
        "conservado": "conservar",
        "guardado": "conservar",
        "llevado": "llevar",
        "tenido": "poseer",
    }

    auxiliaries = {
        "he", "has", "ha", "hemos", "hab\u00e9is", "han",
        "hab\u00eda", "hab\u00edas", "hab\u00edamos",
        "hab\u00edais", "hab\u00edan",
        "hube", "hubiste", "hubo", "hubimos",
        "hubisteis", "hubieron",
        "habr\u00e9", "habr\u00e1s", "habr\u00e1",
        "habremos", "habr\u00e9is", "habr\u00e1n",
        "habr\u00eda", "habr\u00edas", "habr\u00edamos",
        "habr\u00edais", "habr\u00edan",
        "haya", "hayas", "hayamos", "hay\u00e1is", "hayan",
        "hubiera", "hubieras", "hubi\u00e9ramos",
        "hubierais", "hubieran",
    }

    words = re.findall(r"\b\w+\b", text.lower())

    for index, word in enumerate(words):
        if word in auxiliaries and index + 1 < len(words):
            participle = words[index + 1]

            if participle in participles:
                return participles[participle]

        normalized = normalize_word(word)

        if normalized in known_predicates:
            return normalized

    return None



def extract_life_state(text: str) -> str | None:
    """Reconoce estados vitales expresados explicitamente."""

    normalized = text.lower()

    patterns = [
        (
            r"\bno\s+(?:estaba|estaban|est\u00e1|est\u00e1n|"
            r"segu\u00eda|segu\u00edan)\s+muert[oa]s?\b",
            "vivo",
        ),
        (
            r"\b(?:estaba|estaban|est\u00e1|est\u00e1n|"
            r"segu\u00eda|segu\u00edan|continuaba|continuaban)\s+"
            r"(?:viv[oa]s?|con\s+vida)\b",
            "vivo",
        ),
        (
            r"\b(?:estaba|estaban|est\u00e1|est\u00e1n|"
            r"segu\u00eda|segu\u00edan)\s+muert[oa]s?\b",
            "muerto",
        ),
    ]

    for pattern, state in patterns:
        match = re.search(pattern, normalized)

        if match:
            prefix = normalized[:match.start()]

            if re.search(r"\b(?:no|nunca)\s*$", prefix):
                return None

            return state

    if (
        extract_predicate(text) == "morir"
        and not detect_negation(text)
    ):
        return "muerto"

    return None


def extract_facts(text: str) -> list[dict[str, Any]]:
    """
    Extrae hechos básicos de un texto.

    Cada hecho contiene sujeto, predicado, objeto, relación,
    atributo, valor, expresión temporal y polaridad.
    """

    facts = []

    sentences = []

    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        sentences.extend(split_coordinated_actions(sentence))

    for sentence in sentences:
        if not sentence:
            continue

        subject = extract_subject(sentence)
        object_attributes = extract_object_attributes(sentence)
        obj = extract_object(sentence)
        attribute, value = extract_attribute(sentence)
        relation = extract_relation(sentence)
        temporal_expression = extract_temporal_expression(sentence)

        predicate = extract_predicate(sentence)

        # Detecta acciones de transporte integradas
        # en construcciones de llegada.
        embedded_carrying = re.search(
            r"\blleg(?:ó|aron|aba|aban)\s+(llevando|sin)\b",
            sentence.lower(),
        )

        carrying_negated = (
            embedded_carrying is not None
            and embedded_carrying.group(1) == "sin"
        )

        if embedded_carrying:
            # El objeto pertenece a la acción de llevar,
            # no a la acción principal de llegar.
            obj = None

        # La posesión se expresa mediante el objeto como sujeto
        # gramatical y el propietario como objeto.
        if predicate == "poseer":
            owner = re.search(
                r"\bpertenec(?:ía|ió|e)\s+a\s+"
                r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)",
                sentence,
            )

            if owner:
                subject = owner.group(1)
                predicate = "poseer"

        # Extrae los acompañantes de la persona que llega.
        companion_text = re.sub(
            r"\bcon\s+vida\b",
            "",
            sentence,
            flags=re.IGNORECASE,
        )

        companions = (
            []
            if is_meeting_expression(sentence)
            else extract_companions(companion_text)
        )

        # Reconocer construcciones donde el acompañante
        # aparece como sujeto gramatical.
        reverse_accompaniment = re.search(
            r"\b([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)\s+"
            r"acompañ(?:ó|a|aba|aron)\s+a\s+"
            r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)\b",
            sentence,
        )

        if reverse_accompaniment:
            companion = reverse_accompaniment.group(1)
            accompanied = reverse_accompaniment.group(2)

            facts.append({
                "subject": accompanied,
                "predicate": "acompañar",
                "object": companion,
                "relation": "acompañamiento",
                "attribute": None,
                "value": None,
                "temporal_expression": None,
                "negated": detect_negation(sentence),
                "source_text": sentence,
            })

            continue

        # Verbos que expresan desplazamiento o regreso.
        movement_verbs = (
            r"(?:lleg(?:ó|aron|aba|aban|a|an)|"
            r"regres(?:ó|aron|aba|aban|a|an)|"
            r"volvi(?:ó|eron|a|an)|"
            r"retorn(?:ó|aron|aba|aban|a|an))"
        )

        solo_match = re.search(
            rf"\b(?:no\s+)?{movement_verbs}\s+sol[oa]s?\b",
            sentence.lower(),
        )

        unaccompanied_match = re.search(
            rf"\b{movement_verbs}\b.*\bsin\s+compañía\b",
            sentence.lower(),
        )

        arrives_alone = (
            (
                solo_match is not None
                and not re.search(
                    r"\bno\s+",
                    solo_match.group(0),
                )
            )
            or unaccompanied_match is not None
        )

        # Detectar la negación de un acompañamiento concreto.
        negative_accompaniment = re.search(
            r"\bno\s+lleg(?:ó|aron|aba|aban)\s+"
            r"(?:acompañad[oa]s?\s+por|con)\b",
            sentence.lower(),
        )

        if companions:
            obj = None
            relation = None

        # No descartamos hechos que describan fenómenos
        # o circunstancias temporales sin objetos conocidos.
        if not any((
            subject,
            obj,
            attribute,
            relation,
            temporal_expression,
        )):
            continue

        sentence_negated = (
            False
            if (
                embedded_carrying
                or solo_match
                or unaccompanied_match
                or negative_accompaniment
            )
            else detect_negation(sentence)
        )

        if len(object_attributes) > 1:
            for item_object, item_attribute, item_value in object_attributes:
                facts.append({
                    "subject": subject,
                    "predicate": predicate,
                    "object": item_object,
                    "relation": relation,
                    "attribute": item_attribute,
                    "value": item_value,
                    "temporal_expression": temporal_expression,
                    "negated": sentence_negated,
                    "source_text": sentence,
                })
        else:
            facts.append({
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "relation": relation,
                "attribute": attribute,
                "value": value,
                "temporal_expression": temporal_expression,
                "negated": sentence_negated,
                "source_text": sentence,
            })

        # Registrar por separado la acción subordinada de llevar.
        if embedded_carrying and obj is None:
            carrying_object = extract_object(sentence)

            if carrying_object is not None:
                facts.append({
                    "subject": subject,
                    "predicate": "llevar",
                    "object": carrying_object,
                    "relation": None,
                    "attribute": None,
                    "value": None,
                    "temporal_expression": None,
                    "negated": carrying_negated,
                    "source_text": sentence,
                })

        # Registrar cada acompañante como un hecho independiente.
        for companion in companions:
            facts.append({
                "subject": subject,
                "predicate": "acompañar",
                "object": companion,
                "relation": "acompañamiento",
                "attribute": None,
                "value": None,
                "temporal_expression": None,
                "negated": negative_accompaniment is not None,
                "source_text": sentence,
            })

        # Registrar explícitamente el estado de soledad.
        if solo_match or unaccompanied_match:
            facts.append({
                "subject": subject,
                "predicate": "acompañar",
                "object": None,
                "relation": "acompañamiento",
                "attribute": None,
                "value": None,
                "temporal_expression": None,
                "negated": arrives_alone,
                "source_text": sentence,
            })

        life_state = extract_life_state(sentence)

        if subject is not None and life_state is not None:
            facts.append({
                "subject": subject,
                "predicate": "estado",
                "object": None,
                "relation": None,
                "attribute": "estado_vital",
                "value": life_state,
                "temporal_expression": temporal_expression,
                "negated": False,
                "source_text": sentence,
            })

    return facts
