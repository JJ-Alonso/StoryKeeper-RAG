from storykeeper.fact_extractor import (
    extract_facts,
    extract_attribute,
    extract_object,
    extract_relation,
    detect_negation,
    normalize_word,
)


def test_extract_color_attribute():
    attribute, value = extract_attribute(
        "Elena llevaba una mochila azul."
    )

    assert attribute == "color"
    assert value == "azul"


def test_extract_material_attribute():
    attribute, value = extract_attribute(
        "Martín conservaba una llave de hierro."
    )

    assert attribute == "material"
    assert value == "hierro"


def test_extract_known_object():
    assert extract_object(
        "Elena llevaba un cuaderno negro."
    ) == "cuaderno"


def test_extract_personal_relation():
    assert extract_relation(
        "Martín es amigo de Elena."
    ) == "amistad"


def test_detect_negation():
    assert detect_negation(
        "Elena no llevaba una brújula."
    ) is True


def test_detect_absence_of_negation():
    assert detect_negation(
        "Elena llevaba una brújula."
    ) is False


def test_normalize_synonym():
    assert normalize_word("apareció") == "llegar"


def test_extract_complete_fact():
    facts = extract_facts(
        "Elena llevaba una mochila azul."
    )

    assert len(facts) == 1
    assert facts[0]["subject"] == "Elena"
    assert facts[0]["object"] == "mochila"
    assert facts[0]["attribute"] == "color"
    assert facts[0]["value"] == "azul"
    assert facts[0]["negated"] is False

def test_extract_possession():
    facts = extract_facts(
        "El cuaderno negro pertenecía a Martín."
    )

    assert len(facts) == 1
    assert facts[0]["subject"] == "Martín"
    assert facts[0]["predicate"] == "poseer"
    assert facts[0]["object"] == "cuaderno"
    assert facts[0]["attribute"] == "color"
    assert facts[0]["value"] == "negro"


def test_extract_indirect_personal_reference():
    facts = extract_facts(
        "El amigo de Elena apareció en la estación."
    )

    assert len(facts) == 1
    assert facts[0]["subject"] == "amigo de Elena"
    assert facts[0]["predicate"] == "llegar"
    assert facts[0]["relation"] == "amistad"


def test_extract_accompaniment():
    facts = extract_facts(
        "Elena lleg" + chr(243) + " acompa" + chr(241) + "ada por Mart" + chr(237) + "n."
    )

    assert len(facts) == 2

    arrival = next(
        fact for fact in facts
        if fact["predicate"] == "llegar"
    )

    accompaniment = next(
        fact for fact in facts
        if fact["predicate"] == "acompañar"
    )

    assert arrival["subject"] == "Elena"
    assert arrival["object"] is None

    assert accompaniment["subject"] == "Elena"
    assert accompaniment["object"] == "Mart" + chr(237) + "n"
    assert accompaniment["relation"] == "acompañamiento"
    assert accompaniment["negated"] is False
def test_extract_temporal_expression():
    facts = extract_facts(
        "La tormenta comenzó el lunes por la noche."
    )

    assert len(facts) == 1
    assert facts[0]["subject"] == "tormenta"
    assert facts[0]["predicate"] == "comenzar"
    assert facts[0]["temporal_expression"] == "el lunes por la noche"

def test_extract_facts_detects_arrival_alone():
    facts = extract_facts("Elena llegó sola.")

    accompaniment = [
        fact for fact in facts
        if fact["predicate"] == "acompañar"
    ]

    assert len(accompaniment) == 1
    assert accompaniment[0]["object"] is None
    assert accompaniment[0]["negated"] is True


def test_extract_facts_detects_multiple_companions():
    facts = extract_facts(
        "Elena llegó con Martín y Laura."
    )

    companions = {
        fact["object"]
        for fact in facts
        if fact["predicate"] == "acompañar"
    }

    assert companions == {"Martín", "Laura"}


def test_extract_facts_negates_alone_condition():
    facts = extract_facts("Elena no llegó sola.")

    arrival = next(
        fact for fact in facts
        if fact["predicate"] == "llegar"
    )

    accompaniment = next(
        fact for fact in facts
        if fact["predicate"] == "acompañar"
    )

    assert arrival["negated"] is False
    assert accompaniment["negated"] is False


def test_extract_facts_negates_specific_companion():
    facts = extract_facts(
        "Elena no llegó acompañada por Martín."
    )

    arrival = next(
        fact for fact in facts
        if fact["predicate"] == "llegar"
    )

    accompaniment = next(
        fact for fact in facts
        if fact["predicate"] == "acompañar"
    )

    assert arrival["negated"] is False
    assert accompaniment["object"] == "Mart" + chr(237) + "n"
    assert accompaniment["negated"] is True

def test_extract_possession_with_tener():
    facts = extract_facts(
        "Elena tiene un cuaderno negro."
    )

    assert len(facts) == 1
    assert facts[0]["subject"] == "Elena"
    assert facts[0]["predicate"] == "poseer"
    assert facts[0]["object"] == "cuaderno"
    assert facts[0]["attribute"] == "color"
    assert facts[0]["value"] == "negro"


def test_extract_multiple_objects_with_attributes():
    facts = extract_facts(
        "Elena llevaba una mochila roja y un cuaderno negro."
    )

    extracted = {
        (fact["object"], fact["attribute"], fact["value"])
        for fact in facts
    }

    assert extracted == {
        ("mochila", "color", "roja"),
        ("cuaderno", "color", "negro"),
    }


def test_meeting_is_not_accompaniment():
    facts = extract_facts(
        "Elena se reunio con su amigo Martin."
    )

    accompaniment_facts = [
        fact for fact in facts
        if fact["predicate"] == "acompañar"
    ]

    assert accompaniment_facts == []

def test_extract_facts_separates_coordinated_actions_with_different_subjects():
    facts = extract_facts(
        "Elena llegó a Valdemora y Martín conservaba la llave de hierro."
    )

    arrival = next(
        fact for fact in facts
        if fact["predicate"] == "llegar"
    )

    possession = next(
        fact for fact in facts
        if fact["predicate"] == "conservar"
    )

    assert arrival["subject"] == "Elena"

    assert possession["subject"] == "Martín"
    assert possession["object"] == "llave"
    assert possession["attribute"] == "material"
    assert possession["value"] == "hierro"

def test_extract_accompaniment_from_accompanying_subject():
    facts = extract_facts(
        "Martín acompañó a Elena hasta la estación."
    )

    accompaniment = next(
        fact for fact in facts
        if fact["predicate"] == "acompañar"
    )

    assert accompaniment["subject"] == "Elena"
    assert accompaniment["object"] == "Martín"
    assert accompaniment["relation"] == "acompañamiento"
    assert accompaniment["negated"] is False

def test_extract_facts_detects_returning_alone():
    facts = extract_facts("Elena regresó sola.")

    accompaniment = [
        fact for fact in facts
        if fact["predicate"] == "acompañar"
    ]

    assert len(accompaniment) == 1
    assert accompaniment[0]["subject"] == "Elena"
    assert accompaniment[0]["object"] is None
    assert accompaniment[0]["negated"] is True

def test_extract_facts_detects_negated_returning_alone():
    facts = extract_facts("Elena no regresó sola.")

    accompaniment = [
        fact for fact in facts
        if fact["predicate"] == "acompañar"
    ]

    assert len(accompaniment) == 1
    assert accompaniment[0]["subject"] == "Elena"
    assert accompaniment[0]["object"] is None
    assert accompaniment[0]["negated"] is False


def test_extract_facts_detects_returning_alone_after_meeting():
    facts = extract_facts(
        "Elena se reunió con Martín y después regresó sola."
    )

    accompaniment = [
        fact for fact in facts
        if fact["predicate"] == "acompañar"
    ]

    assert len(accompaniment) == 1
    assert accompaniment[0]["subject"] == "Elena"
    assert accompaniment[0]["object"] is None
    assert accompaniment[0]["negated"] is True


def test_extract_facts_detects_temporal_relation_before_event():
    facts = extract_facts(
        "Martín ya había muerto antes de llegar a Valdemora."
    )

    death = next(
        fact for fact in facts
        if fact["predicate"] == "morir"
    )

    assert death["subject"] == "Martín"
    assert death["temporal_expression"] == (
        "antes de llegar a valdemora"
    )
