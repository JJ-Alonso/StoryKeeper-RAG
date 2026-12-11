
from storykeeper.validator import validate_evidence


def test_valid_evidence():
    """Una cita literal de un fragmento recuperado debe ser válida."""

    retrieved = [
        {
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "text": "Elena llegó con una mochila azul y un cuaderno negro.",
        }
    ]

    evidence = [
        {
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "quote": "una mochila azul",
        }
    ]

    result = validate_evidence(evidence, retrieved)

    assert result[0]["valid"] is True


def test_invalid_quote():
    """Una cita que no aparece en el fragmento debe ser inválida."""

    retrieved = [
        {
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "text": "Elena llegó con una mochila azul.",
        }
    ]

    evidence = [
        {
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "quote": "una mochila roja",
        }
    ]

    result = validate_evidence(evidence, retrieved)

    assert result[0]["valid"] is False


def test_fragment_not_retrieved():
    """No se puede citar un fragmento que no fue recuperado."""

    retrieved = [
        {
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "text": "Elena llegó a Valdemora.",
        }
    ]

    evidence = [
        {
            "chapter": "02_tormenta.md",
            "chunk_index": 1,
            "quote": "Martín encontró una llave.",
        }
    ]

    result = validate_evidence(evidence, retrieved)

    assert result[0]["valid"] is False


def test_empty_quote():
    """Una cita vacía debe ser inválida."""

    retrieved = [
        {
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "text": "Elena llegó a Valdemora.",
        }
    ]

    evidence = [
        {
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "quote": "",
        }
    ]

    result = validate_evidence(evidence, retrieved)

    assert result[0]["valid"] is False

def test_shorten_quote():
    """Una cita larga debe reducirse a las oraciones relevantes."""

    from storykeeper.validator import shorten_quote

    source = (
        "Elena llegó a Valdemora al caer la tarde. "
        "La estación estaba casi vacía y una tormenta se acercaba "
        "desde las montañas. "
        "Llevaba una mochila azul, un cuaderno negro y una pequeña "
        "brújula que había pertenecido a su abuelo."
    )

    quote = source

    result = shorten_quote(quote, source)

    assert result == (
        "Elena llegó a Valdemora al caer la tarde. "
        "La estación estaba casi vacía y una tormenta se acercaba "
        "desde las montañas. "
        "Llevaba una mochila azul, un cuaderno negro y una pequeña "
        "brújula que había pertenecido a su abuelo."
    )

def test_shorten_quote_by_problem():
    """La cita debe reducirse a la oración relacionada con el problema."""

    from storykeeper.validator import validate_evidence

    source = (
        "Elena llegó a Valdemora al caer la tarde. "
        "La estación estaba casi vacía y una tormenta se acercaba "
        "desde las montañas. "
        "Llevaba una mochila azul, un cuaderno negro y una pequeña "
        "brújula que había pertenecido a su abuelo."
    )

    retrieved = [
        {
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "text": source,
        }
    ]

    evidence = [
        {
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "quote": source,
            "description": "Color de la mochila",
        }
    ]

    result = validate_evidence(evidence, retrieved)

    assert result[0]["valid"] is True
    assert result[0]["quote"] == (
        "Llevaba una mochila azul, un cuaderno negro y una pequeña "
        "brújula que había pertenecido a su abuelo."
    )
