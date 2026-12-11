
import json

from storykeeper.agent import ContinuityAgent


class FakeIndexer:
    """Simula la recuperación de fragmentos desde Qdrant."""

    def search(self, scene, top_k):
        return [
            {
                "text": (
                    "Elena llegó a Valdemora. "
                    "Llevaba una mochila azul."
                ),
                "chapter": "01_llegada.md",
                "chunk_index": 0,
                "distance": 0.1,
            }
        ]


class FakeClient:
    """Simula las respuestas del modelo de lenguaje."""

    def __init__(self, response):
        self.response = response

    def generate(self, prompt, options=None):
        return self.response


def create_agent_response(
    resultado="posible_incoherencia",
    quote="Llevaba una mochila azul.",
    description="Color de la mochila",
):
    """Genera una respuesta JSON de ejemplo."""

    return json.dumps({
        "resultado": resultado,
        "resumen": "La mochila tiene un color diferente.",
        "informacion_canon": [
            "Elena llevaba una mochila azul."
        ],
        "problemas": [
            {
                "descripcion": "Color de la mochila",
                "explicacion": "El canon indica que era azul."
            }
        ],
        "evidencias": [
            {
                "chapter": "01_llegada.md",
                "chunk_index": 0,
                "quote": quote,
                "description": description,
            }
        ],
        "informacion_adicional": [],
    })


def test_agent_valid_json():
    """El agente debe procesar correctamente un JSON válido."""

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(create_agent_response()),
    )

    report, retrieved = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "RESULTADO GENERAL: posible_incoherencia" in report
    assert "[VERIFICADA]" in report
    assert "Llevaba una mochila azul." in report
    assert len(retrieved) == 1


def test_agent_invalid_json():
    """El agente debe gestionar una respuesta JSON incorrecta."""

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient("Esto no es un JSON válido"),
    )

    report, retrieved = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "No se ha podido interpretar" in report
    assert len(retrieved) == 1


def test_agent_invalid_result():
    """El agente debe rechazar resultados no permitidos."""

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(
            create_agent_response(
                resultado="contradicción_confirmada"
            )
        ),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "resultado no válido" in report


def test_agent_unverified_evidence():
    """El agente debe marcar como no verificada una cita inventada."""

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(
            create_agent_response(
                quote="Llevaba una mochila roja."
            )
        ),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "[NO VERIFICADA]" in report
    assert "no aparece en el fragmento original" in report


def test_agent_shortens_evidence():
    """El agente debe conservar una cita breve y verificada."""

    long_quote = (
        "Elena llegó a Valdemora. "
        "Llevaba una mochila azul."
    )

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(
            create_agent_response(
                quote=long_quote
            )
        ),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "[VERIFICADA]" in report
    assert 'Cita: "Llevaba una mochila azul."' in report
