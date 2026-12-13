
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

    def generate(
        self,
        prompt,
        options=None,
        response_schema=None,
        system=None,
    ):
        self.prompt = prompt
        self.options = options
        self.system = system
        self.response_schema = response_schema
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


def test_agent_adjusts_inconsistent_coherent_diagnosis():
    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(
            create_agent_response(resultado="coherente")
        ),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "RESULTADO GENERAL: evidencia_insuficiente" in report
    assert "RESULTADO ORIGINAL DEL MODELO: coherente" in report
    assert "ADVERTENCIAS DE CONSISTENCIA:" in report
    assert "[VERIFICADA]" in report


def test_agent_adjusts_diagnosis_without_verified_evidence():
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

    assert "RESULTADO GENERAL: evidencia_insuficiente" in report
    assert (
        "RESULTADO ORIGINAL DEL MODELO: posible_incoherencia"
        in report
    )
    assert "[NO VERIFICADA]" in report


def test_agent_does_not_claim_coherence_without_evidence():
    response = json.loads(
        create_agent_response(resultado="coherente")
    )

    response["problemas"] = []
    response["evidencias"] = []

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(json.dumps(response)),
    )

    report, _ = agent.review_scene(
        "Elena miraba el horizonte."
    )

    assert "RESULTADO GENERAL: evidencia_insuficiente" in report


def test_agent_rejects_non_string_result():
    response = json.loads(create_agent_response())
    response["resultado"] = ["coherente"]

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(json.dumps(response)),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "resultado no" in report


def test_agent_rejects_malformed_problems():
    response = json.loads(create_agent_response())
    response["problemas"] = ["Invalid problem"]

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(json.dumps(response)),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "formato de los problemas" in report


def test_agent_rules_work_without_ml_classifier():
    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(create_agent_response()),
        classifier=None,
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "COMPROBACION LINGUISTICA:" in report
    assert "Discrepancia en el valor de un atributo." in report
    assert "EVALUACION AUXILIAR ML:" not in report


def test_agent_rules_abstain_without_comparable_information():
    response = json.loads(
        create_agent_response(
            resultado="evidencia_insuficiente"
        )
    )

    response["problemas"] = []
    response["evidencias"] = []

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(json.dumps(response)),
    )

    report, _ = agent.review_scene(
        "Elena miraba el horizonte."
    )

    assert "COMPROBACION LINGUISTICA:" in report
    assert "- No hay caracteristicas comparables." in report


class FakeCompatibleClassifier:
    def assess(self, scene, retrieved):
        return {
            "status": "compatible",
            "model": "logistic_regression",
            "prediction": 0,
            "score": 0.4041,
            "reason": "Simulated prediction",
            "features": {
                "value_similarity": 0.0,
                "temporal_conflict": None,
                "negation_conflict": 0.0,
            },
        }


def test_agent_reports_disagreement_between_rules_and_ml():
    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(create_agent_response()),
        classifier=FakeCompatibleClassifier(),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "RESULTADO GENERAL: posible_incoherencia" in report
    assert "COMPROBACION LINGUISTICA:" in report
    assert "EVALUACION AUXILIAR ML:" in report
    assert "- Estado: compatible" in report
    assert "Puntuacion de incoherencia: 0.4041" in report
    assert (
        "las reglas linguisticas y el clasificador ML discrepan"
        in report
    )


class FakeFailingClassifier:
    def assess(self, scene, retrieved):
        raise RuntimeError("Simulated ML failure")


def test_agent_preserves_report_when_ml_fails():
    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(create_agent_response()),
        classifier=FakeFailingClassifier(),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "RESULTADO GENERAL: posible_incoherencia" in report
    assert "[VERIFICADA]" in report
    assert "COMPROBACION LINGUISTICA:" in report
    assert "- Estado: no_disponible" in report
    assert "Simulated ML failure" in report


def test_agent_reports_narrative_and_rule_disagreement():
    response = json.loads(
        create_agent_response(resultado="coherente")
    )

    response["problemas"] = []
    response["resumen"] = "No conflicts detected."

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(json.dumps(response)),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "RESULTADO GENERAL: coherente" in report
    assert (
        "las reglas linguisticas discrepan del diagnostico narrativo"
        in report
    )


def test_agent_requests_structured_output():
    from storykeeper.response_schema import (
        REVIEW_RESPONSE_SCHEMA,
    )

    client = FakeClient(create_agent_response())

    agent = ContinuityAgent(
        FakeIndexer(),
        client,
    )

    agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert client.response_schema == REVIEW_RESPONSE_SCHEMA


def test_agent_preserves_auxiliary_analysis_with_invalid_json():
    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient("Invalid JSON"),
        classifier=FakeCompatibleClassifier(),
    )

    report, retrieved = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "RESULTADO GENERAL: evidencia_insuficiente" in report
    assert "ESTADO DEL ANALISIS NARRATIVO: no_disponible" in report
    assert "COMPROBACION LINGUISTICA:" in report
    assert "Discrepancia en el valor de un atributo." in report
    assert "EVALUACION AUXILIAR ML:" in report
    assert "las reglas linguisticas y el clasificador ML discrepan" in report
    assert "[VERIFICADA]" not in report
    assert len(retrieved) == 1


def test_agent_handles_invalid_canon_array():
    response = '''
    {
        "resultado": "posible_incoherencia",
        "informacion_canon": [
            "quote": "Llevaba una mochila azul."
        ]
    }
    '''

    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(response),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "RESULTADO GENERAL: evidencia_insuficiente" in report
    assert "No se ha podido interpretar" in report
    assert "Discrepancia en el valor de un atributo." in report


def test_agent_preserves_rules_with_invalid_structure():
    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient('{"resultado": "coherente"}'),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "RESULTADO GENERAL: evidencia_insuficiente" in report
    assert "COMPROBACION LINGUISTICA:" in report
    assert "Discrepancia en el valor de un atributo." in report


class FakeFailingClient:
    def generate(self, *args, **kwargs):
        raise RuntimeError("Simulated generation failure")


def test_agent_preserves_auxiliary_analysis_with_generation_failure():
    agent = ContinuityAgent(
        FakeIndexer(),
        FakeFailingClient(),
        classifier=FakeCompatibleClassifier(),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert "RESULTADO GENERAL: evidencia_insuficiente" in report
    assert "Simulated generation failure" in report
    assert "COMPROBACION LINGUISTICA:" in report
    assert "EVALUACION AUXILIAR ML:" in report


def test_agent_warns_when_narrative_conflicts_with_compatible_rules():
    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(create_agent_response()),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila azul."
    )

    assert "RESULTADO GENERAL: posible_incoherencia" in report
    assert "sin_discrepancias_detectadas" in report
    assert "las reglas linguisticas discrepan del diagnostico narrativo" in report


def test_agent_warns_when_narrative_conflict_is_not_comparable():
    agent = ContinuityAgent(
        FakeIndexer(),
        FakeClient(create_agent_response()),
    )

    report, _ = agent.review_scene(
        "Elena miraba el horizonte."
    )

    assert "RESULTADO GENERAL: posible_incoherencia" in report
    assert "No hay caracteristicas comparables." in report
    assert "las reglas no disponen de informacion comparable" in report


def test_agent_retrieves_context_only_once():
    class CountingIndexer(FakeIndexer):
        def __init__(self):
            self.calls = 0

        def search(self, scene, top_k):
            self.calls += 1
            return super().search(scene, top_k)

    indexer = CountingIndexer()

    agent = ContinuityAgent(
        indexer,
        FakeFailingClient(),
        classifier=FakeCompatibleClassifier(),
    )

    report, _ = agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert indexer.calls == 1
    assert "COMPROBACION LINGUISTICA:" in report
    assert "EVALUACION AUXILIAR ML:" in report


def test_agent_uses_independent_system_prompt():
    client = FakeClient(create_agent_response())

    agent = ContinuityAgent(
        FakeIndexer(),
        client,
    )

    agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert isinstance(client.system, str)
    assert "Eres StoryKeeper" in client.system
    assert "CRITERIOS DE DECISION" in client.system
    assert "EJEMPLOS CONCEPTUALES" in client.system
    assert "Eres StoryKeeper" not in client.prompt


def test_agent_separates_scene_and_retrieved_context():
    client = FakeClient(create_agent_response())

    agent = ContinuityAgent(
        FakeIndexer(),
        client,
    )

    scene = "Elena llevaba una mochila roja."

    agent.review_scene(scene)

    assert "CANON RECUPERADO:" in client.prompt
    assert "ESCENA:" in client.prompt
    assert "Llevaba una mochila azul." in client.prompt
    assert scene in client.prompt
    assert scene not in client.system
    assert "Llevaba una mochila azul." not in client.system


def test_agent_uses_fixed_generation_parameters():
    client = FakeClient(create_agent_response())

    agent = ContinuityAgent(
        FakeIndexer(),
        client,
    )

    agent.review_scene(
        "Elena llevaba una mochila roja."
    )

    assert client.options == {
        "temperature": 0,
        "seed": 42,
        "num_predict": 1000,
    }
