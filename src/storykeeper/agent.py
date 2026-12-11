
import json
import re

from .config import TOP_K
from .indexer import StoryIndexer
from .ollama_client import OllamaClient
from .validator import validate_evidence


class ContinuityAgent:
    """Agente que analiza escenas contrastándolas con el canon recuperado."""

    def __init__(
        self,
        indexer: StoryIndexer,
        client: OllamaClient,
        classifier=None,
    ):
        self.indexer = indexer
        self.client = client
        self.classifier = classifier

    def _append_ml_assessment(
        self,
        report: list[str],
        scene: str,
        retrieved: list[dict],
    ) -> None:
        if self.classifier is None:
            return

        report.extend([
            "",
            "EVALUACION AUXILIAR ML:",
        ])

        try:
            assessment = self.classifier.assess(
                scene,
                retrieved,
            )

            status = assessment["status"]

            report.append(
                f"- Modelo: {assessment['model']}"
            )

            report.append(
                f"- Estado: {status}"
            )

            score = assessment.get("score")

            if score is not None:
                report.append(
                    f"- Puntuacion de incoherencia: {score:.4f}"
                )

            if status == "compatible":
                report.append(
                    "- El clasificador no predice una contradiccion."
                )

            elif status == "posible_incoherencia":
                report.append(
                    "- El clasificador detecta una posible discrepancia."
                )

            elif status == "evidencia_insuficiente":
                report.append(
                    "- El clasificador se abstiene por falta de "
                    "informacion comparable."
                )

            elif status == "no_disponible":
                report.append(
                    "- El clasificador no esta disponible."
                )

            report.append(
                f"- Motivo tecnico: {assessment['reason']}"
            )

            report.append(
                "- Caracteristicas comparables:"
            )

            features = assessment.get("features", {})

            for name in (
                "value_similarity",
                "temporal_conflict",
                "negation_conflict",
            ):
                value = features.get(name)

                formatted = (
                    "no comparable"
                    if value is None
                    else str(value)
                )

                report.append(
                    f"  {name}: {formatted}"
                )

        except Exception as exc:
            report.append(
                "- Estado: no_disponible"
            )

            report.append(
                f"- Error auxiliar: {type(exc).__name__}: {exc}"
            )

        report.extend([
            "- Evaluacion experimental auxiliar.",
            "- La puntuacion no es una probabilidad calibrada.",
            "- No sustituye el diagnostico narrativo ni "
            "la validacion de evidencias.",
        ])

    def review_scene(self, scene: str) -> tuple[str, list[dict]]:
        retrieved = self.indexer.search(scene, TOP_K)

        if not retrieved:
            return (
                "No se ha encontrado información suficiente en el canon "
                "para analizar esta escena.",
                [],
            )

        context = "\n\n".join(
            f"[Capítulo: {item['chapter']} | "
            f"Fragmento: {item['chunk_index']}]\n"
            f"{item['text']}"
            for item in retrieved
        )

        prompt = f"""
Eres StoryKeeper, un asistente especializado en revisar la continuidad
de novelas y relatos extensos.

Analiza la escena y contrástala exclusivamente con el canon recuperado.

REGLAS:
- No inventes hechos, relaciones ni acontecimientos.
- Distingue entre información contextual y discrepancias reales.
- Una diferencia entre la escena y el canon puede ser una posible
  incoherencia, aunque no demuestre un error definitivo.
- No declares una contradicción si no tienes evidencia suficiente.
- Si no encuentras información relevante, utiliza
  "evidencia_insuficiente".
- Si no detectas discrepancias, utiliza "coherente".
- Si detectas alguna discrepancia respaldada por el canon,
  utiliza "posible_incoherencia".
- Cada evidencia debe proceder de un fragmento recuperado.
- Copia literalmente la cita del fragmento, sin modificarla.
- Utiliza la cita más breve posible que demuestre directamente
  la información relevante para el análisis.
- No copies el fragmento completo si basta con una oración
  o una parte de ella.
- La cita debe conservar el contexto suficiente para entender
  el hecho que respalda.
- Si varias frases son necesarias para justificar una discrepancia,
  puedes incluirlas juntas.
- No inventes números de fragmento ni nombres de capítulos.
- El campo resultado debe contener EXACTAMENTE uno de estos valores:
  "coherente", "posible_incoherencia" o "evidencia_insuficiente".
- No combines varios resultados.
- Cada evidencia debe incluir en "description" una descripción
  breve del problema concreto que respalda.

EJEMPLO DE EVIDENCIA:
Si el canon dice:
"Elena llegó al pueblo. Llevaba una mochila azul y un cuaderno negro."

Y la discrepancia es que la escena menciona una mochila roja,
la evidencia debe ser:
"quote": "Llevaba una mochila azul."

No incluyas información que no sea necesaria para demostrar
la discrepancia.

DOCUMENTACIÓN RECUPERADA:
{context}

ESCENA QUE SE QUIERE REVISAR:
{scene}

Devuelve exclusivamente un JSON con esta estructura:

{{
    "resultado": "coherente",
    "resumen": "Resumen del análisis",
    "informacion_canon": [
        "Hechos relevantes encontrados en el canon"
    ],
    "problemas": [
        {{
            "descripcion": "Discrepancia detectada",
            "explicacion": "Por qué entra en conflicto con el canon"
        }}
    ],
    "evidencias": [
        {{
            "chapter": "nombre_del_capitulo.md",
            "chunk_index": 0,
            "quote": "Cita literal del fragmento",
            "description": "Color de la mochila"
        }}
    ],
    "informacion_adicional": [
        "Información que sería útil consultar"
    ]
}}

Si no hay evidencias, devuelve una lista vacía.
No añadas Markdown ni explicaciones fuera del JSON.
"""

        raw_response = self.client.generate(
            prompt,
            options={
                "temperature": 0,
                "num_predict": 1000,
            },
        )

        # Elimina posibles bloques Markdown alrededor del JSON.
        clean_response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_response.strip(),
            flags=re.IGNORECASE,
        ).strip()

        try:
            analysis = json.loads(clean_response)

        except json.JSONDecodeError:
            return (
                "No se ha podido interpretar la respuesta estructurada "
                "del modelo. Las evidencias no han sido validadas.\n\n"
                f"Respuesta original:\n{raw_response}",
                retrieved,
            )

        required_fields = {
            "resultado",
            "resumen",
            "informacion_canon",
            "problemas",
            "evidencias",
            "informacion_adicional",
        }

        if not isinstance(analysis, dict) or not required_fields.issubset(analysis):
            return (
                "La respuesta del modelo no contiene la estructura "
                "esperada. Las evidencias no han sido validadas.\n\n"
                f"Respuesta original:\n{raw_response}",
                retrieved,
            )

        allowed_results = {
            "coherente",
            "posible_incoherencia",
            "evidencia_insuficiente",
        }

        if analysis["resultado"] not in allowed_results:
            return (
                "El modelo ha devuelto un resultado no válido: "
                f"{analysis['resultado']!r}. "
                "El diagnóstico no puede considerarse válido.",
                retrieved,
            )

        list_fields = [
            "informacion_canon",
            "problemas",
            "evidencias",
            "informacion_adicional",
        ]

        if not all(
            isinstance(analysis[field], list)
            for field in list_fields
        ):
            return (
                "La respuesta del modelo contiene campos con formatos "
                "incorrectos. Las evidencias no han sido validadas.",
                retrieved,
            )

        if not all(
            isinstance(item, dict)
            for item in analysis["evidencias"]
        ):
            return (
                "El formato de las evidencias devueltas por el modelo "
                "no es válido. No se han podido validar.",
                retrieved,
            )

        # Validación de las citas contra los fragmentos recuperados.
        validated_evidence = validate_evidence(
            analysis["evidencias"],
            retrieved,
        )

        analysis["evidencias"] = validated_evidence

        report = [
            f"RESULTADO GENERAL: {analysis['resultado']}",
            "",
            f"RESUMEN: {analysis['resumen']}",
            "",
            "INFORMACIÓN DEL CANON:",
        ]

        for item in analysis["informacion_canon"]:
            report.append(f"- {item}")

        report.extend(["", "PROBLEMAS DETECTADOS:"])

        for item in analysis["problemas"]:
            report.append(
                f"- {item.get('descripcion', 'Sin descripción')}"
            )
            report.append(
                f"  Explicación: {item.get('explicacion', 'No especificada')}"
            )

        report.extend(["", "EVIDENCIAS:"])

        if not validated_evidence:
            report.append("- No se han proporcionado evidencias.")

        for item in validated_evidence:
            status = "VERIFICADA" if item["valid"] else "NO VERIFICADA"

            report.append(
                f"- [{status}] {item.get('chapter')} | "
                f"Fragmento {item.get('chunk_index')}"
            )
            report.append(f'  Cita: "{item.get("quote", "")}"')
            report.append(f"  Comprobación: {item['reason']}")

        report.extend(["", "INFORMACIÓN ADICIONAL:"])

        for item in analysis["informacion_adicional"]:
            report.append(f"- {item}")

        self._append_ml_assessment(
            report,
            scene,
            retrieved,
        )

        return "\n".join(report), retrieved
