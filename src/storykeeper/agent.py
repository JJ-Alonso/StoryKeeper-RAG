
import json
import re

from .config import TOP_K
from .indexer import StoryIndexer
from .ollama_client import OllamaClient
from .validator import validate_evidence
from .diagnosis import assess_diagnosis_consistency
from .feature_extractor import extract_features
from .linguistic_rules import assess_linguistic_rules
from .response_schema import REVIEW_RESPONSE_SCHEMA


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

    def _append_linguistic_assessment(
        self,
        report: list[str],
        scene: str,
        retrieved: list[dict],
        diagnosis_result: str,
    ) -> dict | None:
        report.extend([
            "",
            "COMPROBACION LINGUISTICA:",
        ])

        try:
            features = extract_features(
                scene,
                retrieved,
            )

            assessment = assess_linguistic_rules(features)

            status = assessment["status"]

            report.append(f"- Estado: {status}")

            descriptions = {
                "value_conflict":
                    "Discrepancia en el valor de un atributo.",
                "temporal_conflict":
                    "Posible conflicto cronologico.",
                "negation_conflict":
                    "Posible conflicto de negacion.",
            }

            for conflict in assessment["conflicts"]:
                report.append(
                    f"- {descriptions[conflict]}"
                )

            if status == "evidencia_insuficiente":
                report.append(
                    "- No hay caracteristicas comparables."
                )

            elif status == "sin_discrepancias_detectadas":
                report.append(
                    "- Las reglas no detectan conflictos explicitos."
                )

            if (
                (
                    status == "posible_incoherencia"
                    and diagnosis_result == "coherente"
                )
                or (
                    status == "sin_discrepancias_detectadas"
                    and diagnosis_result == "posible_incoherencia"
                )
            ):
                report.append(
                    "- ADVERTENCIA: las reglas linguisticas "
                    "discrepan del diagnostico narrativo."
                )

            if (
                status == "evidencia_insuficiente"
                and diagnosis_result == "posible_incoherencia"
            ):
                report.append(
                    "- ADVERTENCIA: las reglas no disponen de "
                    "informacion comparable para evaluar "
                    "la posible incoherencia narrativa."
                )

            report.append(
                "- Las reglas son heuristicas y no demuestran "
                "por si solas una contradiccion."
            )

            return assessment

        except Exception as exc:
            report.append("- Estado: no_disponible")
            report.append(
                f"- Error auxiliar: {type(exc).__name__}: {exc}"
            )

            return None

    def _append_ml_assessment(
        self,
        report: list[str],
        scene: str,
        retrieved: list[dict],
        linguistic_assessment: dict | None = None,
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

            if linguistic_assessment is not None:
                rules_status = linguistic_assessment["status"]

                disagreement = (
                    (
                        rules_status == "posible_incoherencia"
                        and status == "compatible"
                    )
                    or (
                        rules_status == "sin_discrepancias_detectadas"
                        and status == "posible_incoherencia"
                    )
                )

                if disagreement:
                    report.append(
                        "- ADVERTENCIA: las reglas linguisticas "
                        "y el clasificador ML discrepan."
                    )
                    report.append(
                        "- Se recomienda revisar las evidencias "
                        "antes de aceptar el diagnostico."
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
                "RESULTADO GENERAL: evidencia_insuficiente\n\n"
                "No se ha encontrado informacion suficiente "
                "en el canon para analizar esta escena.",
                [],
            )

        try:
            narrative_report, _ = self._review_narrative(
                scene,
                retrieved,
            )

        except Exception as exc:
            narrative_report = (
                "No se ha podido completar el analisis narrativo.\n"
                f"Error: {type(exc).__name__}: {exc}"
            )

        first_line = narrative_report.splitlines()[0] if (
            narrative_report
        ) else ""

        prefix = "RESULTADO GENERAL: "

        allowed_results = {
            "coherente",
            "posible_incoherencia",
            "evidencia_insuficiente",
        }

        diagnosis_result = (
            first_line.removeprefix(prefix)
            if first_line.startswith(prefix)
            else None
        )

        if diagnosis_result not in allowed_results:
            diagnosis_result = "evidencia_insuficiente"

            report = [
                f"RESULTADO GENERAL: {diagnosis_result}",
                "",
                "ESTADO DEL ANALISIS NARRATIVO: no_disponible",
                "- El diagnostico generativo no es valido.",
                "- No se han aceptado sus evidencias.",
                "",
                narrative_report,
            ]

        else:
            report = narrative_report.splitlines()

        linguistic_assessment = (
            self._append_linguistic_assessment(
                report,
                scene,
                retrieved,
                diagnosis_result,
            )
        )

        self._append_ml_assessment(
            report,
            scene,
            retrieved,
            linguistic_assessment,
        )

        report.extend([
            "",
            "LIMITACIONES DEL ANALISIS:",
            "- La verificacion de citas comprueba su presencia "
            "literal en el canon recuperado.",
            "- No constituye una validacion semantica completa.",
            "- La ausencia de discrepancias detectadas no "
            "garantiza la coherencia de toda la escena.",
        ])

        return "\n".join(report), retrieved

    def _review_narrative(
        self,
        scene: str,
        retrieved: list[dict],
    ) -> tuple[str, list[dict]]:
        context = "\n\n".join(
            f"[Capítulo: {item['chapter']} | "
            f"Fragmento: {item['chunk_index']}]\n"
            f"{item['text']}"
            for item in retrieved
        )

        system_prompt = """
Eres StoryKeeper, un asistente de continuidad narrativa.

Compara exclusivamente las afirmaciones de la escena con el canon
recuperado. No busques contradicciones a la fuerza.

CRITERIOS DE DECISION:

1. coherente:
   Existe informacion directamente comparable y compatible.
   La lista problemas debe estar vacia.

2. posible_incoherencia:
   Existe una discrepancia concreta entre una afirmacion de la escena
   y un hecho relevante del canon.
   Describe la discrepancia y aporta citas literales.

3. evidencia_insuficiente:
   El canon recuperado no permite evaluar las afirmaciones de la escena.
   No inventes problemas. La lista problemas debe estar vacia.

REGLAS DE RAZONAMIENTO:

- La coincidencia de dos afirmaciones no es una contradiccion.
- Omitir un detalle del canon no significa negarlo.
- Introducir una accion nueva no contradice automaticamente el canon.
- Compartir un personaje no implica que dos hechos sean comparables.
- No confundas hechos de objetos, personajes o momentos diferentes.
- Considera que los atributos pueden cambiar durante una historia.
- No inventes hechos, relaciones ni acontecimientos.

EJEMPLOS CONCEPTUALES:

Canon: Laura llevaba un abrigo verde.

Escena: Laura llevaba un abrigo verde.
Resultado: coherente.

Escena: Laura llevaba un abrigo amarillo.
Resultado: posible_incoherencia, si se trata del mismo abrigo
en un contexto temporal comparable.

Escena: Laura observaba las estrellas.
Resultado: evidencia_insuficiente.
El color del abrigo no permite evaluar esa accion.

EVIDENCIAS:

- Copia citas literales y breves del canon recuperado.
- Conserva el nombre del capitulo y el indice del fragmento.
- Las citas deben ser directamente relevantes para la escena.
- No inventes citas ni identificadores.
- Si no hay evidencia relevante, devuelve una lista vacia.

FORMATO:

- resultado: uno de los tres resultados permitidos.
- resumen: texto breve y consistente con el resultado.
- informacion_canon: lista de cadenas de texto.
- problemas: lista de objetos con descripcion y explicacion.
- evidencias: lista de objetos con chapter, chunk_index,
  quote y description.
- informacion_adicional: lista de cadenas de texto.

Devuelve exclusivamente el objeto JSON solicitado.
No incluyas Markdown.
""".strip()

        prompt = f"""CANON RECUPERADO:
{context}

ESCENA:
{scene}
"""

        raw_response = self.client.generate(
            prompt,
            options={
                "temperature": 0,
                "seed": 42,
                "num_predict": 1000,
            },
            response_schema=REVIEW_RESPONSE_SCHEMA,
            system=system_prompt,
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

        if (
            not isinstance(analysis["resultado"], str)
            or analysis["resultado"] not in allowed_results
        ):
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
        if not isinstance(analysis["resumen"], str):
            return (
                "El resumen del modelo tiene un formato incorrecto.",
                retrieved,
            )

        if not all(
            isinstance(item, dict)
            and isinstance(item.get("descripcion"), str)
            and bool(item["descripcion"].strip())
            and isinstance(item.get("explicacion"), str)
            and bool(item["explicacion"].strip())
            for item in analysis["problemas"]
        ):
            return (
                "El formato de los problemas detectados no es valido.",
                retrieved,
            )

        if not all(
            isinstance(item, str)
            for field in (
                "informacion_canon",
                "informacion_adicional",
            )
            for item in analysis[field]
        ):
            return (
                "La informacion narrativa tiene un formato incorrecto.",
                retrieved,
            )

        if not all(
            isinstance(item.get("description", ""), str)
            for item in analysis["evidencias"]
        ):
            return (
                "La descripcion de las evidencias no es valida.",
                retrieved,
            )

        validated_evidence = validate_evidence(
            analysis["evidencias"],
            retrieved,
        )

        analysis["evidencias"] = validated_evidence

        diagnosis = assess_diagnosis_consistency(
            analysis,
            validated_evidence,
        )

        report = [
            f"RESULTADO GENERAL: {diagnosis['result']}",
            "",
            f"RESUMEN: {analysis['resumen']}",
            "",
            "INFORMACIÓN DEL CANON:",
        ]

        if diagnosis["adjusted"]:
            report[1:1] = [
                f"RESULTADO ORIGINAL DEL MODELO: "
                f"{diagnosis['original_result']}",
                "",
                "ADVERTENCIAS DE CONSISTENCIA:",
                *[
                    f"- {warning}"
                    for warning in diagnosis["warnings"]
                ],
                "- El diagnostico original requiere revision.",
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

        return "\n".join(report), retrieved
