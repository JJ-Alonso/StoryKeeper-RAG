
from .agent import ContinuityAgent
from .config import (
    CHAPTERS_DIR,
    QDRANT_PATH,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    OLLAMA_BASE_URL,
    TOP_K,
    ML_ENABLED,
    ML_MODEL_PATH,
    ML_METADATA_PATH,
)
from .indexer import StoryIndexer
from .ollama_client import OllamaClient, OllamaError


SYSTEM_INSTRUCTIONS = """
Eres StoryKeeper, un asistente de continuidad narrativa.
Tu trabajo es responder preguntas sobre una historia utilizando
exclusivamente el contexto recuperado de sus capítulos.

Reglas:
- No inventes información que no aparezca en el contexto.
- Si el contexto no permite responder, dilo claramente.
- Cita los capítulos utilizados.
- No modifiques la historia ni inventes acontecimientos.
"""


def build_prompt(question: str, results: list[dict]) -> str:
    context = "\n\n".join(
        f"[{item['chapter']} — fragmento {item['chunk_index']}]\n"
        f"{item['text']}"
        for item in results
    )

    return f"""CONTEXTO RECUPERADO:
{context}

PREGUNTA DEL ESCRITOR:
{question}

Responde en español de forma clara y breve. Al final indica qué capítulos
del contexto has utilizado.
"""


def answer_question(client, question, results):
    if not results:
        return "No he encontrado información relevante en la historia."

    prompt = build_prompt(question, results)
    return client.generate(
        prompt,
        system=SYSTEM_INSTRUCTIONS.strip(),
        options={
            "temperature": 0,
            "seed": 42,
        },
    )


def read_scene() -> str:
    print("Introduce la escena que quieres revisar.")
    print("Finaliza escribiendo una línea con SOLO: FIN\n")

    lines = []

    while True:
        line = input()

        if line.strip().upper() == "FIN":
            break

        lines.append(line)

    return "\n".join(lines).strip()


def run_cli() -> None:
    client = OllamaClient(
        OLLAMA_BASE_URL,
        GENERATION_MODEL,
        EMBEDDING_MODEL,
    )

    print("=== StoryKeeper v0.3 ===")
    print("Preparando la base de conocimiento...")

    indexer = None

    try:
        indexer = StoryIndexer(QDRANT_PATH, client)
        count = indexer.index(CHAPTERS_DIR)

    except (OllamaError, RuntimeError, KeyError, ValueError) as exc:
        print(f"\nERROR: {exc}")

        if indexer is not None:
            indexer.close()

        return

    classifier = None

    if ML_ENABLED:
        try:
            from .ml_classifier import ContinuityClassifier

            classifier = ContinuityClassifier(
                model_path=ML_MODEL_PATH,
                metadata_path=ML_METADATA_PATH,
            )

            if classifier.available:
                print("Clasificador ML auxiliar preparado.")
            else:
                print(
                    "AVISO: Clasificador ML no disponible."
                )
                print(classifier.load_error)

        except Exception as exc:
            print(
                "AVISO: No se pudo inicializar "
                f"el clasificador ML: {exc}"
            )

    else:
        print("Clasificador ML desactivado.")

    agent = ContinuityAgent(
        indexer,
        client,
        classifier=classifier,
    )

    print(f"Índice preparado: {count} fragmentos.")
    print("\nModos disponibles:")
    print("  consultar  - Hacer preguntas sobre la historia.")
    print("  revisar    - Analizar la continuidad de una escena.")
    print("  salir      - Cerrar StoryKeeper.\n")

    try:
        while True:
            command = input("StoryKeeper > ").strip().lower()

            if command in {"salir", "exit", "quit"}:
                print("Hasta luego.")
                break

            elif command == "consultar":
                question = input("\nPregunta > ").strip()

                if not question:
                    continue

                try:
                    results = indexer.search(question, TOP_K)
                    answer = answer_question(client, question, results)

                    print(f"\nRespuesta > {answer}")
                    print("\nCapítulos recuperados:")

                    for item in results:
                        print(f"- {item['chapter']}")

                    print()

                except OllamaError as exc:
                    print(f"\nERROR: {exc}\n")

            elif command == "revisar":
                scene = read_scene()

                if not scene:
                    print("No se ha introducido ninguna escena.\n")
                    continue

                try:
                    answer, sources = agent.review_scene(scene)

                    print("\n" + "=" * 65)
                    print("ANÁLISIS DE CONTINUIDAD")
                    print("=" * 65)
                    print(answer)

                    print("\nFRAGMENTOS RECUPERADOS:")

                    for item in sources:
                        print(
                            f"\n[{item['chapter']} | fragmento "
                            f"{item['chunk_index']}] "
                            f"Distancia: {item['distance']:.3f}"
                        )
                        print(item["text"])

                    print()

                except OllamaError as exc:
                    print(f"\nERROR: {exc}\n")

            else:
                print(
                    "Comando no reconocido. "
                    "Usa consultar, revisar o salir.\n"
                )

    finally:
        indexer.close()


if __name__ == "__main__":
    run_cli()
