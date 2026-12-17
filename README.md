# StoryKeeper

**Asistente local de escritura y análisis de continuidad narrativa mediante RAG, agentes y aprendizaje automático.**

Proyecto final de Sistemas de Aprendizaje Automático y Modelos de IA — Máster de IA, JOYFE Centro Profesional. Autor: Juan José Alonso. Profesor: Andrés Piñeros. Diciembre de 2026.

StoryKeeper permite consultar el canon de una historia y revisar escenas nuevas en busca de posibles incoherencias. No sustituye el criterio del escritor: presenta información recuperada, evidencias textuales y señales auxiliares de contradicción.

## Características

- Consulta de capítulos mediante recuperación semántica local (RAG).
- Revisión narrativa con Gemma 3 y salida JSON estructurada.
- Comprobación de citas literales contra los fragmentos recuperados.
- Análisis lingüístico y clasificador binario auxiliar con abstención cuando no hay características comparables.
- Evaluaciones reproducibles con resultados históricos, pruebas unitarias y documentación académica.

## Arquitectura

```mermaid
flowchart TD
    A[Capítulos Markdown o TXT] --> B[Fragmentación]
    B --> C[Embeddings Ollama]
    C --> D[(Qdrant local)]
    E[Consulta o escena] --> F[Embedding de entrada]
    F --> D
    D --> G[Fragmentos recuperados]
    G --> H[Gemma 3: consulta o revisión]
    H --> I[Validación de evidencias en revisión]
    G --> J[Características lingüísticas en revisión]
    E --> J
    J --> K[Reglas y regresión logística]
    I --> L[Informe narrativo]
    K --> L
    H --> M[Respuesta de consulta]
```

La revisión recupera el contexto una sola vez. El diagnóstico generativo, las reglas y el clasificador se presentan como señales diferenciadas; el ML no sustituye automáticamente el diagnóstico narrativo. Una cita literal válida no garantiza que la interpretación sea correcta.

## Tecnologías y configuración de referencia

| Componente | Tecnología o parámetro |
|---|---|
| Lenguaje | Python 3.13.15 (entorno probado) |
| Generación | Ollama, `gemma3:4b` |
| Embeddings | `nomic-embed-text`, 768 dimensiones |
| Base vectorial | Qdrant local, similitud coseno |
| Fragmentación | 900 caracteres, solapamiento de 150 |
| Recuperación | Top-K = 4 |
| Generación operativa | Temperatura 0, semilla 42 |
| ML | scikit-learn, regresión logística, umbral 0,5 |
| Pruebas | pytest |

La interfaz muestra v0.3. La versión de empaquetado registrada en `pyproject.toml` es 0.1.0; son identificadores distintos en el estado documentado del proyecto.

## Instalación desde cero (Windows / PowerShell)

Requisitos: Git, Python 3.13 (preferiblemente 3.13.15), Ollama y espacio suficiente para descargar los modelos. La instalación inicial requiere conexión a Internet. Qdrant funciona de forma embebida: no es necesario Docker ni un servidor Qdrant independiente.

1. Instalar Python desde <https://www.python.org/downloads/>, Git desde <https://git-scm.com/> y Ollama desde <https://ollama.com/download>.
2. Abrir PowerShell y clonar el repositorio:

```powershell
git clone https://github.com/JJ-Alonso/StoryKeeper-RAG.git
cd StoryKeeper-RAG
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip check
```

Si la política de ejecución impide activar el entorno, utilizar `\.venv` mediante la ruta relativa `.\.venv\Scripts\python.exe` en lugar de `python` en los comandos siguientes, sin cambiar la política global del equipo.

3. Iniciar Ollama (si no está ya ejecutándose) con `ollama serve` en otra terminal. Descargar los modelos:

```powershell
ollama pull gemma3:4b
ollama pull nomic-embed-text
ollama list
Invoke-RestMethod http://localhost:11434/api/tags
```

4. Crear la configuración local si no existe:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

| Variable | Valor predeterminado |
|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `GENERATION_MODEL` | `gemma3:4b` |
| `EMBEDDING_MODEL` | `nomic-embed-text` |
| `QDRANT_PATH` | `data/qdrant` |
| `CHUNK_SIZE` | `900` |
| `CHUNK_OVERLAP` | `150` |
| `TOP_K` | `4` |
| `ML_ENABLED` | `true` |
| `ML_MODEL_PATH` | `data/ml/artifacts/models/logistic_regression.joblib` |
| `ML_METADATA_PATH` | `data/ml/artifacts/reports/model_selection.json` |

Los tres parámetros ML tienen valores predeterminados en `config.py` y no necesitan añadirse al archivo `.env` para el funcionamiento habitual. Cargar únicamente modelos joblib de confianza. El clasificador comprueba la integridad del artefacto y la compatibilidad de sus características.

## Ejecución

Desde la raíz del repositorio, con Ollama activo:

```powershell
python -m storykeeper
```

El sistema indexa los capítulos de `data/demo/chapters` y ofrece los modos `consultar`, `revisar` y `salir`. En revisión, escribir la escena y finalizar con `FIN` en una línea independiente.

![Inicio de StoryKeeper](docs/screenshots/01_storykeeper_startup.png)

### Ejemplos de demostración

| Modo | Entrada | Comportamiento esperado |
|---|---|---|
| consultar | ¿De qué color era la mochila de Elena? | Azul, con referencia al capítulo de llegada. |
| consultar | ¿Cómo se llamaba la mujer de la fotografía? | El canon no indica su nombre. |
| revisar | Al llegar a Valdemora, Elena llevaba una mochila roja en lugar de azul. | Posible contradicción respaldada por el canon. |
| revisar | Elena llevaba una mochila azul. | Compatible según el canon; el agente puede producir un falso positivo por omisión. |
| revisar | Elena miraba el horizonte. | Información nueva, sin contradicción demostrada; el agente puede equivocarse. |

Los comportamientos esperados son criterios de evaluación, no garantías de salida. Las capturas históricas documentan tanto aciertos como errores.

![Consulta factual](docs/screenshots/02_rag_factual_query.png)

Para trabajar con otro corpus, sustituir los capítulos de demostración en una copia de trabajo y utilizar una ruta Qdrant nueva. El indexado actual puede conservar puntos obsoletos si se eliminan o acortan capítulos en una colección existente. No modificar los corpus congelados de evaluación.

## Estructura del repositorio

```text
StoryKeeper-RAG/
├── src/storykeeper/       # Aplicación y componentes
├── tests/                 # Pruebas unitarias
├── experiments/           # Evaluación RAG, agente y prompting
├── data/
│   ├── demo/chapters/     # Canon de demostración
│   ├── evaluation/        # Casos, ejecuciones y resultados
│   └── ml/                # Datos, scripts, modelos e informes ML
├── docs/                  # Memorias y capturas
├── .env.example
├── pyproject.toml
└── README.md
```

Módulos principales: `chunking.py`, `indexer.py`, `vector_store.py`, `ollama_client.py`, `rag.py`, `agent.py`, `response_schema.py`, `validator.py`, `diagnosis.py`, `fact_extractor.py`, `feature_extractor.py`, `linguistic_rules.py` y `ml_classifier.py`.

## Pruebas y reproducción

```powershell
python -m pytest -q
python -m pip check
```

La última comprobación histórica registró 216 pruebas superadas. Las pruebas unitarias no requieren iniciar Ollama; las evaluaciones de extremo a extremo sí.

### RAG y agente

```powershell
python .\experiments\evaluate_agent.py
```

La batería contiene 30 casos (12 consultas y 18 revisiones). Los resultados se guardan en ejecuciones identificadas por fecha, con metadatos y respuestas originales. La ejecución histórica de referencia es `20261213T122911_853430Z`, en [data/evaluation/results](data/evaluation/results/).

### Prompting

```powershell
python .\experiments\evaluate_prompting.py --validate-only
python .\experiments\evaluate_prompting.py
```

Se utilizan seis casos y seis configuraciones, con 48 generaciones totales, contexto recuperado fijo y comparaciones de temperatura, semilla y control estructural. La ejecución completa histórica es `20261213T124859_850132Z`, en [data/evaluation/prompting_results](data/evaluation/prompting_results/).

Los scripts de resumen y representación son `summarize_results.py`, `summarize_semantic_review.py`, `summarize_prompting.py`, `summarize_prompting_semantic.py` y `plot_prompting_results.py`, dentro de `experiments/`. Consultar sus argumentos antes de aplicarlos a una nueva ejecución; los resultados históricos ya incluyen resúmenes y figuras. La revisión semántica requiere anotación cualitativa y no se obtiene automáticamente por ejecutar la batería.

### Aprendizaje automático

En `data/ml/` se conservan los scripts `generate_corpora.py`, `compile_corpora.py`, `generate_dataset.py`, `train_models.py`, `evaluate_models.py`, `download_literary_sources.py`, `prepare_literary_corpus.py`, `generate_literary_dataset.py` y `evaluate_literary_models.py`, junto con los datos, particiones y artefactos.

La secuencia histórica comprende generación y compilación de corpus, extracción de características, entrenamiento y selección por F1 de validación, test sintético y evaluación literaria externa. No es necesario reentrenar para ejecutar la aplicación. Para repetir el entrenamiento o la evaluación literaria, trabajar en una copia separada y consultar los scripts y sus rutas de salida antes de ejecutarlos: algunos protegen los artefactos congelados contra sobrescritura.

La evaluación literaria utiliza textos de dominio público de Proyecto Gutenberg: Don Quijote (2000), Lazarillo de Tormes (320), La Regenta (17073) y Los pazos de Ulloa (18005).

### Trazabilidad

| Hito | Commit histórico |
|---|---|
| Evaluación literaria externa | `1af4d3a` |
| Integración del clasificador congelado | `b0782c6` |
| Evaluación RAG y agente | `95f5278` |
| Diseño de prompting congelado | `06113b7` |
| Resultados completos de prompting | `289f7ba` |
| Capturas de funcionamiento | `adba61e` |

Los resultados históricos deben interpretarse con la versión de código que los produjo. El extractor recibió modificaciones operativas posteriores a la evaluación ML. No se atribuyen automáticamente las métricas históricas a esa revisión. Las nuevas generaciones pueden diferir por versiones, hardware y comportamiento del modelo, incluso con semilla fija. Conservar los hashes y evitar conversiones de saltos de línea en archivos congelados.

## Resultados principales

### Clasificación supervisada

457 ejemplos aceptados: 25 de desarrollo inicial, 240 de entrenamiento, 64 de validación y 128 de test. Las particiones se separaron por obra; las plantillas sintéticas compartidas limitan la independencia lingüística.

| Modelo | Accuracy test sintético | F1 test sintético |
|---|---:|---:|
| Dummy | 60,94 % | 0 % |
| Reglas | 85,94 % | 80,85 % |
| Árbol de decisión | 86,72 % | 81,32 % |
| MLP | 88,28 % | 83,52 % |
| Regresión logística | 88,28 % | 84,21 % |

La regresión logística fue seleccionada por F1 de validación (85,11 %). En test sintético obtuvo precisión 88,89 %, recall 80 % y matriz de confusión `[[73,5],[10,40]]` (filas reales, columnas predichas, clases 0 y 1). En 160 escenas literarias externas obtuvo accuracy 48,75 % y F1 12,77 %. Esta caída evidencia limitaciones de generalización.

### RAG y agente

| Métrica | Resultado histórico |
|---|---:|
| Hit@1 (25 casos con referencia) | 76 % |
| Hit@4 (25 casos con referencia) | 100 % |
| MRR | 0,8733 |
| Consultas semánticamente correctas | 11/12 |
| Revisiones semánticamente correctas evaluables | 3/15 |

El corpus de demostración tiene solo tres fragmentos; Hit@4 no demuestra escalabilidad. Tres revisiones exploratorias se excluyeron del cálculo de exactitud semántica.

### Prompting

| Métrica | Básico | Controlado |
|---|---:|---:|
| JSON estricto válido | 0/6 | 42/42 |
| Esquema válido | 0/6 | 42/42 |
| Diagnóstico original correcto | 0/6* | 21/42 |
| Diagnóstico final correcto | 0/6* | 14/42 |
| Corrección semántica | 0/6* | 12/42 |

\* Las respuestas no analizables se contabilizan como fallos operativos, no como prueba de que todo su contenido sea incorrecto. El control combina instrucciones, ejemplos y esquema, por lo que no permite aislar el efecto individual de cada componente. La configuración de temperatura 0 y semilla 42 mostró estabilidad en las repeticiones observadas, sin garantizar determinismo universal.

![Cumplimiento estructural](data/evaluation/prompting_results/20261213T124859_850132Z/figures/01_structural_compliance.png)

## Limitaciones

- Recuperar un fragmento relevante no garantiza una interpretación correcta.
- La validación literal no verifica la pertinencia semántica de una cita.
- El agente puede confundir omisiones, redundancias o información nueva con contradicciones.
- Las características lingüísticas son heurísticas y presentan baja cobertura en literatura real.
- El clasificador es auxiliar, puede abstenerse y sus puntuaciones no son probabilidades calibradas.
- Las anotaciones semánticas asistidas por IA no cuentan con revisión independiente.
- La batería de prompting es diagnóstica y no constituye un test independiente.
- El sistema no garantiza coherencia narrativa global ni sustituye la revisión humana.

## Documentación académica

- [Memoria principal](docs/Alonso_JuanJose_FinEvalIA.pdf)
- [Decisiones técnicas](docs/StoryKeeper_Decisiones_Tecnicas.pdf)
- [Mediciones experimentales](docs/StoryKeeper_Mediciones_Experimentales.pdf)
- [Capturas de funcionamiento](docs/screenshots/)

## Referencias técnicas

[Ollama](https://ollama.com/) · [Gemma 3](https://ollama.com/library/gemma3) · [Nomic Embed Text](https://ollama.com/library/nomic-embed-text) · [Qdrant](https://qdrant.tech/documentation/) · [scikit-learn](https://scikit-learn.org/) · [Proyecto Gutenberg](https://www.gutenberg.org/)

**Autor:** Juan José Alonso — JOYFE Centro Profesional, Máster de IA, 2026.
