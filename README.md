# StoryKeeper

StoryKeeper is a local AI assistant designed to help writers query and maintain the continuity of fictional universes.

## v0.1 — Semantic Q&A

The first version intentionally has a small scope:

1. Load `.txt` and `.md` chapters.
2. Split chapters into overlapping chunks.
3. Generate embeddings with Ollama (`nomic-embed-text`).
4. Store embeddings in ChromaDB.
5. Retrieve the most relevant passages for a question.
6. Ask Ollama (`gemma3:4b`) to answer using only the retrieved context.

This is the foundation for later versions:
- v0.2 — narrative memory
- v0.3 — agent + tools
- v0.4 — continuity checker
- v0.5 — user interface
- v0.6 — evaluation
- v1.0 — portfolio release

## Requirements

- Python 3.13 recommended
- Ollama installed and running
- `gemma3:4b`
- `nomic-embed-text`

Pull the models:

```bash
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

## Setup on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, you can run the project without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m storykeeper
```

## Run

From the repository root:

```powershell
python -m storykeeper
```

The first run indexes the demo chapters in `data/demo/chapters/`.

Then ask questions such as:

- ¿Dónde se encuentra Elena al comienzo de la historia?
- ¿Qué objeto lleva Martín?
- ¿Qué ocurrió durante la tormenta?
- ¿Quién conoce el secreto de Clara?

Type `salir` to quit.

## Reset the index

Delete:

```text
data/chroma/
```

and run StoryKeeper again.

## Architecture

```text
Markdown/TXT chapters
        |
        v
    Chunker
        |
        v
Ollama embeddings
        |
        v
     ChromaDB
        |
        v
 Semantic retrieval
        |
        v
 Ollama gemma3:4b
        |
        v
     Answer
```

## Project structure

```text
StoryKeeper/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   ├── chroma/
│   └── demo/
│       └── chapters/
├── src/
│   └── storykeeper/
│       ├── __init__.py
│       ├── __main__.py
│       ├── config.py
│       ├── embeddings.py
│       ├── indexer.py
│       ├── ollama_client.py
│       ├── rag.py
│       └── chunking.py
└── tests/
```

## Important design decision

v0.1 deliberately does **not** try to model characters, relationships or chronology as structured data. Those capabilities belong to the next layers of StoryKeeper.

The goal of v0.1 is to establish a reliable semantic retrieval foundation before adding agentic behavior.
