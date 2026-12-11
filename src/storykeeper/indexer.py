
from pathlib import Path
import uuid

from qdrant_client import models

from .chunking import Chunk, split_text
from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .ollama_client import OllamaClient
from .vector_store import QdrantStore


class StoryIndexer:
    """Divide, vectoriza e indexa los capítulos de una historia."""

    def __init__(
        self,
        qdrant_path: Path,
        client: OllamaClient,
    ):
        self.client = client
        self.store = QdrantStore(qdrant_path)

    def build_chunks(self, chapters_dir: Path) -> list[Chunk]:
        """Divide los archivos de capítulos en fragmentos."""

        chunks = []

        for path in sorted(chapters_dir.iterdir()):
            if path.suffix.lower() not in {".txt", ".md"}:
                continue

            text = path.read_text(encoding="utf-8")
            parts = split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

            for index, part in enumerate(parts):
                chunks.append(
                    Chunk(
                        text=part,
                        chapter=path.name,
                        chunk_index=index,
                    )
                )

        return chunks

    def index(self, chapters_dir: Path) -> int:
        """Genera embeddings y almacena los fragmentos en Qdrant."""

        chunks = self.build_chunks(chapters_dir)

        if not chunks:
            raise RuntimeError(
                f"No se encontraron capítulos en {chapters_dir}"
            )

        points = []

        for chunk in chunks:
            embedding = self.client.embed(chunk.text)

            # Identificador estable para cada fragmento.
            identifier = str(
                uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"storykeeper:{chunk.chapter}:{chunk.chunk_index}",
                )
        )

            points.append(
                models.PointStruct(
                    id=identifier,
                    vector=embedding,
                    payload={
                        "text": chunk.text,
                        "chapter": chunk.chapter,
                        "chunk_index": chunk.chunk_index,
                    },
                )
            )

        self.store.ensure_collection(
            vector_size=len(points[0].vector)
        )

        self.store.upsert(points)

        return len(chunks)

    def search(self, query: str, top_k: int) -> list[dict]:
        """Busca los fragmentos más relevantes para una consulta."""

        embedding = self.client.embed(query)

        results = self.store.search(
            query_vector=embedding,
            limit=top_k,
        )

        return [
            {
                "text": result["payload"]["text"],
                "chapter": result["payload"]["chapter"],
                "chunk_index": result["payload"]["chunk_index"],
                "distance": 1.0 - result["score"],
            }
            for result in results
        ]

    def close(self) -> None:
        """Cierra el almacenamiento vectorial."""

        self.store.close()
