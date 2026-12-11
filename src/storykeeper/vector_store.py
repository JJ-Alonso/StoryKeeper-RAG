
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models


class QdrantStore:
    """Gestiona el almacenamiento vectorial de StoryKeeper mediante Qdrant."""

    def __init__(
        self,
        storage_path: Path,
        collection_name: str = "storykeeper",
    ):
        self.storage_path = storage_path
        self.collection_name = collection_name

        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.client = QdrantClient(
            path=str(self.storage_path)
        )

    def ensure_collection(self, vector_size: int) -> None:
        """Crea la colección si no existe y comprueba su dimensión."""

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        collection = self.client.get_collection(
            collection_name=self.collection_name
        )

        existing_size = collection.config.params.vectors.size

        if existing_size != vector_size:
            raise ValueError(
                f"La colección '{self.collection_name}' tiene "
                f"vectores de dimensión {existing_size}, pero se "
                f"esperaban {vector_size}."
            )

    def upsert(self, points: list[models.PointStruct]) -> None:
        """Inserta o actualiza puntos en la colección."""

        if not points:
            return

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def search(
        self,
        query_vector: list[float],
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        """Busca los fragmentos más similares a un vector."""

        if limit < 1:
            raise ValueError("El límite de resultados debe ser positivo.")

        if not self.client.collection_exists(self.collection_name):
            return []

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        return [
            {
                "id": point.id,
                "score": point.score,
                "payload": point.payload or {},
            }
            for point in results.points
        ]

    def close(self) -> None:
        """Cierra la conexión con Qdrant."""

        self.client.close()
