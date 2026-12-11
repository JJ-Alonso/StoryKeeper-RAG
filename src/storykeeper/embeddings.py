from .ollama_client import OllamaClient


class EmbeddingService:
    def __init__(self, client: OllamaClient):
        self.client = client

    def embed(self, text: str) -> list[float]:
        return self.client.embed(text)
