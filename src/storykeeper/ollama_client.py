
import requests


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, generation_model: str, embedding_model: str):
        self.base_url = base_url
        self.generation_model = generation_model
        self.embedding_model = embedding_model

    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.base_url}{path}"

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            return response.json()

        except requests.RequestException as exc:
            raise OllamaError(
                f"No se pudo comunicar con Ollama en {self.base_url}. "
                "Comprueba que Ollama está ejecutándose."
            ) from exc

    def embed(self, text: str) -> list[float]:
        data = self._post(
            "/api/embeddings",
            {
                "model": self.embedding_model,
                "prompt": text,
            },
        )
        return data["embedding"]

    def generate(
        self,
        prompt: str,
        options: dict | None = None,
        response_schema: dict | None = None,
        system: str | None = None,
    ) -> str:
        payload = {
            "model": self.generation_model,
            "prompt": prompt,
            "stream": False,
        }

        if system is not None:
            payload["system"] = system

        if options is not None:
            payload["options"] = options

        if response_schema is not None:
            payload["format"] = response_schema

        data = self._post("/api/generate", payload)
        return data["response"].strip()
