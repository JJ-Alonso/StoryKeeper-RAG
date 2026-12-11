from storykeeper.ollama_client import OllamaClient
from storykeeper.response_schema import REVIEW_RESPONSE_SCHEMA


def test_generate_without_schema(monkeypatch):
    client = OllamaClient(
        base_url="http://localhost:11434",
        generation_model="gemma3:4b",
        embedding_model="nomic-embed-text",
    )

    captured = {}

    def fake_post(path, payload):
        captured["path"] = path
        captured["payload"] = payload
        return {"response": "  Natural language response  "}

    monkeypatch.setattr(client, "_post", fake_post)

    result = client.generate(
        "Example question",
        options={"temperature": 0},
    )

    assert result == "Natural language response"
    assert captured["path"] == "/api/generate"
    assert captured["payload"]["stream"] is False
    assert captured["payload"]["options"] == {"temperature": 0}
    assert "format" not in captured["payload"]


def test_generate_with_schema(monkeypatch):
    client = OllamaClient(
        base_url="http://localhost:11434",
        generation_model="gemma3:4b",
        embedding_model="nomic-embed-text",
    )

    captured = {}

    def fake_post(path, payload):
        captured["path"] = path
        captured["payload"] = payload
        return {"response": "{}"}

    monkeypatch.setattr(client, "_post", fake_post)

    result = client.generate(
        "Review this scene",
        options={"temperature": 0},
        response_schema=REVIEW_RESPONSE_SCHEMA,
    )

    assert result == "{}"
    assert captured["path"] == "/api/generate"
    assert captured["payload"]["format"] == REVIEW_RESPONSE_SCHEMA
    assert captured["payload"]["model"] == "gemma3:4b"
    assert captured["payload"]["options"] == {"temperature": 0}
