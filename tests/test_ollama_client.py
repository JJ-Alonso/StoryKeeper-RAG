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


def test_generate_omits_system_when_not_provided(monkeypatch):
    client = OllamaClient(
        base_url="http://localhost:11434",
        generation_model="gemma3:4b",
        embedding_model="nomic-embed-text",
    )

    captured = {}

    def fake_post(path, payload):
        captured.update(payload)
        return {"response": "Response"}

    monkeypatch.setattr(client, "_post", fake_post)

    client.generate("Example question")

    assert "system" not in captured
    assert "options" not in captured
    assert "format" not in captured
    assert captured["prompt"] == "Example question"


def test_generate_with_independent_system_prompt(monkeypatch):
    client = OllamaClient(
        base_url="http://localhost:11434",
        generation_model="gemma3:4b",
        embedding_model="nomic-embed-text",
    )

    captured = {}

    def fake_post(path, payload):
        captured.update(payload)
        return {"response": "Response"}

    monkeypatch.setattr(client, "_post", fake_post)

    result = client.generate(
        prompt="What color is the backpack?",
        system="Answer only from the retrieved canon.",
    )

    assert result == "Response"
    assert captured["system"] == (
        "Answer only from the retrieved canon."
    )
    assert captured["prompt"] == (
        "What color is the backpack?"
    )


def test_generate_combines_system_schema_and_options(monkeypatch):
    client = OllamaClient(
        base_url="http://localhost:11434",
        generation_model="gemma3:4b",
        embedding_model="nomic-embed-text",
    )

    captured = {}

    def fake_post(path, payload):
        captured.update(payload)
        return {"response": "{}"}

    monkeypatch.setattr(client, "_post", fake_post)

    options = {
        "temperature": 0.7,
        "seed": 42,
        "num_predict": 1000,
    }

    result = client.generate(
        prompt="Review this scene",
        system="You are StoryKeeper.",
        options=options,
        response_schema=REVIEW_RESPONSE_SCHEMA,
    )

    assert result == "{}"
    assert captured["system"] == "You are StoryKeeper."
    assert captured["prompt"] == "Review this scene"
    assert captured["options"] == options
    assert captured["format"] == REVIEW_RESPONSE_SCHEMA
    assert captured["stream"] is False


def test_generate_preserves_zero_temperature_and_seed(monkeypatch):
    client = OllamaClient(
        base_url="http://localhost:11434",
        generation_model="gemma3:4b",
        embedding_model="nomic-embed-text",
    )

    captured = {}

    def fake_post(path, payload):
        captured.update(payload)
        return {"response": "{}"}

    monkeypatch.setattr(client, "_post", fake_post)

    client.generate(
        prompt="Review this scene",
        system="You are StoryKeeper.",
        options={
            "temperature": 0,
            "seed": 0,
        },
    )

    assert captured["options"]["temperature"] == 0
    assert captured["options"]["seed"] == 0
