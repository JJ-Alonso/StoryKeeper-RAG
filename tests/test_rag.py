from storykeeper.rag import (
    SYSTEM_INSTRUCTIONS,
    answer_question,
    build_prompt,
)


class FakeClient:
    def __init__(self):
        self.calls = []

    def generate(
        self,
        prompt,
        options=None,
        response_schema=None,
        system=None,
    ):
        self.calls.append({
            "prompt": prompt,
            "options": options,
            "response_schema": response_schema,
            "system": system,
        })

        return "La mochila era azul."


def create_results():
    return [
        {
            "chapter": "01_llegada.md",
            "chunk_index": 0,
            "text": "Elena llevaba una mochila azul.",
            "distance": 0.1,
        }
    ]


def test_build_prompt_contains_question_and_context():
    question = "What color was the backpack?"

    prompt = build_prompt(
        question,
        create_results(),
    )

    assert question in prompt
    assert "01_llegada.md" in prompt
    assert "Elena llevaba una mochila azul." in prompt
    assert "CONTEXTO RECUPERADO:" in prompt
    assert SYSTEM_INSTRUCTIONS.strip() not in prompt


def test_answer_question_uses_independent_system_prompt():
    client = FakeClient()

    answer = answer_question(
        client,
        "What color was the backpack?",
        create_results(),
    )

    assert answer == "La mochila era azul."
    assert len(client.calls) == 1

    call = client.calls[0]

    assert call["system"] == SYSTEM_INSTRUCTIONS.strip()
    assert call["options"] == {
        "temperature": 0,
        "seed": 42,
    }
    assert call["response_schema"] is None
    assert "Elena llevaba una mochila azul." in call["prompt"]


def test_answer_question_without_context_skips_generation():
    client = FakeClient()

    answer = answer_question(
        client,
        "Unknown question",
        [],
    )

    assert answer
    assert client.calls == []
