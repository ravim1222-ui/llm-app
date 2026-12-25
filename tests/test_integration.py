from app.llm_service import generate_response


def test_ollama_connection():

    response = generate_response(
        "Reply with the word HELLO."
    )

    assert isinstance(response, str)

    assert len(response.strip()) > 0

    assert "hello" in response.lower()


def test_llm_question():

    response = generate_response(
        "What is Python? Answer briefly."
    )

    assert isinstance(response, str)

    assert len(response.strip()) > 0