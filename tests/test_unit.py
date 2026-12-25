from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.llm_service import generate_response


# Test 1: Basic mathematics

def test_basic_math():
    assert 2 + 2 == 4


# Test 2: Empty prompt validation

def test_empty_prompt():
    with pytest.raises(ValueError):
        generate_response("")


# Test 3: Invalid prompt validation

def test_invalid_prompt():
    with pytest.raises(ValueError):
        generate_response(None)


# Test 4: Generate a valid LLM response

@patch("app.llm_service.Client")
def test_generate_response(mock_client):

    mock_client.return_value.chat.return_value = (
        SimpleNamespace(
            message=SimpleNamespace(
                content="Python is a programming language."
            )
        )
    )

    result = generate_response("What is Python?")

    assert result == "Python is a programming language."

    mock_client.return_value.chat.assert_called_once()


# Test 5: Empty LLM response validation

@patch("app.llm_service.Client")
def test_empty_llm_response(mock_client):

    mock_client.return_value.chat.return_value = (
        SimpleNamespace(
            message=SimpleNamespace(content="")
        )
    )

    with pytest.raises(RuntimeError):
        generate_response("What is AI?")


# Test 6: Model configuration validation

@patch("app.llm_service.Client")
def test_model_configuration(mock_client, monkeypatch):

    monkeypatch.setenv("MODEL_NAME", "qwen3:1.7b")

    mock_client.return_value.chat.return_value = (
        SimpleNamespace(
            message=SimpleNamespace(
                content="Test response"
            )
        )
    )

    generate_response("Test prompt")

    arguments = (
        mock_client.return_value.chat.call_args.kwargs
    )

    assert arguments["model"] == "qwen3:1.7b"


# Test 7: Normal prompt without structured output

@patch("app.llm_service.Client")
def test_normal_prompt_without_structured_output(mock_client):

    mock_client.return_value.chat.return_value = (
        SimpleNamespace(
            message=SimpleNamespace(
                content="AI enables intelligent systems."
            )
        )
    )

    response = generate_response(
        "What is Artificial Intelligence?"
    )

    arguments = (
        mock_client.return_value.chat.call_args.kwargs
    )

    assert response == "AI enables intelligent systems."

    assert "format" not in arguments

    assert len(arguments["messages"]) == 1

    assert arguments["messages"][0]["role"] == "user"


# Test 8: Structured output configuration

@patch("app.llm_service.Client")
def test_structured_output_configuration(mock_client):

    mock_client.return_value.chat.return_value = (
        SimpleNamespace(
            message=SimpleNamespace(content="42")
        )
    )

    schema = {"type": "integer"}

    response = generate_response(
        "Calculate 6 multiplied by 7.",
        output_format=schema
    )

    arguments = (
        mock_client.return_value.chat.call_args.kwargs
    )

    assert response == "42"

    assert arguments["format"] == schema

    assert arguments["messages"][0]["role"] == "system"

    assert arguments["messages"][1]["role"] == "user"