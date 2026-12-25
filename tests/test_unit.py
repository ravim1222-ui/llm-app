from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.llm_service import generate_response


def test_basic_math():

    assert 2 + 2 == 4


def test_empty_prompt():

    with pytest.raises(ValueError):
        generate_response("")


def test_invalid_prompt():

    with pytest.raises(ValueError):
        generate_response(None)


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


@patch("app.llm_service.Client")
def test_empty_llm_response(mock_client):

    mock_client.return_value.chat.return_value = (
        SimpleNamespace(
            message=SimpleNamespace(content="")
        )
    )

    with pytest.raises(RuntimeError):
        generate_response("What is AI?")


@patch("app.llm_service.Client")
def test_model_configuration(mock_client, monkeypatch):

    monkeypatch.setenv("MODEL_NAME", "qwen3:1.7b")

    mock_client.return_value.chat.return_value = (
        SimpleNamespace(
            message=SimpleNamespace(content="Test response")
        )
    )

    generate_response("Test prompt")

    arguments = (
        mock_client.return_value.chat.call_args.kwargs
    )

    assert arguments["model"] == "qwen3:1.7b"