import argparse
import os

from ollama import Client


def generate_response(prompt, output_format=None):

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    model = os.getenv("MODEL_NAME", "qwen3:1.7b")

    host = os.getenv(
        "OLLAMA_HOST",
        "http://localhost:11434"
    )

    client = Client(
        host=host,
        timeout=120.0
    )

    messages = []

    # Structured output instructions
    # Apply only to structured requests

    if output_format is not None:

        messages.append({
            "role": "system",
            "content": (
                "Follow the requested output schema exactly. "
                "Return only the requested value. "
                "Do not include explanations or Markdown."
            )
        })

    # Normal user request

    messages.append({
        "role": "user",
        "content": prompt
    })

    chat_arguments = {
        "model": model,
        "messages": messages,
        "think": False,
        "options": {
            "temperature": 0,
            "num_predict": 256
        }
    }

    # Apply schema only for structured output

    if output_format is not None:

        chat_arguments["format"] = output_format

    response = client.chat(**chat_arguments)

    answer = response.message.content

    if not isinstance(answer, str) or not answer.strip():

        raise RuntimeError(
            "LLM returned an empty response."
        )

    return answer.strip()


def main():

    parser = argparse.ArgumentParser(
        description="Ollama LLM Application"
    )

    parser.add_argument(
        "prompt",
        help="Question to send to the LLM"
    )

    args = parser.parse_args()

    try:

        response = generate_response(args.prompt)

        print("\nLLM Response:")

        print(response)

    except Exception as error:

        parser.exit(
            status=1,
            message=f"Application error: {error}\n"
        )


if __name__ == "__main__":

    main()