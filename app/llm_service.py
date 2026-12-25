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

    system_prompt = """
You are a precise AI assistant.

Follow these instructions strictly:

1. Follow the user's requested output format.
2. If the user requests only a number,
   return only the number.
3. Do not include units or explanations
   when only a number is requested.
4. If the user requests JSON,
   return valid raw JSON.
5. Do not wrap JSON in Markdown code fences.
6. Keep responses concise.
"""

    chat_arguments = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "think": False,
        "options": {
            "temperature": 0,
            "num_predict": 256
        }
    }

    if output_format is not None:
        chat_arguments["format"] = output_format

    response = client.chat(**chat_arguments)

    answer = response.message.content

    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("LLM returned an empty response.")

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