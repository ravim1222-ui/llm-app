import argparse
import os

from ollama import Client


def generate_response(prompt):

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

    response = client.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        think=False,
        options={
            "temperature": 0,
            "num_predict": 256
        }
    )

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