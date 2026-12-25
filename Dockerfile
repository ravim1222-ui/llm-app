FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

ENV MODEL_NAME=qwen3:1.7b

ENV OLLAMA_HOST=http://localhost:11434

ENTRYPOINT ["python", "-m", "app.llm_service"]

CMD ["--help"]