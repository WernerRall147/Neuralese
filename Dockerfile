# Neuralese Lab API in a container. Talks to Ollama (or any OpenAI-compatible server)
# on the host and runs the small local model on CPU with numpy.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NEURALESE_CACHE=/cache \
    OPENBLAS_NUM_THREADS=4

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY neuralese ./neuralese
# Optional package mirror for restricted networks, e.g.
#   docker build --build-arg PIP_INDEX_URL=https://mirror.example/simple/ .
# Build args appear in image history: never embed credentials in this URL.
ARG PIP_INDEX_URL
RUN pip install --no-cache-dir ".[local]" \
    && useradd --create-home --uid 10001 lab \
    && mkdir -p /cache && chown lab /cache

USER lab
EXPOSE 8766
ENTRYPOINT ["neuralese-lab"]
# Binding 0.0.0.0 is only safe because compose.yaml publishes the port on 127.0.0.1.
CMD ["serve", "--host", "0.0.0.0", "--port", "8766", "--upstream", "http://host.docker.internal:11434/v1"]
