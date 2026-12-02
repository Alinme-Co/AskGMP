FROM python:3.12.13-slim-bookworm AS dependencies
ENV PATH="/opt/venv/bin:$PATH" \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN python -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt \
    && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

FROM python:3.12.13-slim-bookworm AS app
ENV PATH="/opt/venv/bin:$PATH" \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/askgmp
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 askgmp \
    && useradd --uid 10001 --gid 10001 --create-home askgmp \
    && install -d -o 10001 -g 10001 -m 0700 /app/data /app/data/uploads
WORKDIR /app
COPY --from=dependencies /opt/venv /opt/venv
COPY --from=dependencies /opt/tiktoken /opt/tiktoken
COPY app ./app
COPY scripts ./scripts
COPY KnowledgeBase/_registry/documents_registry.csv ./KnowledgeBase/_registry/
USER 10001:10001

FROM app AS test
COPY tests ./tests
RUN --network=none python -m pytest -q -p no:cacheprovider

FROM app AS runtime
LABEL org.opencontainers.image.source="https://github.com/Alinme-Co/AskGMP"
EXPOSE 8000 8501
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=15s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/config', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "60"]
