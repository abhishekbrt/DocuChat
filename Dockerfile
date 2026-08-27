FROM python:3.11-slim AS runtime

ARG EMBEDDING_MODEL=all-MiniLM-L6-v2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/docuchat-models \
    DOCUCHAT_EMBEDDING_MODEL=${EMBEDDING_MODEL}

WORKDIR /app

# FAISS needs the OpenMP runtime on Debian-based Python images.
RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir .
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

# The embedding model is baked into the image, so the running container does
# not need network access. A non-root user limits the impact of application bugs.
RUN useradd --create-home --uid 10001 docuchat \
    && chown -R docuchat:docuchat /opt/docuchat-models /app

USER docuchat
EXPOSE 8000

CMD ["uvicorn", "docuchat.api:app", "--host", "0.0.0.0", "--port", "8000"]
