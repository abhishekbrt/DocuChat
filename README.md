# DocuChat

DocuChat is a small, local PDF question-answering API. It extracts page text,
splits it into page-safe passages, embeds those passages with a Sentence
Transformer, and searches them with FAISS. Answers are extractive and include
page citations, so the response stays grounded in the uploaded document.

No hosted vector database, data platform, or external language-model API is
required. The default `all-MiniLM-L6-v2` model runs locally.

## How it works

```text
PDF upload
   │
   ├─ pypdf text extraction (page numbers preserved)
   ├─ overlapping word chunks (never cross a page)
   ├─ Sentence Transformer embeddings
   └─ in-memory FAISS cosine index
            │
Question ───┴─ nearest passages ── extractive answer + page citations
```

The service deliberately abstains when the best passages do not meet the
configured similarity threshold. This avoids presenting an unrelated passage
as an answer.

## Run locally

Python 3.10 or newer is required. The first run downloads the embedding model.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -e ".[dev]"
uvicorn docuchat.api:app --reload
```

Open `http://localhost:8000/docs` for the interactive OpenAPI page.

Upload a PDF:

```bash
curl -s -X POST http://localhost:8000/documents \
  -F "file=@handbook.pdf;type=application/pdf"
```

The response contains a document ID:

```json
{
  "document_id": "88cd6f4e-89ed-4caf-90c9-47f786ce10d3",
  "filename": "handbook.pdf",
  "page_count": 12,
  "passage_count": 31
}
```

Ask a question using that ID:

```bash
curl -s -X POST \
  http://localhost:8000/documents/88cd6f4e-89ed-4caf-90c9-47f786ce10d3/questions \
  -H "Content-Type: application/json" \
  -d '{"question":"How many vacation days do employees receive?"}'
```

Each answer includes inline page citations and the exact retrieved passages:

```json
{
  "document_id": "88cd6f4e-89ed-4caf-90c9-47f786ce10d3",
  "question": "How many vacation days do employees receive?",
  "answer": "Full-time employees receive twenty paid vacation days. [p. 7]",
  "sources": [
    {
      "page": 7,
      "score": 0.8123,
      "passage": "Full-time employees receive twenty paid vacation days."
    }
  ]
}
```

## Run with Docker

The image downloads and stores the embedding model at build time. After the
image is built, the container can run without network access.

```bash
docker compose up --build
```

The API is available on port `8000`. Check it with:

```bash
curl http://localhost:8000/health
```

## Configuration

Copy `.env.example` to `.env` and adjust any setting:

| Variable | Default | Purpose |
| --- | ---: | --- |
| `DOCUCHAT_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformer model |
| `DOCUCHAT_CHUNK_SIZE` | `120` | Words per passage |
| `DOCUCHAT_CHUNK_OVERLAP` | `25` | Repeated words between passages |
| `DOCUCHAT_TOP_K` | `4` | Passages retrieved per question |
| `DOCUCHAT_MINIMUM_SCORE` | `0.15` | Lowest accepted cosine score |
| `DOCUCHAT_MAX_UPLOAD_MB` | `15` | Per-file upload limit |

## Tests and quality checks

Tests use small deterministic embeddings, so they do not download a model.

```bash
pytest -q
ruff check .
ruff format --check .
```

## Project layout

```text
src/docuchat/
├── api.py          FastAPI routes and application factory
├── extraction.py   PDF validation and page text extraction
├── chunking.py     Page-aware overlapping chunks
├── retrieval.py    Sentence Transformers and FAISS search
├── answering.py    Grounded extractive answer generation
├── service.py      Document lifecycle orchestration
├── schemas.py      HTTP request and response models
└── config.py       Environment-backed settings
```

## Prototype boundaries

- Documents and FAISS indexes live in process memory and disappear on restart.
- Each worker has its own document collection; run one worker for this prototype.
- Image-only PDFs are rejected. Run OCR before uploading scanned documents.
- Extractive answers favor traceability over conversational rewriting.
- Add authentication and persistent storage before exposing the service publicly.
