import httpx
import pytest
from fastapi import FastAPI

from docuchat.api import create_app
from docuchat.config import Settings
from docuchat.domain import GroundedAnswer, Passage, SearchHit
from docuchat.service import DocumentNotFoundError, IndexedDocument


class StubService:
    def __init__(self) -> None:
        self.documents: set[str] = set()

    def count(self) -> int:
        return len(self.documents)

    def add_document(self, filename: str, content: bytes) -> IndexedDocument:
        assert content.startswith(b"%PDF")
        self.documents.add("doc-123")
        return IndexedDocument(
            document_id="doc-123",
            filename=filename,
            page_count=2,
            passage_count=5,
            index=None,  # type: ignore[arg-type]
        )

    def answer(self, document_id: str, question: str) -> GroundedAnswer:
        if document_id not in self.documents:
            raise DocumentNotFoundError(document_id)
        hit = SearchHit(
            Passage("Returns are accepted for thirty days.", page_number=2, chunk_index=0),
            score=0.91,
        )
        return GroundedAnswer("Returns are accepted for thirty days. [p. 2]", (hit,))


@pytest.fixture
def anyio_backend() -> str:
    """The production server and tests both use asyncio."""

    return "asyncio"


def _client_for(app: FastAPI) -> httpx.AsyncClient:
    """Build an in-process async client without a cross-thread test portal."""

    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


@pytest.mark.anyio
async def test_upload_then_ask_returns_cited_answer() -> None:
    app = create_app(Settings(max_upload_mb=1), service=StubService())

    async with app.router.lifespan_context(app):
        async with _client_for(app) as client:
            upload = await client.post(
                "/documents",
                files={"file": ("policy.pdf", b"%PDF-test", "application/pdf")},
            )
            answer = await client.post(
                "/documents/doc-123/questions",
                json={"question": "How long can I return an item?"},
            )

    assert upload.status_code == 201
    assert upload.json()["document_id"] == "doc-123"
    assert answer.status_code == 200
    assert answer.json()["answer"].endswith("[p. 2]")
    assert answer.json()["sources"][0]["page"] == 2


@pytest.mark.anyio
async def test_unknown_document_returns_404() -> None:
    app = create_app(Settings(), service=StubService())

    async with app.router.lifespan_context(app):
        async with _client_for(app) as client:
            response = await client.post(
                "/documents/missing/questions",
                json={"question": "What does it say?"},
            )

    assert response.status_code == 404


@pytest.mark.anyio
async def test_non_pdf_upload_returns_415() -> None:
    app = create_app(Settings(), service=StubService())

    async with app.router.lifespan_context(app):
        async with _client_for(app) as client:
            response = await client.post(
                "/documents",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )

    assert response.status_code == 415
