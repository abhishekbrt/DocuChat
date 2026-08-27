"""FastAPI application and HTTP routes."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status

from docuchat.config import Settings
from docuchat.extraction import DocumentExtractionError
from docuchat.retrieval import SentenceTransformerEmbedder
from docuchat.schemas import (
    AnswerResponse,
    DocumentResponse,
    HealthResponse,
    QuestionRequest,
    SourceResponse,
)
from docuchat.service import DocumentNotFoundError, DocumentService


def create_app(
    settings: Settings | None = None,
    service: DocumentService | None = None,
) -> FastAPI:
    """Application factory with dependency injection hooks for tests."""

    app_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = app_settings
        app.state.document_service = service or DocumentService(
            SentenceTransformerEmbedder(app_settings.embedding_model),
            chunk_size=app_settings.chunk_size,
            chunk_overlap=app_settings.chunk_overlap,
            top_k=app_settings.top_k,
            minimum_score=app_settings.minimum_score,
        )
        yield

    app = FastAPI(
        title=app_settings.app_name,
        version="0.1.0",
        description="Upload PDFs and ask questions answered from their text.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(
        document_service: Annotated[DocumentService, Depends(_get_service)],
    ) -> HealthResponse:
        return HealthResponse(status="ok", indexed_documents=document_service.count())

    @app.post(
        "/documents",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
    )
    async def upload_document(
        file: Annotated[UploadFile, File(description="A text-based PDF")],
        request: Request,
        document_service: Annotated[DocumentService, Depends(_get_service)],
    ) -> DocumentResponse:
        filename = file.filename or "document.pdf"
        if file.content_type not in {"application/pdf", "application/octet-stream"}:
            raise HTTPException(status_code=415, detail="Only PDF uploads are supported.")

        max_bytes = request.app.state.settings.max_upload_mb * 1024 * 1024
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"PDF exceeds the {request.app.state.settings.max_upload_mb} MB limit.",
            )

        try:
            document = document_service.add_document(filename, content)
        except DocumentExtractionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return DocumentResponse(
            document_id=document.document_id,
            filename=document.filename,
            page_count=document.page_count,
            passage_count=document.passage_count,
        )

    @app.post(
        "/documents/{document_id}/questions",
        response_model=AnswerResponse,
        tags=["questions"],
    )
    async def ask_question(
        document_id: str,
        payload: QuestionRequest,
        document_service: Annotated[DocumentService, Depends(_get_service)],
    ) -> AnswerResponse:
        try:
            answer = document_service.answer(document_id, payload.question)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Document not found.") from exc

        sources = [
            SourceResponse(
                page=hit.passage.page_number,
                score=round(hit.score, 4),
                passage=hit.passage.text,
            )
            for hit in answer.hits
        ]
        return AnswerResponse(
            document_id=document_id,
            question=payload.question,
            answer=answer.text,
            sources=sources,
        )

    return app


async def _get_service(request: Request) -> DocumentService:
    """Return process-local state without an unnecessary thread-pool hop."""

    return request.app.state.document_service


app = create_app()
