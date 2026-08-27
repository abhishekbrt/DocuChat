"""Typed HTTP request and response payloads."""

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000, examples=["What is the refund policy?"])


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    page_count: int
    passage_count: int


class SourceResponse(BaseModel):
    page: int
    score: float
    passage: str


class AnswerResponse(BaseModel):
    document_id: str
    question: str
    answer: str
    sources: list[SourceResponse]


class HealthResponse(BaseModel):
    status: str
    indexed_documents: int

