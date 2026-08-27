"""Application service coordinating extraction, indexing, and answering."""

from dataclasses import dataclass
from threading import RLock
from typing import Protocol
from uuid import uuid4

from docuchat.answering import generate_grounded_answer
from docuchat.chunking import chunk_pages
from docuchat.domain import GroundedAnswer
from docuchat.extraction import extract_pdf_pages
from docuchat.retrieval import PassageIndex, TextEmbedder


class DocumentNotFoundError(KeyError):
    """Raised when a question references an unknown document ID."""


class SearchableIndex(Protocol):
    """Protocol used to inject a lightweight test index."""

    def search(self, question: str, top_k: int = 4):  # type: ignore[no-untyped-def]
        """Return ranked search hits."""


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    """Metadata and retrieval index for one uploaded document."""

    document_id: str
    filename: str
    page_count: int
    passage_count: int
    index: SearchableIndex


class DocumentService:
    """Own the process-local document collection.

    A lock protects dictionary operations when FastAPI serves requests from
    multiple worker threads. Embedding work is done before acquiring the lock.
    """

    def __init__(
        self,
        embedder: TextEmbedder,
        *,
        chunk_size: int = 120,
        chunk_overlap: int = 25,
        top_k: int = 4,
        minimum_score: float = 0.15,
    ) -> None:
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.minimum_score = minimum_score
        self._documents: dict[str, IndexedDocument] = {}
        self._lock = RLock()

    def add_document(self, filename: str, content: bytes) -> IndexedDocument:
        pages = extract_pdf_pages(content)
        passages = chunk_pages(pages, self.chunk_size, self.chunk_overlap)
        index = PassageIndex(passages, self.embedder)
        document = IndexedDocument(
            document_id=str(uuid4()),
            filename=filename,
            page_count=len(pages),
            passage_count=len(passages),
            index=index,
        )
        with self._lock:
            self._documents[document.document_id] = document
        return document

    def answer(self, document_id: str, question: str) -> GroundedAnswer:
        with self._lock:
            document = self._documents.get(document_id)
        if document is None:
            raise DocumentNotFoundError(document_id)

        hits = document.index.search(question, top_k=self.top_k)
        return generate_grounded_answer(
            question,
            hits,
            minimum_score=self.minimum_score,
        )

    def count(self) -> int:
        """Return the number of documents currently held in memory."""

        with self._lock:
            return len(self._documents)

