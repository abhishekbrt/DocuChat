"""Domain objects shared by extraction, retrieval, and answer generation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PageText:
    """Text extracted from one one-indexed PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class Passage:
    """A searchable piece of a document that retains its source page."""

    text: str
    page_number: int
    chunk_index: int


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A retrieved passage and its cosine-similarity score."""

    passage: Passage
    score: float


@dataclass(frozen=True, slots=True)
class GroundedAnswer:
    """An answer composed only from retrieved source sentences."""

    text: str
    hits: tuple[SearchHit, ...]

