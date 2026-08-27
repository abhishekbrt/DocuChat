"""Passage construction with word overlap for boundary-safe retrieval."""

from docuchat.domain import PageText, Passage


def chunk_pages(
    pages: list[PageText], chunk_size: int = 120, overlap: int = 25
) -> list[Passage]:
    """Split each page into overlapping word windows.

    Chunks never cross page boundaries, which keeps every citation exact.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    passages: list[Passage] = []
    step = chunk_size - overlap
    chunk_index = 0

    for page in pages:
        words = page.text.split()
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size]
            if not window:
                continue
            passages.append(
                Passage(
                    text=" ".join(window),
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1
            if start + chunk_size >= len(words):
                break

    return passages

