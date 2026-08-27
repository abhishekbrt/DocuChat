import pytest

from docuchat.chunking import chunk_pages
from docuchat.domain import PageText


def test_chunks_preserve_pages_and_overlap() -> None:
    pages = [
        PageText(page_number=1, text="one two three four five six"),
        PageText(page_number=2, text="alpha beta gamma"),
    ]

    chunks = chunk_pages(pages, chunk_size=4, overlap=2)

    assert [(chunk.page_number, chunk.text) for chunk in chunks] == [
        (1, "one two three four"),
        (1, "three four five six"),
        (2, "alpha beta gamma"),
    ]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10), (10, 11)],
)
def test_rejects_invalid_window_configuration(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=chunk_size, overlap=overlap)
