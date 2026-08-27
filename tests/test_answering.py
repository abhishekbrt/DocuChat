from docuchat.answering import generate_grounded_answer
from docuchat.domain import Passage, SearchHit


def _hit(text: str, page: int, score: float) -> SearchHit:
    return SearchHit(
        passage=Passage(text=text, page_number=page, chunk_index=page - 1),
        score=score,
    )


def test_answer_is_extractive_and_cites_source_page() -> None:
    hits = [
        _hit(
            "The refund period lasts thirty days after purchase. "
            "Customers should retain the original receipt.",
            page=3,
            score=0.82,
        )
    ]

    answer = generate_grounded_answer("How long is the refund period?", hits)

    assert "The refund period lasts thirty days after purchase. [p. 3]" in answer.text
    assert answer.hits == tuple(hits)


def test_low_confidence_retrieval_returns_an_explicit_abstention() -> None:
    answer = generate_grounded_answer(
        "What is the warranty?",
        [_hit("Unrelated content with enough words to form a sentence.", page=1, score=0.02)],
    )

    assert answer.text.startswith("I could not find enough information")
    assert answer.hits == ()
