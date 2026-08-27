from collections.abc import Sequence

import numpy as np

from docuchat.domain import Passage
from docuchat.retrieval import PassageIndex


class KeywordEmbedder:
    """Map known topics to tiny vectors so the test is deterministic."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [
                    float("refund" in lowered or "return" in lowered),
                    float("shipping" in lowered or "delivery" in lowered),
                ]
            )
        return np.asarray(vectors, dtype=np.float32)


def test_faiss_returns_the_semantically_matching_passage_first() -> None:
    passages = [
        Passage("Standard delivery takes five days.", page_number=1, chunk_index=0),
        Passage("Refunds and returns are accepted for thirty days.", page_number=2, chunk_index=1),
    ]
    index = PassageIndex(passages, KeywordEmbedder())

    hits = index.search("Can I return my purchase?", top_k=2)

    assert hits[0].passage.page_number == 2
    assert hits[0].score == 1.0
