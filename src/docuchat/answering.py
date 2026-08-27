"""Deterministic answer generation constrained to retrieved passages."""

import re

from docuchat.domain import GroundedAnswer, SearchHit

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-zA-Z0-9]+")
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def generate_grounded_answer(
    question: str,
    hits: list[SearchHit],
    *,
    minimum_score: float = 0.15,
    max_sentences: int = 3,
) -> GroundedAnswer:
    """Select question-relevant source sentences and attach page citations.

    The generator is deliberately extractive: every answer sentence is copied
    from a retrieved passage, preventing unsupported model hallucinations.
    """

    usable_hits = [hit for hit in hits if hit.score >= minimum_score]
    if not usable_hits:
        return GroundedAnswer(
            text="I could not find enough information in this document to answer that question.",
            hits=(),
        )

    query_terms = _content_words(question)
    candidates: list[tuple[float, int, str, SearchHit]] = []
    for rank, hit in enumerate(usable_hits):
        for sentence in _SENTENCE_BOUNDARY.split(hit.passage.text):
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            terms = _content_words(sentence)
            lexical_overlap = len(query_terms & terms) / max(len(query_terms), 1)
            score = lexical_overlap + (hit.score * 0.35) - (rank * 0.01)
            candidates.append((score, -rank, sentence, hit))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    chosen: list[tuple[str, SearchHit]] = []
    seen: set[str] = set()
    for _, _, sentence, hit in candidates:
        fingerprint = sentence.casefold()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        chosen.append((sentence, hit))
        if len(chosen) == max_sentences:
            break

    # PDF extraction sometimes produces no punctuation. In that case the best
    # passage itself is still a valid, grounded response.
    if not chosen:
        chosen = [(usable_hits[0].passage.text, usable_hits[0])]

    answer_parts = [f"{sentence} [p. {hit.passage.page_number}]" for sentence, hit in chosen]
    cited_hits = tuple(dict.fromkeys(hit for _, hit in chosen))
    return GroundedAnswer(text=" ".join(answer_parts), hits=cited_hits)


def _content_words(text: str) -> set[str]:
    words = (token.lower() for token in _WORD.findall(text))
    return {word for word in words if word not in _STOP_WORDS}
