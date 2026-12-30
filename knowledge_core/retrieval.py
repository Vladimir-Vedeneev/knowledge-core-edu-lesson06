"""Lexical ranking and rank fusion for the educational knowledge index."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence


_FORMAT_VERSION = 1
_K1 = 1.2
_B = 0.75
_PATH_COMPONENT = r"(?:\.{1,2}(?=[/\\])|[.\w@~+-]*[\w@~+-])"
_TOKEN = re.compile(
    rf"(?<![.\w@~+-])(?:[a-z]:|{_PATH_COMPONENT})?(?:[/\\]{_PATH_COMPONENT})+"
    r"|(?<!\w)-{1,2}\w+(?:[.-]\w+)*"
    r"|\.?\w+(?:[.-]\w+)*"
)


def tokenize(text: str) -> list[str]:
    """Normalize Unicode and case while retaining technical tokens as units.

    Hyphenated names, flags, slash commands, paths, file names and numeric
    error codes retain their internal punctuation. Words are indexed without
    stemming, translation or removal of stop words.
    """
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _TOKEN.findall(normalized)


class BM25Index:
    """BM25 Okapi over chunk text with an inverted index and positive IDF."""

    def __init__(self, document_lengths: dict[str, int], postings: dict[str, dict[str, int]]):
        self._document_lengths = document_lengths
        self._postings = postings
        document_count = len(document_lengths)
        self._average_length = sum(document_lengths.values()) / document_count if document_count else 0.0
        self._idf = {
            term: math.log1p((document_count - len(frequencies) + 0.5) / (len(frequencies) + 0.5))
            for term, frequencies in postings.items()
        }

    @classmethod
    def from_chunks(cls, chunks: Iterable[Mapping]) -> "BM25Index":
        document_lengths: dict[str, int] = {}
        postings: dict[str, dict[str, int]] = defaultdict(dict)
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            if chunk_id in document_lengths:
                raise ValueError(f"Duplicate BM25 chunk ID: {chunk_id}")
            tokens = tokenize(chunk["text"])
            document_lengths[chunk_id] = len(tokens)
            for term, frequency in Counter(tokens).items():
                postings[term][chunk_id] = frequency
        return cls(document_lengths, dict(postings))

    def to_payload(self) -> dict:
        """Return a JSON-compatible snapshot used by the index generation store."""
        return {
            "format_version": _FORMAT_VERSION,
            "document_lengths": self._document_lengths.copy(),
            "postings": {term: frequencies.copy() for term, frequencies in self._postings.items()},
        }

    @classmethod
    def from_payload(cls, payload: dict) -> "BM25Index":
        version = payload.get("format_version") if isinstance(payload, dict) else None
        if type(version) is not int or version != _FORMAT_VERSION:
            raise ValueError("Unsupported BM25 index format")
        document_lengths = payload.get("document_lengths")
        if not isinstance(document_lengths, dict) or any(
            not isinstance(chunk_id, str) or not chunk_id or type(length) is not int or length < 0
            for chunk_id, length in document_lengths.items()
        ):
            raise ValueError("Invalid BM25 document lengths")
        stored_postings = payload.get("postings")
        if not isinstance(stored_postings, dict):
            raise ValueError("Invalid BM25 postings")
        postings = {}
        counted_lengths = Counter(dict.fromkeys(document_lengths, 0))
        for term, frequencies in stored_postings.items():
            if not isinstance(term, str) or not term or not isinstance(frequencies, dict) or not frequencies:
                raise ValueError("Invalid BM25 term posting")
            if any(
                chunk_id not in document_lengths or type(frequency) is not int or frequency <= 0
                for chunk_id, frequency in frequencies.items()
            ):
                raise ValueError("Invalid BM25 term frequencies")
            counted_lengths.update(frequencies)
            postings[term] = frequencies.copy()
        if counted_lengths != document_lengths:
            raise ValueError("BM25 document lengths do not match postings")
        return cls(document_lengths.copy(), postings)

    def search(self, query: str, *, top: int = 20) -> list[dict]:
        if top <= 0 or self._average_length == 0:
            return []
        scores: dict[str, float] = defaultdict(float)
        for term in sorted(set(tokenize(query))):
            for chunk_id, frequency in self._postings.get(term, {}).items():
                length_ratio = self._document_lengths[chunk_id] / self._average_length
                penalty = _K1 * (1 - _B + _B * length_ratio)
                scores[chunk_id] += self._idf[term] * frequency * (_K1 + 1) / (frequency + penalty)
        ranked = sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))[:top]
        return [
            {"chunk_id": chunk_id, "score": score, "rank": rank}
            for rank, (chunk_id, score) in enumerate(ranked, start=1)
        ]


def fuse(
    vector_hits: Sequence[Mapping],
    bm25_hits: Sequence[Mapping],
    chunks_by_id: Mapping[str, Mapping],
    *,
    k: int = 60,
    top: int = 8,
    token_budget: int = 3200,
) -> list[dict]:
    """Fuse each canonical chunk's best rank per channel and budget whole chunks.

    The active corpus points exact duplicates directly at the first chunk.
    Inactive chunk IDs cannot become sources, even through a duplicate link.
    """
    if k < 0:
        raise ValueError("RRF k must be nonnegative")
    if top <= 0 or token_budget <= 0:
        return []

    ranks_by_chunk: dict[str, dict[str, int]] = defaultdict(dict)
    for channel, hits in (("vector", vector_hits), ("bm25", bm25_hits)):
        for hit in hits:
            chunk_id = hit["chunk_id"]
            if chunk_id not in chunks_by_id:
                continue
            duplicate_of = chunks_by_id[chunk_id].get("duplicate_of")
            canonical_id = duplicate_of if duplicate_of in chunks_by_id else chunk_id
            rank = hit["rank"]
            if type(rank) is not int or rank < 1:
                raise ValueError("RRF ranks must be positive integers")
            ranks = ranks_by_chunk[canonical_id]
            ranks[channel] = min(rank, ranks.get(channel, rank))

    fused_scores = {
        chunk_id: math.fsum(1 / (k + rank) for rank in ranks.values())
        for chunk_id, ranks in ranks_by_chunk.items()
    }
    selected = []
    for chunk_id in sorted(fused_scores, key=lambda chunk_id: (-fused_scores[chunk_id], chunk_id)):
        estimate = chunks_by_id[chunk_id]["token_estimate"]
        if estimate > token_budget:
            continue
        selected.append({
            "chunk_id": chunk_id,
            "score": fused_scores[chunk_id],
            "rank": len(selected) + 1,
            "channel_ranks": ranks_by_chunk[chunk_id],
            "token_estimate": estimate,
        })
        token_budget -= estimate
        if len(selected) == top:
            break
    return selected
