"""BM25 ranking over a stream of contextualized passages."""

import heapq
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import TypeVar
from uuid import UUID

PassageId = TypeVar("PassageId", str, UUID)

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def bm25_rankings(
    passages: Iterable[tuple[PassageId, str]], queries: Sequence[str], *, k: int
) -> list[list[PassageId]]:
    """Return top-k string or UUID IDs per query using corpus-wide BM25 statistics."""
    query_terms = [set(TOKEN.findall(query.casefold())) for query in queries]
    vocabulary = set().union(*query_terms)
    postings: dict[str, list[tuple[PassageId, int, int]]] = {
        term: [] for term in vocabulary
    }
    total_length = count = 0
    for chunk_id, text in passages:
        tokens = TOKEN.findall(text.casefold())
        length = len(tokens)
        frequencies = Counter(token for token in tokens if token in vocabulary)
        for term, frequency in frequencies.items():
            postings[term].append((chunk_id, frequency, length))
        total_length += length
        count += 1

    if not total_length:
        return [[] for _ in queries]
    average_length = total_length / count
    rankings = []
    k1, b = 1.2, 0.75
    for terms in query_terms:
        scores: dict[PassageId, float] = {}
        for term in sorted(terms):
            matches = postings[term]
            idf = math.log1p((count - len(matches) + 0.5) / (len(matches) + 0.5))
            for chunk_id, frequency, length in matches:
                norm = k1 * (1 - b + b * length / average_length)
                score = idf * frequency * (k1 + 1) / (frequency + norm)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + score
        rankings.append(heapq.nsmallest(k, scores, key=lambda key: (-scores[key], key)))
    return rankings
